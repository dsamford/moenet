//! A worker's engine without a link. It takes minutes to load a model, and a
//! broken connection is back within seconds. So the card stays loaded for a
//! short time, but only for the same coordinator with the same request.
use crate::Result;
use moenet_transport::worker::Kept;
use std::{
    fs::{File, Metadata},
    path::PathBuf,
    time::{Duration, Instant, SystemTime},
};
use tokio::{
    sync::{oneshot, watch},
    task::JoinHandle,
    time::sleep,
};

/// Unless the owner sets another time.
pub const SECONDS: u64 = 120;
/// How long a batch may still take, as at every other end.
pub const GRACE: Duration = Duration::from_secs(30);

/// A file as it was when the engine opened it. Holding it open keeps its
/// number from being used again.
pub struct Seen {
    path: PathBuf,
    file: File,
    stamp: Stamp,
}

#[derive(PartialEq, Debug)]
struct Stamp {
    len: u64,
    written: SystemTime,
    /// Nobody can set the change time back. Windows has no such number here,
    /// but an engine there keeps others from writing to the file.
    id: [i128; 4],
}

impl Stamp {
    fn of(m: &Metadata) -> Result<Self> {
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            [m.dev().into(), m.ino().into(), m.ctime().into(), m.ctime_nsec().into()]
        };
        #[cfg(not(unix))]
        let id = [0; 4];
        Ok(Self { len: m.len(), written: m.modified()?, id })
    }
}

impl Seen {
    pub fn now(path: PathBuf) -> Result<Self> {
        let file = File::open(&path)?;
        let stamp = Stamp::of(&file.metadata()?)?;
        Ok(Self { path, file, stamp })
    }

    /// Still the same file with the same content, at the same place.
    fn same(&self) -> bool {
        let is = |m: std::io::Result<Metadata>| m.is_ok_and(|m| Stamp::of(&m).is_ok_and(|s| s == self.stamp));
        is(self.file.metadata()) && is(std::fs::metadata(&self.path))
    }
}

/// For whom the engine was loaded, and with what.
pub struct Origin {
    /// The coordinator's key. The connection has proven it.
    pub pin: String,
    /// The request, word for word: blocks, context, kernels, format, model
    /// and session.
    pub assignment: String,
    pub files: Vec<Seen>,
}

impl Origin {
    fn fits(&self, pin: &str, assignment: &str) -> bool {
        self.pin == pin && self.assignment == assignment && self.files.iter().all(Seen::same)
    }
}

/// An engine and what belongs to it. `T` is the caller's.
pub struct Loaded<T> {
    pub engine: Box<Kept>,
    pub origin: Origin,
    pub more: T,
}

type Task<T> = JoinHandle<Option<Loaded<T>>>;

/// It ends by itself when the time is up or the owner stops this program.
///
/// A lost connection can drop the futures of `take` and `release`. Then this
/// still knows the engine, and `release` can be called again.
pub struct Waiting<T> {
    /// The key and the request that ask for it.
    back: Option<oneshot::Sender<(String, String)>>,
    task: Option<Task<T>>,
}

async fn free<T>(l: Loaded<T>, why: &str, since: Instant) {
    if let Err(e) = l.engine.close(GRACE).await {
        eprintln!("moenet_warning,the waiting engine didn't end in order: {e}");
    }
    eprintln!("moenet_released,{why},after {} s", since.elapsed().as_secs());
}

impl<T: Send + 'static> Waiting<T> {
    pub fn start(mut l: Loaded<T>, most: Duration, mut stop: watch::Receiver<bool>) -> Self {
        eprintln!("moenet_held,the card stays loaded for at most {} s, in case the same coordinator comes back", most.as_secs());
        let since = Instant::now();
        let (back, asked) = oneshot::channel::<(String, String)>();
        let task = tokio::spawn(async move {
            let why = tokio::select! {
                biased;
                _ = stop.wait_for(|s| *s) => "stopped",
                r = asked => match r {
                    Ok((pin, assignment)) if l.origin.fits(&pin, &assignment) => {
                        eprintln!("moenet_kept,the engine goes on after {} s without a link", since.elapsed().as_secs());
                        return Some(l);
                    }
                    Ok(_) => "another request or a changed file",
                    Err(_) => "not needed",
                },
                _ = sleep(most) => "the time is up",
                e = l.engine.ended() => {
                    let e = e.err().map(|e| e.to_string()).unwrap_or_default();
                    eprintln!("moenet_warning,the waiting engine ended: {e}");
                    "the engine ended"
                }
            };
            free(l, why, since).await;
            None
        });
        Self { back: Some(back), task: Some(task) }
    }

    /// The engine, if it still waits and everything is as it was. Otherwise
    /// the card is free when this returns.
    pub async fn take(&mut self, pin: &str, assignment: &str) -> Option<Loaded<T>> {
        if let (Some(back), Some(task)) = (self.back.take(), &mut self.task) {
            let _ = back.send((pin.into(), assignment.into()));
            let l = task.await.ok().flatten();
            self.task = None;
            return l;
        }
        self.release().await;
        None
    }

    /// The card is free when this returns.
    pub async fn release(&mut self) {
        self.back = None;
        while let Some(task) = &mut self.task {
            // An engine whose link broke before it was open again.
            let left = task.await.ok().flatten();
            self.task = left.map(|l| {
                tokio::spawn(async {
                    free(l, "not needed", Instant::now()).await;
                    None
                })
            });
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_changed_file_or_another_request_needs_a_new_engine() {
        let dir = std::env::temp_dir().join(format!("moenet-seen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model");
        let write = |b: &[u8]| std::fs::write(&path, b).unwrap();
        write(b"weights");
        let origin = || Origin { pin: "1".into(), assignment: "a".into(), files: vec![Seen::now(path.clone()).unwrap()] };
        let o = origin();
        assert!(o.fits("1", "a"));
        assert!(!o.fits("2", "a"));
        assert!(!o.fits("1", "b"));
        // The same length, and the time of the last write set back.
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        write(b"WEIGHTS");
        File::options().write(true).open(&path).unwrap().set_modified(before).unwrap();
        assert!(!o.fits("1", "a"));
        // Another file with the same content at the same place.
        let o = origin();
        std::fs::copy(&path, dir.join("copy")).unwrap();
        std::fs::rename(dir.join("copy"), &path).unwrap();
        assert!(!o.fits("1", "a"));
        let o = origin();
        std::fs::remove_file(&path).unwrap();
        assert!(!o.fits("1", "a"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
