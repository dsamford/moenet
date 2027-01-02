//! One untrusted program in one container: no network, no rights, a read-only
//! system and only its own folders. Time, processes, memory, files and output
//! are limited from here.
use super::*;
use std::{
    io::Read,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

pub struct Job<'a> {
    pub image: &'a str,
    /// Folder here, folder there, writable.
    pub folders: &'a [(&'a Path, &'a str, bool)],
    pub env: &'a [&'a str],
    pub args: &'a [&'a str],
    pub input: Vec<u8>,
    pub limit: Duration,
    pub memory: &'a str,
    pub processes: u32,
    /// Largest single file and largest output in bytes.
    pub file: u64,
    pub output: usize,
}
pub struct Done {
    /// The exit status, or none if it was stopped from here.
    pub exit: Option<i32>,
    pub stopped: Option<&'static str>,
    pub out: Vec<u8>,
    pub err: Vec<u8>,
    pub ms: u64,
}
impl Done {
    /// Why this was no success, in words.
    pub fn failure(&self) -> Option<String> {
        match (self.stopped, self.exit) {
            (Some(why), _) => Some(why.into()),
            (None, Some(0)) => None,
            (None, Some(137)) => Some("killed, out of memory or by a signal".into()),
            (None, code) => Some(format!("exit status {}", code.unwrap_or(-1))),
        }
    }
    pub fn text(&self) -> String {
        format!(
            "{}{}",
            String::from_utf8_lossy(&self.out),
            String::from_utf8_lossy(&self.err)
        )
    }
}

pub fn docker(args: &[&str]) -> R<String> {
    let o = Command::new("docker")
        .args(args)
        .output()
        .map_err(|e| format!("Cannot run docker: {e}"))?;
    ensure(
        o.status.success(),
        String::from_utf8_lossy(&o.stderr).trim(),
    )?;
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_owned())
}
pub fn image_id(name: &str) -> R<String> {
    docker(&["image", "inspect", "-f", "{{.Id}}", name])
}
pub fn private_dir(dir: &Path) -> R<()> {
    fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())
}
/// A file a container wrote: regular, not linked elsewhere, not too large.
pub fn taken(path: &Path, max: u64) -> R<Vec<u8>> {
    let m = fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    ensure(
        m.file_type().is_file() && m.len() <= max,
        "The container left an unusual file",
    )?;
    fs::read(path).map_err(|e| e.to_string())
}

/// Read up to `max` bytes. More than that raises the flag.
fn reader(
    mut from: impl Read + Send + 'static,
    max: usize,
    flood: Arc<AtomicBool>,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let (mut all, mut part) = (vec![], [0; 65536]);
        while let Ok(n) = from.read(&mut part) {
            if n == 0 {
                break;
            }
            if all.len() + n > max {
                flood.store(true, Ordering::Relaxed);
                continue;
            }
            all.extend(&part[..n]);
        }
        all
    })
}

pub fn run(job: Job) -> R<Done> {
    use std::os::unix::fs::MetadataExt;
    let owner = fs::metadata(job.folders[0].0).map_err(|e| e.to_string())?;
    ensure(owner.uid() != 0, "Do not run answers as root")?;
    let name = format!("moenet-pilot-{}", unique());
    let mut c = Command::new("docker");
    c.args(["run", "--rm", "-i", "--init", "--pull", "never"])
        .args(["--log-driver", "none", "--name", &name, "--network", "none"])
        .args(["--read-only", "--tmpfs", "/tmp:size=512m"])
        .args(["--cap-drop", "ALL", "--security-opt", "no-new-privileges"])
        .args(["--cpus", "2", "--cpu-shares", "256"])
        .args(["--memory", job.memory, "--memory-swap", job.memory])
        .args(["--pids-limit", &job.processes.to_string()])
        .args(["--ulimit", &format!("fsize={}", job.file)])
        .args(["--ulimit", "core=0", "-e", "HOME=/tmp"])
        .args(["-u", &format!("{}:{}", owner.uid(), owner.gid())]);
    for e in job.env {
        c.args(["-e", e]);
    }
    for (here, there, writable) in job.folders {
        let here = here.to_str().ok_or("Unusual path")?;
        ensure(!here.contains([':', ',']), "Unusual path")?;
        let mode = if *writable { "rw" } else { "ro" };
        c.args(["-v", &format!("{here}:{there}:{mode}")]);
    }
    // The inner limit only matters if this program dies first.
    let inner = (job.limit.as_secs() + 10).to_string();
    c.args(["-w", job.folders[0].1, job.image])
        .args(["timeout", "-s", "KILL", &inner])
        .args(job.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = c.spawn().map_err(|e| format!("Cannot run docker: {e}"))?;
    let flood = Arc::new(AtomicBool::new(false));
    let out = reader(child.stdout.take().unwrap(), job.output, flood.clone());
    let err = reader(child.stderr.take().unwrap(), 1 << 20, flood.clone());
    let (mut to, input) = (child.stdin.take().unwrap(), job.input);
    // A program that reads nothing must not hold this one.
    let writer = thread::spawn(move || drop(to.write_all(&input)));
    let mut stopped = None;
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? {
            break s;
        }
        if flood.load(Ordering::Relaxed) {
            stopped = Some("too much output");
        } else if stopped.is_none() && start.elapsed() > job.limit {
            stopped = Some("too slow");
        }
        if stopped.is_some() {
            // Our own container, by the name made above. Again if it was not there yet.
            let _ = docker(&["kill", &name]);
        }
        thread::sleep(Duration::from_millis(20));
    };
    let ms = start.elapsed().as_millis() as u64;
    let _ = writer.join();
    let out = out.join().map_err(|_| "Lost the output")?;
    let err = err.join().map_err(|_| "Lost the output")?;
    if flood.load(Ordering::Relaxed) {
        stopped = Some("too much output");
    }
    ensure(
        status.code() != Some(125),
        &format!(
            "The container did not start: {}",
            String::from_utf8_lossy(&err).trim()
        ),
    )?;
    Ok(Done {
        exit: status.code().filter(|_| stopped.is_none()),
        stopped,
        out,
        err,
        ms,
    })
}
