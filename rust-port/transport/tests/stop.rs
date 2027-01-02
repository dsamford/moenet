//! Stops a stand-in engine in every way that a launcher knows. The engine is
//! this program with other arguments. It uses the real engine's `lifetime.rs`
//! and writes down where each batch starts and ends. No card.
#[path = "../../native-worker/src/lifetime.rs"]
pub mod lifetime;

use moenet_transport::{relay, stop, worker, Worker};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::process::Command;

const BATCH: Duration = Duration::from_millis(400);

/// The engine never looks at its input, like an engine that loads. With
/// `stuck:N` it doesn't even look for a stop during N batches, like a card that hangs.
pub fn engine(plan: &Path) -> Result<(), Box<dyn std::error::Error>> {
    lifetime::start()?;
    let mode = fs::read_to_string(plan)?;
    let mut log = fs::OpenOptions::new().append(true).create(true).open(plan.with_extension("log"))?;
    if mode == "echo" {
        // A session without a card: a greeting, then everything comes back.
        let (mut input, mut out) = (std::io::stdin().lock(), std::io::stdout().lock());
        out.write_all(&[19; 24])?;
        out.flush()?;
        write!(log, "<")?;
        let end = std::io::copy(&mut input, &mut out).and_then(|_| out.flush());
        write!(log, ">")?; // also if nobody reads any more
        return Ok(end?);
    }
    let stuck = mode.strip_prefix("stuck:").map_or(0, |n| n.parse().unwrap());
    for n in 0..75 {
        if n >= stuck {
            lifetime::boundary()?;
        }
        write!(log, "<")?;
        std::thread::sleep(BATCH);
        write!(log, ">")?;
    }
    Err("nobody stopped this engine".into())
}

struct Case(PathBuf);

impl Case {
    fn new(name: &str, mode: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("moenet-stop-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("plan"), mode).unwrap();
        Self(dir)
    }
    fn plan(&self) -> PathBuf {
        self.0.join("plan")
    }
    /// Complete batches. A cut one is an error.
    fn batches(&self) -> usize {
        let text = fs::read_to_string(self.0.join("plan.log")).unwrap();
        assert!(text.len().is_multiple_of(2) && text.as_bytes().chunks(2).all(|b| b == b"<>"), "cut batch: {text}");
        text.len() / 2
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A session whose link is lost after `link`.
async fn session(case: &Case, link: Duration, grace: Duration) -> (String, Duration) {
    let (near, far) = tokio::io::duplex(1 << 16);
    let at = Instant::now();
    let w = Worker { exe: std::env::current_exe().unwrap(), sha256: String::new(), plan: case.plan() };
    let timing = relay::Timing { idle: Duration::from_secs(60), heartbeat: Some(Duration::from_secs(1)), peer: None };
    let lost = async {
        tokio::time::sleep(link).await;
        drop(far);
    };
    let (r, ()) = tokio::join!(worker::run(&w, near, timing, grace, |_| ()), lost);
    (r.expect_err("a lost link is an error").to_string(), at.elapsed())
}

pub async fn tests() {
    let second = Duration::from_secs(1);

    let case = Case::new("deaf", "deaf");
    let (why, took) = session(&case, second, 30 * second).await;
    println!("lost link, engine doesn't read: {why}, {took:.1?}, {} batches", case.batches());
    assert!(took > 5 * second && took < 9 * second);

    let case = Case::new("load", "deaf");
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.arg("prefill").arg(case.plan()).stdin(Stdio::piped());
    let stop = stop::engine(&mut command).unwrap();
    let mut child = command.spawn().unwrap();
    tokio::time::sleep(2 * second).await;
    assert!(child.try_wait().unwrap().is_none(), "ended by itself");
    let at = Instant::now();
    stop.ask(&child).unwrap();
    let status = child.wait().await.unwrap();
    println!("asked while it loads: {status}, {:.1?}, {} batches", at.elapsed(), case.batches());
    assert!(!status.success() && at.elapsed() < 2 * second);

    #[cfg(windows)]
    {
        let case = Case::new("stuck", "stuck:20");
        let (why, took) = session(&case, second, 2 * second).await;
        println!("over the limit: {why}, {took:.1?}");
        assert!(why.contains("still works (process") && took < 5 * second);
        let other = Case::new("other", "deaf");
        let (why, _) = session(&other, Duration::ZERO, second).await;
        println!("next session: {why}");
        assert!(why.contains("last engine still works") && !other.0.join("plan.log").exists());
        tokio::time::sleep(8 * second).await;
        assert_eq!(case.batches(), 20, "the old engine finished its work");
        let (why, _) = session(&other, second, 30 * second).await;
        println!("after its end: {why}, {} batches", other.batches());
        assert!(other.batches() > 0);

        let mut c = Command::new(std::env::current_exe().unwrap());
        c.env("MOENET_STOP_EVENT", "Local\\moenet-stop-missing").arg("prefill").arg(other.plan());
        let status = c.status().await;
        assert!(!status.unwrap().success(), "an engine without its stop event must not start");
    }
    println!("stop: ok");
}

#[allow(dead_code)] // another test includes this file
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "prefill") {
        if let Err(e) = engine(args[2].as_ref()) {
            eprintln!("engine: {e}");
            std::process::exit(3);
        }
        return;
    }
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(tests());
}
