//! The launcher owns and reaps the worker. A link failure closes stdin first
//! and drains stdout for a bounded grace period so a GPU batch may finish.
//! On Windows a worker is never ended by force, because that can reset the
//! display driver. It is left to finish, and no other one starts before.
use crate::{pieces, relay, Result, Worker};
use std::{
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::{self, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::{sleep_until, timeout, timeout_at, Instant},
};

/// Longest part of a log line that is passed on at once.
const LINE: u64 = 4096;
/// How long the last lines of a log may take. On Windows, an engine that still
/// works is left alone and keeps its log open.
const DRAIN: Duration = Duration::from_secs(if cfg!(windows) { 1 } else { 5 });

/// The worker's log goes to ours, and each line to `line` as well. Only its end
/// stops this, because a worker that can't write its log stands still.
async fn follow(log: impl AsyncRead + Unpin, mut line: impl FnMut(&str)) {
    let mut log = BufReader::new(log);
    let mut bytes = vec![];
    while let Ok(1..) = (&mut log).take(LINE).read_until(b'\n', &mut bytes).await {
        let text = String::from_utf8_lossy(&bytes);
        let text = text.trim_end();
        eprintln!("{text}");
        line(text);
        bytes.clear();
    }
}

/// `line` sees every line of the worker's log.
pub async fn run(
    worker: &Worker,
    socket: impl AsyncRead + AsyncWrite + Unpin,
    timing: relay::Timing,
    grace: Duration,
    line: impl FnMut(&str) + Send + 'static,
) -> Result<()> {
    let (child, log, stop) = spawn(worker, false, line)?;
    let result = session(child, socket, timing, grace, &stop).await;
    if let Some(log) = log {
        // A process that the worker left behind could hold it open.
        let _ = timeout(DRAIN, log).await;
    }
    result
}

type Log = Option<tokio::task::JoinHandle<()>>;

fn spawn(
    worker: &Worker,
    keep: bool,
    line: impl FnMut(&str) + Send + 'static,
) -> Result<(Child, Log, Stop)> {
    #[cfg(windows)]
    left::check()?;
    let mut command = Command::new(&worker.exe);
    command.arg("prefill");
    if keep {
        command.arg("--keep");
    }
    command
        .arg(&worker.plan)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    let stop = crate::stop::engine(&mut command)?;
    #[cfg(not(windows))]
    let stop = ();
    let mut child = command.spawn()?;
    let log = child.stderr.take().map(|log| tokio::spawn(follow(log, line)));
    Ok((child, log, stop))
}

async fn session(
    mut child: Child,
    socket: impl AsyncRead + AsyncWrite + Unpin,
    timing: relay::Timing,
    grace: Duration,
    stop: &Stop,
) -> Result<()> {
    // Both pipes are requested at spawn. Even a local pipe setup failure
    // must not bypass the bounded wait and reap path.
    let input = child.stdin.take();
    let mut output = child.stdout.take();
    let end = relay::InputEnd::default();
    let mut exited = None;
    let transfer = if let (Some(stdin), Some(stdout)) = (input, output.as_mut()) {
        // The future owns stdin, but only borrows stdout. Dropping it on
        // either error or timeout closes input without breaking final writes.
        bridge(&mut child, socket, stdout, stdin, timing, grace, &end, &mut exited).await
    } else {
        Err("missing prefill worker pipes".into())
    };
    if exited.is_none() {
        let by = end.at.get().unwrap_or_else(Instant::now) + grace;
        let status = reap(child, output, by, transfer.is_err(), stop).await?;
        if !status.success() {
            return Err(worker_failure(status));
        }
    }
    transfer
}

#[allow(clippy::too_many_arguments)]
async fn bridge(
    child: &mut Child,
    socket: impl AsyncRead + AsyncWrite + Unpin,
    stdout: impl AsyncRead + Unpin,
    stdin: impl AsyncWrite + Unpin,
    timing: relay::Timing,
    grace: Duration,
    end: &relay::InputEnd,
    exited: &mut Option<ExitStatus>,
) -> Result<()> {
    let bridge = relay::run(socket, stdout, stdin, timing, Some(end));
    tokio::pin!(bridge);
    let drain_limit = async {
        end.notify.notified().await;
        sleep_until(end.at.get().unwrap() + grace).await;
    };
    tokio::pin!(drain_limit);
    loop {
        tokio::select! {
            biased;
            outcome = child.wait(), if exited.is_none() => {
                match outcome {
                    Ok(status) => {
                        *exited = Some(status);
                        if !status.success() {
                            return Err(worker_failure(status));
                        }
                        if end.at.get().is_none() {
                            return Err("prefill worker exited before input EOF".into());
                        }
                        end.success.notify_one();
                        // The operating system may still have a reply
                        // buffered after a successful worker exit.
                    }
                    Err(e) => return Err(format!("prefill worker wait failed: {e}").into()),
                }
            }
            result = &mut bridge => return result,
            _ = &mut drain_limit => return Err("prefill worker shutdown timeout".into()),
        }
    }
}

/// What a kept engine prints once nothing of the old link is left.
const LINK_ENDED: &str = "prefill_link_ended";

/// An engine that can outlive its link. Dropping it closes its input. Call
/// `close` instead, which waits for its last batch.
pub struct Kept {
    child: Child,
    input: pieces::Input<ChildStdin>,
    output: pieces::Output<ChildStdout>,
    log: Log,
    ended: std::sync::Arc<tokio::sync::Notify>,
    stop: Stop,
}

/// How a link of a kept engine ended.
pub enum Link {
    /// The engine too.
    Over(Result<()>),
    /// The connection broke. `settle` or `close` has to follow.
    Lost(Box<dyn std::error::Error + Send + Sync>, Box<Kept>),
}

impl Kept {
    /// `line` sees every line of its log, over all links.
    pub fn start(worker: &Worker, mut line: impl FnMut(&str) + Send + 'static) -> Result<Self> {
        let ended = std::sync::Arc::new(tokio::sync::Notify::new());
        let tell = ended.clone();
        let (mut child, log, stop) = spawn(worker, true, move |l| {
            line(l);
            if l == LINK_ENDED {
                tell.notify_one();
            }
        })?;
        // Requested at the start, so both are there.
        let input = child.stdin.take().ok_or("missing prefill worker pipes")?;
        let output = child.stdout.take().ok_or("missing prefill worker pipes")?;
        Ok(Self { child, input: pieces::Input::new(input), output: pieces::Output::new(output), log, ended, stop })
    }

    pub async fn link(
        mut self: Box<Self>,
        socket: impl AsyncRead + AsyncWrite + Unpin,
        timing: relay::Timing,
        grace: Duration,
    ) -> Link {
        let end = relay::InputEnd::default();
        let mut exited = None;
        let result = bridge(&mut self.child, socket, &mut self.output, &mut self.input, timing, grace, &end, &mut exited).await;
        match result {
            Err(e) if exited.is_none() && self.input.is_open() => Link::Lost(e, self),
            r if exited.is_some() => {
                self.drain().await;
                Link::Over(r)
            }
            // The coordinator ended it in order.
            r => {
                let by = end.at.get().unwrap_or_else(Instant::now) + grace;
                let lost = r.is_err();
                Link::Over(self.finish(by, lost).await.and(r))
            }
        }
    }

    /// Whether it has loaded and answered. Otherwise there's nothing to keep.
    pub fn loaded(&self) -> bool {
        self.output.spoke
    }

    /// The batch runs to its end, and nothing of the old link is left.
    /// After an error, and if this is dropped before its end, only `close`.
    pub async fn settle(&mut self, grace: Duration) -> Result<()> {
        let all = async {
            pieces::settle(&mut self.input, &mut self.output).await?;
            // Its log comes over another pipe. What it did belongs to the old link.
            let _ = timeout(Duration::from_secs(1), self.ended.notified()).await;
            Ok(())
        };
        timeout(grace, all).await.map_err(|_| "the engine didn't finish its batch in time")?
    }

    /// Returns when the engine has ended by itself.
    pub async fn ended(&mut self) -> Result<()> {
        let status = self.child.wait().await?;
        Err(worker_failure(status))
    }

    pub async fn close(self, grace: Duration) -> Result<()> {
        self.finish(Instant::now() + grace, true).await
    }

    async fn finish(mut self, by: Instant, lost: bool) -> Result<()> {
        let Self { child, input, output, stop, .. } = self;
        drop(input);
        let status = reap(child, Some(output.from), by, lost, &stop).await;
        if let Some(log) = self.log.take() {
            let _ = timeout(DRAIN, log).await;
        }
        match status? {
            s if s.success() => Ok(()),
            s => Err(worker_failure(s)),
        }
    }

    async fn drain(&mut self) {
        if let Some(log) = self.log.take() {
            let _ = timeout(DRAIN, log).await;
        }
    }
}

fn worker_failure(status: ExitStatus) -> Box<dyn std::error::Error + Send + Sync> {
    format!("prefill worker failed: {status}").into()
}

// A late wakeup must not take time away from the HIP stream drain.
// Even if the scheduler stalled during the EOF interval, never cut a
// successful SIGTERM's 20 s grace short by using the original deadline.
#[cfg(any(unix, test))]
fn after_signal(by: Instant, signalled: Instant) -> Instant {
    by.max(signalled + Duration::from_secs(20))
}

// An ordinary wait returns the direct child's status even if an inherited
// stdout is still open. During the wait, drain any final batch to a sink.
async fn drain_until(
    child: &mut Child,
    output: &mut Option<ChildStdout>,
    by: Instant,
) -> std::result::Result<io::Result<ExitStatus>, tokio::time::error::Elapsed> {
    let wait = async {
        if let Some(stdout) = output {
            let mut sink = io::sink();
            tokio::select! {
                result=child.wait()=>return result,
                _=io::copy(stdout,&mut sink)=>(),
            }
        }
        child.wait().await
    };
    timeout_at(by, wait).await
}

#[cfg(unix)]
async fn signal_after_eof(
    child: &mut Child,
    output: &mut Option<ChildStdout>,
    by: Instant,
) -> io::Result<Option<Instant>> {
    use rustix::process::{kill_process, Pid, Signal};
    let first = Instant::now() + Duration::from_secs(5);
    if by < first + Duration::from_secs(20) {
        // An explicitly short deadline is for mock worker tests only.
        return Ok(None);
    }
    if let Ok(status) = drain_until(child, output, first).await {
        status?;
        // Tokio caches a completed status for subsequent waits.
        return Ok(None);
    }
    if child.try_wait()?.is_some() {
        return Ok(None);
    }
    let pid = child
        .id()
        .and_then(|id| i32::try_from(id).ok())
        .and_then(Pid::from_raw);
    if let Some(pid) = pid {
        // Only signal our own unreaped child. A concurrent exit is fine.
        if kill_process(pid, Signal::TERM).is_ok() {
            return Ok(Some(Instant::now()));
        }
    }
    Ok(None)
}

#[cfg(windows)]
type Stop = crate::stop::Stop;
#[cfg(not(windows))]
type Stop = ();

async fn reap(
    mut child: Child,
    mut output: Option<ChildStdout>,
    by: Instant,
    _lost: bool,
    _stop: &Stop,
) -> Result<ExitStatus> {
    #[cfg(unix)]
    let by = if _lost {
        signal_after_eof(&mut child, &mut output, by)
            .await?
            .map_or(by, |at| after_signal(by, at))
    } else {
        by
    };
    // The same order: closed input, 5 s, then the request to stop.
    #[cfg(windows)]
    if _lost {
        let first = by.min(Instant::now() + Duration::from_secs(5));
        if let Ok(status) = drain_until(&mut child, &mut output, first).await {
            return Ok(status?);
        }
        _stop.ask(&child)?;
    }
    match drain_until(&mut child, &mut output, by).await {
        Ok(Ok(status)) => return Ok(status),
        Ok(Err(e)) => return Err(format!("prefill worker wait failed: {e}").into()),
        Err(_) => (),
    }
    // Check once more for an exit at the deadline.
    if let Some(status) = child.try_wait()? {
        return Ok(status);
    }
    end(child, output, _stop).await
}

/// The only forced stop, followed by an explicit, bounded reap.
#[cfg(not(windows))]
async fn end(mut child: Child, _output: Option<ChildStdout>, _: &Stop) -> Result<ExitStatus> {
    let requested = child.start_kill();
    match timeout(Duration::from_secs(2), child.wait()).await {
        Ok(Ok(_)) => Err("prefill worker shutdown timeout, forced exit".into()),
        Ok(Err(e)) => Err(format!("prefill worker shutdown timeout, reap failed: {e}").into()),
        Err(_) if requested.is_err() => {
            Err("prefill worker shutdown timeout, cannot stop worker".into())
        }
        Err(_) => Err("prefill worker shutdown timeout, worker did not exit".into()),
    }
}

#[cfg(windows)]
async fn end(child: Child, output: Option<ChildStdout>, stop: &Stop) -> Result<ExitStatus> {
    let asked = stop.ask(&child);
    let id = child.id().unwrap_or_default();
    left::keep(child, output);
    asked?;
    Err(format!("the engine still works (process {id}). It ends by itself after its batch").into())
}

/// A worker that outlived its time limit.
#[cfg(windows)]
mod left {
    use super::*;
    use std::sync::Mutex;

    static LEFT: Mutex<Option<Child>> = Mutex::new(None);

    pub fn keep(child: Child, output: Option<ChildStdout>) {
        // A full pipe would keep it from ending.
        if let Some(mut stdout) = output {
            tokio::spawn(async move { io::copy(&mut stdout, &mut io::sink()).await });
        }
        *LEFT.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
    }

    pub fn check() -> Result<()> {
        let mut left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(child) = left.as_mut() {
            if child.try_wait()?.is_none() {
                let id = child.id().unwrap_or_default();
                return Err(format!("the last engine still works (process {id})").into());
            }
            *left = None;
        }
        Ok(())
    }
}

#[test]
fn a_log_is_passed_on_line_by_line_and_in_bounded_parts() {
    let long = "x".repeat(LINE as usize + 5);
    let log = format!("first\r\n{long}\n\nlast");
    let mut seen = vec![];
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    rt.block_on(follow(log.as_bytes(), |l| seen.push(l.to_string())));
    assert_eq!(seen, ["first", &long[..LINE as usize], "xxxxx", "", "last"]);
}

#[test]
fn delayed_signal_never_shortens_the_hip_drain() {
    let start = Instant::now();
    let by = start + Duration::from_secs(30);
    assert_eq!(after_signal(by, start + Duration::from_secs(5)), by);
    let delayed = start + Duration::from_secs(15);
    assert_eq!(after_signal(by, delayed), delayed + Duration::from_secs(20));
}
