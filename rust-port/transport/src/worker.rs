//! The launcher owns and reaps the worker. A link failure closes stdin first
//! and drains stdout for a bounded grace period so a GPU batch may finish.
use super::{relay, Result, Worker};
use std::{
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite},
    process::{Child, ChildStdout, Command},
    time::{sleep_until, timeout, timeout_at, Instant},
};

pub(crate) async fn run(
    worker: &Worker,
    socket: impl AsyncRead + AsyncWrite + Unpin,
    timing: relay::Timing,
    grace: Duration,
) -> Result<()> {
    let mut child = Command::new(&worker.exe)
        .arg("prefill")
        .arg(&worker.plan)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    // Both pipes are requested at spawn. Even a local pipe setup failure
    // must not bypass the bounded wait and reap path.
    let input = child.stdin.take();
    let mut output = child.stdout.take();
    let end = relay::InputEnd::default();
    let mut exited = None;
    let transfer = if let (Some(stdin), Some(stdout)) = (input, output.as_mut()) {
        // The future owns stdin, but only borrows stdout. Dropping it on
        // either error or timeout closes input without breaking final writes.
        let bridge = relay::run(socket, stdout, stdin, timing, Some(&end));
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
                            exited=Some(status);
                            if !status.success() {
                                break Err(worker_failure(status));
                            }
                            if end.at.get().is_none() {
                                break Err("prefill worker exited before input EOF".into());
                            }
                            end.success.notify_one();
                            // The operating system may still have a reply
                            // buffered after a successful worker exit.
                        }
                        Err(e) => break Err(format!("prefill worker wait failed: {e}").into()),
                    }
                }
                result = &mut bridge => break result,
                _ = &mut drain_limit => break Err("prefill worker shutdown timeout".into()),
            }
        }
    } else {
        Err("missing prefill worker pipes".into())
    };
    if exited.is_none() {
        let by = end.at.get().unwrap_or_else(Instant::now) + grace;
        let status = reap(&mut child, output, by, transfer.is_err()).await?;
        if !status.success() {
            return Err(worker_failure(status));
        }
    }
    transfer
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

async fn reap(
    child: &mut Child,
    mut output: Option<ChildStdout>,
    by: Instant,
    _lost: bool,
) -> Result<ExitStatus> {
    #[cfg(unix)]
    let by = if _lost {
        signal_after_eof(child, &mut output, by)
            .await?
            .map_or(by, |at| after_signal(by, at))
    } else {
        by
    };
    match drain_until(child, &mut output, by).await {
        Ok(Ok(status)) => return Ok(status),
        Ok(Err(e)) => return Err(format!("prefill worker wait failed: {e}").into()),
        Err(_) => (),
    }
    // Check once more for an exit at the deadline. This is the only
    // forced-stop path and is followed by an explicit, bounded reap.
    if let Some(status) = child.try_wait()? {
        return Ok(status);
    }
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

#[test]
fn delayed_signal_never_shortens_the_hip_drain() {
    let start = Instant::now();
    let by = start + Duration::from_secs(30);
    assert_eq!(after_signal(by, start + Duration::from_secs(5)), by);
    let delayed = start + Duration::from_secs(15);
    assert_eq!(after_signal(by, delayed), delayed + Duration::from_secs(20));
}
