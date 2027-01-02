//! Pinned local transport subprocess. Only the dial side ever runs here.
//! Dedicated bounded pipes keep large full-duplex frames from deadlocking.
use super::*;
use crate::{verify, Artifact};
use std::{
    io::{Read, Write},
    process::{Child, Command, Stdio},
    sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError},
    thread,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Link {
    direction: String,
    protocol: String,
    plan_sha256: String,
    peer_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Endpoint {
    transport: Artifact,
    link: Artifact,
    timeout_ms: u64,
    /// Only the first readiness record includes authentication and loading
    /// the checkpoint. Once open, use the regular operation timeout.
    startup_timeout_ms: Option<u64>,
}
impl Endpoint {
    pub(super) fn startup(&self) -> Result<Duration> {
        let ms = self.startup_timeout_ms.unwrap_or(self.timeout_ms);
        if !(1..=1_800_000).contains(&ms) {
            return Err("invalid remote startup timeout".into());
        }
        Ok(Duration::from_millis(ms))
    }
    pub fn validate(&self) -> Result<()> {
        self.startup()?;
        if !(1..=600000).contains(&self.timeout_ms) {
            return Err("invalid remote operation timeout".into());
        }
        verify(&self.transport.file, &self.transport.sha256)?;
        verify(&self.link.file, &self.link.sha256)?;
        if self
            .link
            .file
            .metadata()
            .map_err(|_| "link stat failed")?
            .len()
            > 65536
        {
            return Err("link plan too large".into());
        }
        let file = std::fs::File::open(&self.link.file).map_err(|_| "link unavailable")?;
        let link: Link =
            serde_json::from_reader(file).map_err(|_| "missing remote transport pins")?;
        let hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|x| x.is_ascii_hexdigit() && !x.is_ascii_uppercase())
        };
        if link.direction != "dial"
            || link.protocol != "moenet-prefill/2"
            || !hash(&link.plan_sha256)
            || !hash(&link.peer_sha256)
        {
            return Err("remote inference requires pinned prefill/2 dialer".into());
        }
        Ok(())
    }
    pub fn open(&self, contract: Contract) -> Result<Pipe> {
        self.validate()?;
        let child = Command::new(&self.transport.file)
            .arg(&self.link.file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "transport launch failed")?;
        Pipe::start(child, contract, Duration::from_millis(self.timeout_ms))
    }
}

/// Most frames on their way to a worker and back.
const MOST: usize = moenet_reference::prefill::MAX_DEPTH as usize;

pub(super) struct Pipe {
    child: Child,
    writer: Option<SyncSender<Vec<u8>>>,
    replies: Receiver<Result<Option<Vec<u8>>>>,
    timeout: Duration,
    closed: bool,
}

fn replies(
    mut r: impl Read,
    c: Contract,
    send: &SyncSender<Result<Option<Vec<u8>>>>,
) -> Result<()> {
    let ready = wire::exact(&mut r, super::READY)?;
    send.send(Ok(Some(ready)))
        .map_err(|_| "controller closed")?;
    loop {
        let mut h = [0; 16];
        if r.read(&mut h[..1]).map_err(|_| "remote read error")? == 0 {
            return Ok(());
        }
        r.read_exact(&mut h[1..])
            .map_err(|_| "short remote frame")?;
        let [magic, seq, first, packed] = fields(&h);
        let (pos, rows) = match c.canonical_magic(magic)? {
            0x3147534d => (packed >> 16, packed & 65535),
            0x3247534d => (packed >> 6, (packed & 63) + 1),
            _ => return Err("unexpected remote response".into()),
        };
        if first != c.first || c.header(seq, pos, rows)? != h {
            return Err("wrong remote stream".into());
        }
        let mut b = vec![0; c.plain().reply_size(rows)?];
        b[..16].copy_from_slice(&h);
        let short = |_| "truncated residual or readout";
        r.read_exact(&mut b[16..]).map_err(short)?;
        let end = b.len();
        b.resize(c.announced(&b[end - 32..], rows)?, 0);
        r.read_exact(&mut b[end..]).map_err(short)?;
        send.send(Ok(Some(b))).map_err(|_| "controller closed")?;
    }
}
pub(super) fn fields<const N: usize>(b: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}
impl Pipe {
    pub(super) fn start(child: Child, c: Contract, timeout: Duration) -> Result<Self> {
        // One coordinator call emits at most one tile, its frames and a few
        // control messages. Session limits them to what the worker offered.
        let (tx, rx) = sync_channel::<Vec<u8>>(256);
        // Room for a full window. A prompt pipeline takes replies only between
        // other steps, and a link that stands still must not stop the worker.
        let (send, replies_rx) = sync_channel(MOST + 2);
        let mut pipe = Self {
            child,
            timeout,
            replies: replies_rx,
            writer: Some(tx),
            closed: false,
        };
        let mut stdin = pipe.child.stdin.take().ok_or("missing dialer input")?;
        let stdout = pipe.child.stdout.take().ok_or("missing dialer output")?;
        let error = send.clone();
        thread::Builder::new()
            .spawn(move || {
                for batch in rx {
                    if stdin.write_all(&batch).and_then(|_| stdin.flush()).is_err() {
                        let _ = error.send(Err("transport request write failed".into()));
                        break;
                    }
                }
            })
            .map_err(|_| "dialer writer thread")?;
        thread::Builder::new()
            .spawn(move || {
                let result = replies(stdout, c, &send);
                let _ = send.send(result.map(|_| None));
            })
            .map_err(|_| "dialer reader thread")?;
        Ok(pipe)
    }
    pub fn send(&self, b: Vec<u8>) -> Result<()> {
        lifetime::boundary()?;
        self.writer
            .as_ref()
            .ok_or("closed transport")?
            .try_send(b)
            .map_err(|_| "dialer unavailable or stalled".into())
    }
    fn receive(
        &self,
        timeout: Duration,
        check: impl Fn() -> Result<()>,
    ) -> Result<Option<Vec<u8>>> {
        let start = Instant::now();
        loop {
            check()?;
            let left = timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err("remote worker response timeout".into());
            }
            match self
                .replies
                .recv_timeout(left.min(Duration::from_millis(100)))
            {
                Ok(reply) => return reply,
                Err(RecvTimeoutError::Disconnected) => return Err("transport reader exited".into()),
                Err(RecvTimeoutError::Timeout) => (),
            }
        }
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        self.receive(self.timeout, lifetime::boundary)?
            .ok_or("premature remote EOF".into())
    }
    /// The worker's first reply, once it is connected and has loaded.
    pub(super) fn first(&self, timeout: Duration) -> Result<Vec<u8>> {
        let check = || {
            lifetime::boundary()?;
            if crate::stage::serve::stopping() {
                return Err("the service is stopping".into());
            }
            Ok(())
        };
        self.receive(timeout, check)?
            .ok_or("premature remote EOF".into())
    }
    /// The next reply, if it is here.
    pub fn poll(&self) -> Result<Option<Vec<u8>>> {
        match self.replies.try_recv() {
            Ok(reply) => Ok(Some(reply?.ok_or("premature remote EOF")?)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err("transport reader exited".into()),
        }
    }
    pub fn timeout(&self) -> Duration {
        self.timeout
    }
    /// Whether the link still stands and owes nothing. Only between answers.
    pub fn idle(&mut self) -> bool {
        matches!(self.replies.try_recv(), Err(TryRecvError::Empty))
            && matches!(self.child.try_wait(), Ok(None))
    }
    fn wait(&mut self, timeout: Duration) -> Result<()> {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().map_err(|_| "dialer wait failed")? {
                self.closed = true;
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("transport exited with {status}"))
                };
            }
            if start.elapsed() >= timeout {
                return Err("transport shutdown timeout".into());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    /// End the link at once and not in order. The worker sees a broken
    /// connection, so its model may stay loaded for the next one.
    pub fn interrupt(&mut self) {
        // Only the local TLS dialer, which holds no rows that count.
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.writer.take();
        self.closed = true;
    }
    pub fn finish(&mut self) -> Result<()> {
        self.writer.take();
        // No batch is open. A stop signal is the usual reason to be here, so
        // it must not end the wait for the worker's own end.
        if self.receive(self.timeout, || Ok(()))?.is_some() {
            return Err("extra remote reply".into());
        }
        self.wait(self.timeout)
    }
}
impl Drop for Pipe {
    fn drop(&mut self) {
        self.writer.take();
        if !self.closed && self.wait(Duration::from_secs(2)).is_err() && !self.closed {
            // This is only the local TLS dialer. The listener owns graceful
            // draining and reaping of its GPU worker on lost connections.
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
#[test]
fn cold_start_deadline_does_not_extend_frame_waits() -> Result<()> {
    let pin = json!({"file":"test","sha256":"00".repeat(32)});
    let mut e: Endpoint = serde_json::from_value(json!({
        "transport":pin, "link":pin, "timeout_ms":15000
    }))
    .unwrap();
    assert_eq!(e.startup()?, Duration::from_secs(15));
    e.startup_timeout_ms = Some(1_800_000);
    assert_eq!(e.startup()?, Duration::from_secs(1800));
    assert_eq!(e.timeout_ms, 15_000);
    for invalid in [0, 1_800_001, u64::MAX] {
        e.startup_timeout_ms = Some(invalid);
        assert!(e.startup().is_err());
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn flash_pipe_preserves_replacement_rows_and_rejects_partial_replies() -> Result<()> {
    for format in [wire::FeatureFormat::Float32, wire::FeatureFormat::Int8] {
        let c = Contract::for_family(Family::Flash, 3, 50, &"ab".repeat(32))?.with_link(format)?;
        // The second reply enters the extended position range. The
        // last replaces two rejected rows from the preceding draft batch.
        let cases = [
            (1, 65520, 16, 127.),
            (2, 65536, 4, -127.),
            (3, 65538, 4, 254.),
        ];
        let mut stream = vec![0; super::READY];
        for (seq, pos, n, value) in cases {
            stream.extend(c.header(seq, pos, n)?);
            c.write_residual(&mut stream, &vec![value; n as usize * c.stride()])?;
            wire::Batch::capture(c, pos, n, vec![])?.send(&mut stream, seq, pos, n)?;
        }
        let (send, rx) = sync_channel(4);
        replies(&stream[..], c, &send)?;
        assert_eq!(rx.try_recv().unwrap()?.unwrap().len(), super::READY);
        for (seq, pos, n, value) in cases {
            let b = rx.try_recv().unwrap()?.unwrap();
            let (rows, taps) = c.parse(&b, seq, pos, n)?;
            assert!(taps.is_empty());
            assert_eq!(rows.len(), n as usize * c.stride());
            assert!(rows.iter().all(|&x| x == value));
        }
        let end = stream.len();
        for truncated in [true, false] {
            let (send, rx) = sync_channel(4);
            let tail = if truncated {
                &stream[..end - 1]
            } else {
                stream[end - 8] = 1; // Flash cannot announce a Nano readout.
                &stream[..]
            };
            assert!(replies(tail, c, &send).is_err());
            assert_eq!(rx.try_iter().count(), 3);
        }
    }
    Ok(())
}
