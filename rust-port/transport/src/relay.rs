//! Chain and prefill v1 keep their existing byte streams. Both v2 protocols
//! keep a tiny framing layer entirely inside mutually authenticated TLS.
//! Frames do not change worker record boundaries or GPU frame widths.
use crate::{silence::{self, Heard}, Result};
use std::{cell::Cell, time::Duration};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    sync::Notify,
    time::{sleep_until, timeout, Instant},
};

#[derive(Clone, Copy)]
pub struct Timing {
    pub idle: Duration,
    pub heartbeat: Option<Duration>,
    /// How often the other end gives a sign of life, if that is known. Without
    /// it, two of them in a row have to show it first.
    pub peer: Option<Duration>,
}

const MAX: usize = 64 << 10;
const HEARTBEAT: u32 = 0;
const FIN: u32 = u32::MAX;
/// The usual pause between signs of life. Ends that take longer, or give none,
/// have until `idle`.
const BEAT: Duration = Duration::from_secs(5);

#[derive(Default)]
pub struct InputEnd {
    pub at: Cell<Option<Instant>>,
    pub notify: Notify,
    pub success: Notify,
}

impl InputEnd {
    fn close(&self) {
        self.at.set(Some(Instant::now()));
        self.notify.notify_one();
    }
}

async fn pump(
    mut from: impl AsyncRead + Unpin,
    mut to: impl AsyncWrite + Unpin,
    last: &Cell<Instant>,
    status: Option<&Notify>,
) -> io::Result<()> {
    let mut data = vec![0; MAX];
    loop {
        let n = from.read(&mut data).await?;
        if n == 0 {
            if let Some(status) = status {
                status.notified().await;
            }
            return to.shutdown().await;
        }
        to.write_all(&data[..n]).await?;
        to.flush().await?;
        last.set(Instant::now());
    }
}

// Reset the deadline on progress by the consumer. No unbounded spool of
// activations and no heartbeat can bypass a stalled payload write.
async fn deliver(
    to: &mut (impl AsyncWrite + Unpin),
    mut data: &[u8],
    idle: Duration,
) -> Result<()> {
    while !data.is_empty() {
        let n = timeout(idle, to.write(data))
            .await
            .map_err(|_| "transport write timeout")??;
        if n == 0 {
            return Err("transport short write".into());
        }
        data = &data[n..];
    }
    timeout(idle, to.flush())
        .await
        .map_err(|_| "transport flush timeout")??;
    Ok(())
}

async fn send(
    mut source: impl AsyncRead + Unpin,
    mut wire: impl AsyncWrite + Unpin,
    heartbeat: Duration,
    idle: Duration,
    status: Option<&Notify>,
) -> Result<()> {
    let mut buf = vec![0; MAX + 4];
    loop {
        // Only single read() is cancelled. Neither write_all nor a
        // partially read length field is ever restarted on a timer tick.
        let (header, len) = match timeout(heartbeat, source.read(&mut buf[4..])).await {
            Err(_) => (HEARTBEAT, 0),
            Ok(Ok(0)) => {
                // A child closing stdout is not proof of success. Only
                // send FIN after its exit code has also been checked.
                if let Some(status) = status {
                    let gate = status.notified();
                    tokio::pin!(gate);
                    while timeout(heartbeat, &mut gate).await.is_err() {
                        deliver(&mut wire, &HEARTBEAT.to_be_bytes(), idle).await?;
                    }
                }
                (FIN, 0)
            }
            Ok(Ok(n)) => (n as u32, n),
            Ok(Err(e)) => return Err(e.into()),
        };
        buf[..4].copy_from_slice(&header.to_be_bytes());
        deliver(&mut wire, &buf[..4 + len], idle).await?;
        if header == FIN {
            timeout(idle, wire.shutdown())
                .await
                .map_err(|_| "transport close timeout")??;
            return Ok(());
        }
    }
}

async fn frame(wire: &mut (impl AsyncRead + Unpin), buf: &mut [u8]) -> Result<u32> {
    let n = wire.read_u32().await?;
    match n {
        HEARTBEAT => (),
        FIN => {
            // Verify clean TLS EOF. Reject trailing records after a FIN.
            if wire.read(&mut buf[..1]).await? != 0 {
                return Err("bytes after transport FIN".into());
            }
        }
        n if n <= MAX as u32 => {
            wire.read_exact(&mut buf[..n as usize]).await?;
        }
        _ => return Err("invalid transport frame size".into()),
    }
    Ok(n)
}

async fn receive(
    wire: impl AsyncRead + Unpin,
    mut destination: impl AsyncWrite + Unpin,
    idle: Duration,
    peer: Option<Duration>,
) -> Result<()> {
    let mut wire = Heard::new(wire, peer.map(silence::limit));
    let mut buf = vec![0; MAX];
    let mut beat: Option<Instant> = None;
    loop {
        // Only a complete incoming frame demonstrates peer liveness.
        // Local sends and outbound heartbeats never reset this deadline.
        let header = timeout(idle, frame(&mut wire, &mut buf))
            .await
            .map_err(|_| "transport idle timeout")??;
        match header {
            HEARTBEAT => {
                // Two in a row, so a delayed one can't look like a fast peer.
                if !wire.limited() && beat.is_some_and(|b| b.elapsed() < 2 * BEAT) {
                    wire.set(silence::limit(BEAT));
                }
                beat = Some(Instant::now());
            }
            FIN => {
                timeout(idle, destination.shutdown())
                    .await
                    .map_err(|_| "local output close timeout")??;
                return Ok(());
            }
            n => {
                beat = None;
                deliver(&mut destination, &buf[..n as usize], idle).await?
            }
        }
    }
}

pub async fn run(
    socket: impl AsyncRead + AsyncWrite + Unpin,
    source: impl AsyncRead + Unpin,
    destination: impl AsyncWrite + Unpin,
    timing: Timing,
    end: Option<&InputEnd>,
) -> Result<()> {
    let (input, output) = io::split(socket);
    let last = Cell::new(Instant::now());
    let incoming = async {
        match timing.heartbeat {
            None => pump(input, destination, &last, None).await?,
            Some(_) => receive(input, destination, timing.idle, timing.peer).await?,
        }
        // Both pumps own their writer. Child stdin has closed before
        // this notification, even if the final reply is still pending.
        if let Some(end) = end {
            end.close();
        }
        Result::Ok(())
    };
    let outgoing = async {
        match timing.heartbeat {
            None => pump(source, output, &last, end.map(|e| &e.success)).await?,
            Some(interval) => {
                send(
                    source,
                    output,
                    interval,
                    timing.idle,
                    end.map(|e| &e.success),
                )
                .await?
            }
        }
        Result::Ok(())
    };
    let active = async {
        tokio::try_join!(incoming, outgoing)?;
        Ok(())
    };
    if timing.heartbeat.is_some() {
        return active.await;
    }
    // Legacy peers own application heartbeat framing. Preserve their
    // previous idle rule based on progress in either direction.
    let watchdog = async {
        loop {
            sleep_until(last.get() + timing.idle).await;
            if last.get().elapsed() >= timing.idle {
                break;
            }
        }
    };
    tokio::select! {
        result = active => result,
        _ = watchdog => Err("transport idle timeout".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test(flavor = "current_thread")]
    async fn idle_link_terminates_while_the_caller_is_still_open() {
        for heartbeat in [None, Some(Duration::from_millis(3))] {
            let (socket, _peer) = io::duplex(2048);
            let (source, _caller) = io::duplex(32);
            let timing = Timing {
                idle: Duration::from_millis(30),
                heartbeat,
                peer: None,
            };
            let error = run(socket, source, io::sink(), timing, None)
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), "transport idle timeout");
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn receiver_discards_heartbeat_and_demands_exact_fin() {
        let idle = Duration::from_secs(1);
        let mut wire = vec![];
        wire.extend_from_slice(&HEARTBEAT.to_be_bytes());
        wire.extend_from_slice(&3u32.to_be_bytes());
        wire.extend_from_slice(b"abc");
        wire.extend_from_slice(&FIN.to_be_bytes());
        let mut result = Vec::new();
        receive(wire.as_slice(), &mut result, idle, None).await.unwrap();
        assert_eq!(result, b"abc");
        for k in 0..wire.len() {
            assert!(receive(&wire[..k], io::sink(), idle, None).await.is_err());
        }
        wire.push(0);
        assert!(receive(wire.as_slice(), io::sink(), idle, None).await.is_err());
        assert!(receive(&65537u32.to_be_bytes()[..], io::sink(), idle, None)
            .await
            .is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn framed_duplex_preserves_payload_across_half_close() {
        let timing = Timing {
            idle: Duration::from_secs(5),
            heartbeat: Some(Duration::from_millis(5)),
            peer: None,
        };
        let (a, b) = io::duplex(4096);
        let mut up = Vec::new();
        let mut down = Vec::new();
        let data = vec![0xa5; 2 * MAX + 3];
        let end = InputEnd::default();
        let (mut writer, reader) = io::duplex(64);
        let send_late = async {
            end.notify.notified().await;
            tokio::time::sleep(Duration::from_millis(15)).await;
            writer.write_all(b"reply").await.unwrap();
            writer.shutdown().await.unwrap();
            end.success.notify_one();
        };
        let (tx, rx, ()) = tokio::join!(
            run(a, data.as_slice(), &mut down, timing, None),
            run(b, reader, &mut up, timing, Some(&end)),
            send_late
        );
        tx.unwrap();
        rx.unwrap();
        assert_eq!(data, up);
        assert_eq!(down, b"reply");
    }

    /// The peer's computer vanishes: no end, no error, just nothing more.
    #[tokio::test(flavor = "current_thread")]
    async fn a_peer_that_falls_silent_is_lost_long_before_the_idle_limit() {
        let beat = Duration::from_millis(50);
        let timing = Timing {
            idle: Duration::from_secs(600),
            heartbeat: Some(beat),
            peer: Some(beat),
        };
        let (socket, mut peer) = io::duplex(2048);
        let (source, _caller) = io::duplex(32);
        let began = Instant::now();
        let alive = async {
            for _ in 0..12 {
                peer.write_u32(HEARTBEAT).await.unwrap();
                tokio::time::sleep(beat).await;
            }
            Instant::now()
        };
        let (error, last) = tokio::join!(run(socket, source, io::sink(), timing, None), alive);
        let error = error.unwrap_err().to_string();
        assert!(error.contains("silent"), "{error}");
        assert!(began.elapsed() > beat * 12 && last.elapsed() < Duration::from_secs(60));
    }

    /// The engine doesn't read for much longer than the silence limit.
    #[tokio::test(flavor = "current_thread")]
    async fn a_busy_consumer_is_not_silence() {
        let beat = Duration::from_millis(50);
        let (mut wire, far) = io::duplex(1 << 20);
        for _ in 0..2 {
            wire.write_u32(3).await.unwrap();
            wire.write_all(b"abc").await.unwrap();
        }
        let (near, mut engine) = io::duplex(4);
        let late = async {
            tokio::time::sleep(beat * 30).await;
            wire.write_u32(FIN).await.unwrap();
            wire.shutdown().await.unwrap();
            let mut got = vec![];
            engine.read_to_end(&mut got).await.unwrap();
            got
        };
        let (r, got) = tokio::join!(receive(far, near, Duration::from_secs(600), Some(beat)), late);
        r.unwrap();
        assert_eq!(got, b"abcabc");
    }

    /// Time is made up here, so that the real limits can be used.
    async fn silent_after(beats: &[u64]) -> Duration {
        let (mut wire, far) = io::duplex(1 << 10);
        let peer = async {
            wire.write_u32(1).await.unwrap();
            wire.write_u8(7).await.unwrap();
            for s in beats {
                tokio::time::sleep(Duration::from_secs(*s)).await;
                wire.write_u32(HEARTBEAT).await.unwrap();
            }
            Instant::now()
        };
        let all = receive(far, io::sink(), Duration::from_secs(300), None);
        let end = async { all.await.unwrap_err(); Instant::now() };
        let (last, end) = tokio::join!(peer, end);
        end - last
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn only_a_peer_that_shows_its_signs_of_life_gets_the_short_limit() {
        let within = |d: Duration, a, b| assert!((a..=b).contains(&d.as_secs()), "{d:?}");
        within(silent_after(&[]).await, 300, 301);
        within(silent_after(&[5]).await, 300, 301);
        within(silent_after(&[60, 60]).await, 300, 301);
        within(silent_after(&[5, 5]).await, 25, 26);
    }
}
