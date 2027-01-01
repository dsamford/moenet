//! A bandwidth limit for what this program sends. All connections into the
//! same kind of network share one budget, in the order in which they ask.
//! Only payload waits. Signs of life, short messages and the end of a
//! connection leave at once, but they still count.
use crate::class::Line;
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{ready, Context, Poll},
    time::Duration,
};
use tokio::{
    io::{self, AsyncWrite},
    time::{sleep, Instant, Sleep},
};

/// A large TLS record. Nobody gets more at a time.
const PIECE: usize = 16 << 10;
/// No payload of the engine is that short.
const SHORT: usize = 256;
/// Unused time that counts later. Short frames then leave at full speed, and
/// late timers don't cost bandwidth.
const SAVED: Duration = Duration::from_millis(20);

/// Bytes on the line for `n` bytes here: 22 more per TLS record, and IPv4
/// and TCP headers per packet of 1448 bytes.
fn cost(n: usize) -> u64 {
    let record = n + 22;
    (record + 52 * record.div_ceil(1448)) as u64
}

pub struct Budget {
    /// None: no limit.
    bytes_per_second: Option<u64>,
    /// When everything promised so far has left.
    free: Mutex<Option<Instant>>,
}

impl Budget {
    pub fn new(mbps: Option<u32>) -> Self {
        Self { bytes_per_second: mbps.map(|n| u64::from(n.max(1)) * 125_000), free: Mutex::new(None) }
    }

    /// When these bytes may leave. None without a limit.
    fn reserve(&self, now: Instant, n: usize) -> Option<Instant> {
        let rate = self.bytes_per_second?;
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let early = now.checked_sub(SAVED).unwrap_or(now);
        let start = free.map_or(early, |t| t.max(early));
        *free = Some(start + Duration::from_nanos(cost(n) * 1_000_000_000 / rate));
        Some(start)
    }
}

/// Where a connection's budget comes from.
pub trait Source {
    fn budget(&self) -> &Budget;
}

impl Source for Arc<Line> {
    /// Follows the class, also while the connection lives.
    fn budget(&self) -> &Budget {
        Line::budget(self)
    }
}

/// For a limit of its own, on top of the one for the line.
impl Source for Arc<Budget> {
    fn budget(&self) -> &Budget {
        self
    }
}

pub struct Limited<W, S = Arc<Line>> {
    inner: W,
    line: S,
    /// Bytes that may leave once `wait` has passed.
    granted: usize,
    wait: Option<Pin<Box<Sleep>>>,
}

impl<W, S> Limited<W, S> {
    pub fn new(inner: W, line: S) -> Self {
        Self { inner, line, granted: 0, wait: None }
    }
}

impl<W: AsyncWrite + Unpin, S: Source + Unpin> AsyncWrite for Limited<W, S> {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
        let me = &mut *self;
        if b.len() <= SHORT {
            let n = ready!(Pin::new(&mut me.inner).poll_write(c, b))?;
            me.line.budget().reserve(Instant::now(), n);
            return Poll::Ready(Ok(n));
        }
        if me.granted == 0 {
            let (now, n) = (Instant::now(), b.len().min(PIECE));
            let Some(at) = me.line.budget().reserve(now, n) else {
                return Pin::new(&mut me.inner).poll_write(c, b);
            };
            me.granted = n;
            me.wait = (at > now).then(|| Box::pin(sleep(at - now)));
        }
        if let Some(w) = &mut me.wait {
            ready!(w.as_mut().poll(c));
            me.wait = None;
        }
        // The rest of a grant stays for the next call.
        let n = ready!(Pin::new(&mut me.inner).poll_write(c, &b[..b.len().min(me.granted)]))?;
        me.granted -= n;
        Poll::Ready(Ok(n))
    }

    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(c)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class::tests::limited_line;
    use tokio::{
        io::{duplex, AsyncReadExt, AsyncWriteExt},
        time::timeout,
    };

    /// Without real time: different sizes, and timers that are up to 9 ms late.
    #[test]
    fn the_rate_holds() {
        for mbps in [1, 50, 1000] {
            let b = Budget::new(Some(mbps));
            let begin = Instant::now() + Duration::from_secs(9);
            let mut now = begin;
            let (mut bytes, mut i) = (0, 0u64);
            while bytes < u64::from(mbps) * 125_000 * 4 {
                let n = [PIECE, 13_840, 300, 7000][(i % 4) as usize];
                let at = b.reserve(now, n).unwrap();
                now = now.max(at + Duration::from_micros(i * 7919 % 9000));
                bytes += cost(n);
                i += 1;
            }
            let rate = (bytes * 8) as f64 / (now - begin).as_secs_f64() / 1e6;
            assert!((rate / f64::from(mbps) - 1.).abs() < 0.04, "{rate} of {mbps}");
        }
    }

    /// A break doesn't buy more than 20 ms.
    #[test]
    fn a_pause_saves_little() {
        let b = Budget::new(Some(8));
        let now = Instant::now() + Duration::from_secs(9);
        b.reserve(now, PIECE);
        let later = now + Duration::from_secs(5);
        let mut sent = 0;
        while b.reserve(later, 1000).unwrap() <= later {
            sent += cost(1000);
        }
        assert!((20_000..=21_100).contains(&sent), "{sent}");
    }

    /// Real time, two connections on one budget. Nothing is lost or changed.
    #[tokio::test]
    async fn two_connections_share_a_limit() {
        let line = limited_line(50);
        let data: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        let begin = Instant::now();
        let one = || async {
            let (a, mut b) = duplex(8 << 10);
            let mut w = Limited::new(a, line.clone());
            let mut got = vec![];
            let send = async {
                w.write_all(&data).await.unwrap();
                w.shutdown().await.unwrap();
            };
            let (_, r) = tokio::join!(send, b.read_to_end(&mut got));
            r.unwrap();
            assert!(got == data);
        };
        tokio::join!(one(), one());
        let bits = 2. * data.len() as f64 / PIECE as f64 * cost(PIECE) as f64 * 8.;
        let rate = bits / begin.elapsed().as_secs_f64() / 1e6;
        // A busy computer may make it slower, but never faster.
        assert!(rate < 52.5 && rate > 30., "{rate}");
    }

    /// Short messages and the end don't wait behind payload.
    #[tokio::test]
    async fn signs_of_life_and_the_end_pass_a_full_budget() {
        let line = limited_line(1);
        let soon = Duration::from_millis(500);
        // About 5 s of other traffic.
        let all = line.budget();
        for _ in 0..40 {
            all.reserve(Instant::now(), PIECE);
        }
        let (a, mut b) = duplex(1 << 20);
        let mut w = Limited::new(a, line.clone());
        assert!(timeout(Duration::from_millis(50), w.write(&[1; 4000])).await.is_err());
        timeout(soon, w.write_all(&[2; 4])).await.unwrap().unwrap();
        timeout(soon, w.shutdown()).await.unwrap().unwrap();
        let mut got = vec![];
        timeout(soon, b.read_to_end(&mut got)).await.unwrap().unwrap();
        assert_eq!(got, [2; 4]);
    }

    #[tokio::test]
    async fn without_a_limit_nothing_changes() {
        let (a, mut b) = duplex(1 << 20);
        let mut w = Limited::new(a, limited_line(0));
        assert_eq!(w.write(&[7; 100_000]).await.unwrap(), 100_000);
        drop(w);
        let mut got = vec![];
        b.read_to_end(&mut got).await.unwrap();
        assert_eq!(got.len(), 100_000);
    }
}
