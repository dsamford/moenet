//! Notices a dead connection whose packets just vanish. Any bytes count, so a
//! slow line is not a silent one.
use std::{
    future::Future,
    io,
    pin::Pin,
    task::{ready, Context, Poll},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, ReadBuf},
    time::{sleep, Instant, Sleep},
};

/// Silence is counted in so many steps.
const STEPS: u32 = 20;
/// Missing signs of life in a row that mean a loss. TCP doubles the pause
/// between its retries: after the one at 7.75 s the next comes at 15.75 s, and
/// the last sign of life may be 5 s older. So an interruption of 10 s is often
/// 21 s of silence. With signs every 5 s, this allows 25 s.
const MISSED: u32 = 5;

/// How long a peer may be silent that gives a sign of life every `beat`.
pub fn limit(beat: Duration) -> Duration {
    beat * MISSED
}

/// Fails once a reader has waited for bytes too long. Only time in which this
/// program runs and waits counts: if it sleeps, is starved or is busy with its
/// own consumer, that is one step, however long it takes.
pub struct Heard<R> {
    inner: R,
    limit: Option<Duration>,
    /// The peer may still be starting before its first byte.
    begun: bool,
    steps: u32,
    next: Option<Pin<Box<Sleep>>>,
}

impl<R> Heard<R> {
    /// Without a limit, nothing changes.
    pub fn new(inner: R, limit: Option<Duration>) -> Self {
        Self { inner, limit, begun: false, steps: 0, next: None }
    }

    pub fn limited(&self) -> bool {
        self.limit.is_some()
    }

    pub fn set(&mut self, limit: Duration) {
        (self.limit, self.steps, self.next) = (Some(limit), 0, None);
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for Heard<R> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let me = &mut *self;
        // Always first, so bytes that are here already win over the clock.
        if let Poll::Ready(r) = Pin::new(&mut me.inner).poll_read(c, b) {
            (me.begun, me.steps) = (true, 0);
            return Poll::Ready(r);
        }
        let Some(limit) = me.limit.filter(|_| me.begun) else { return Poll::Pending };
        let step = limit / STEPS;
        let next = me.next.get_or_insert_with(|| Box::pin(sleep(step)));
        loop {
            ready!(next.as_mut().poll(c));
            // The first step may have begun before the last byte.
            if me.steps == STEPS {
                let text = format!("the other end has been silent for {:.0} s", limit.as_secs_f64());
                return Poll::Ready(Err(io::Error::new(io::ErrorKind::TimedOut, text)));
            }
            me.steps += 1;
            next.as_mut().reset(Instant::now() + step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        io::{duplex, AsyncReadExt, AsyncWriteExt},
        time::timeout,
    };

    const LIMIT: Duration = Duration::from_millis(400);

    #[tokio::test(flavor = "current_thread")]
    async fn only_silence_after_the_first_byte_counts() {
        let (mut a, b) = duplex(64);
        let mut r = Heard::new(b, Some(LIMIT));
        assert!(timeout(LIMIT * 3, r.read_u8()).await.is_err());
        // Single bytes, far apart, for much longer than the limit.
        let slow = async {
            for _ in 0..12 {
                a.write_u8(1).await.unwrap();
                sleep(LIMIT / 4).await;
            }
        };
        let read = async {
            for _ in 0..12 {
                r.read_u8().await.unwrap();
            }
            (Instant::now(), r.read_u8().await.unwrap_err())
        };
        let ((), (last, e)) = tokio::join!(slow, read);
        assert_eq!(e.kind(), io::ErrorKind::TimedOut);
        assert!(last.elapsed() >= LIMIT, "{:?}", last.elapsed());
    }

    /// A program that didn't run finds the bytes that came meanwhile, and the
    /// peer gets its time again if there are none yet.
    #[tokio::test(flavor = "current_thread")]
    async fn a_program_that_did_not_run_loses_nothing() {
        let (mut a, b) = duplex(64);
        let mut r = Heard::new(b, Some(LIMIT));
        a.write_u8(1).await.unwrap();
        r.read_u8().await.unwrap();
        for _ in 0..3 {
            assert!(timeout(LIMIT / 8, r.read_u8()).await.is_err());
            std::thread::sleep(LIMIT * 2);
        }
        assert!(timeout(LIMIT / 8, r.read_u8()).await.is_err());
        a.write_u8(2).await.unwrap();
        assert_eq!(r.read_u8().await.unwrap(), 2);
    }
}
