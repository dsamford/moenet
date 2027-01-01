//! A Windows pipe can't close one direction only, but the end of a session
//! needs that. So each piece of data has its length before it, and length 0
//! is the end of this direction. Both ends are `moenet-net` on one computer.
use std::{
    io::{Error, ErrorKind, Result},
    pin::Pin,
    task::{ready, Context, Poll},
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

const MAX: usize = 64 << 10;

pub struct Framed<T> {
    inner: T,
    /// The length that is being read, and how many of its bytes are here.
    head: [u8; 4],
    have: usize,
    left: usize,
    ended: bool,
    /// Accepted from the caller, and how much of it is sent.
    out: Vec<u8>,
    sent: usize,
    closed: bool,
}

impl<T> Framed<T> {
    pub fn new(inner: T) -> Self {
        Self { inner, head: [0; 4], have: 0, left: 0, ended: false, out: vec![], sent: 0, closed: false }
    }
}

impl<T: AsyncWrite + Unpin> Framed<T> {
    fn drain(&mut self, c: &mut Context<'_>) -> Poll<Result<()>> {
        while self.sent < self.out.len() {
            match ready!(Pin::new(&mut self.inner).poll_write(c, &self.out[self.sent..]))? {
                0 => return Poll::Ready(Err(ErrorKind::WriteZero.into())),
                n => self.sent += n,
            }
        }
        self.out.clear();
        self.sent = 0;
        Poll::Ready(Ok(()))
    }
}

impl<T: AsyncRead + Unpin> AsyncRead for Framed<T> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<Result<()>> {
        let s = &mut *self;
        if b.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        while s.left == 0 {
            if s.ended {
                return Poll::Ready(Ok(()));
            }
            let mut head = ReadBuf::new(&mut s.head[s.have..]);
            ready!(Pin::new(&mut s.inner).poll_read(c, &mut head))?;
            match head.filled().len() {
                // The other program has closed the pipe. This must not become
                // an error: Windows cancels a write that is still waiting when
                // its program closes the pipe. Only the end marker can get lost
                // that way, since it is sent after all data has left.
                0 if s.have == 0 => s.ended = true,
                0 => return Poll::Ready(Err(ErrorKind::UnexpectedEof.into())),
                n => s.have += n,
            }
            if s.have == 4 {
                s.have = 0;
                s.left = u32::from_le_bytes(s.head) as usize;
                s.ended = s.left == 0;
                if s.left > MAX {
                    return Poll::Ready(Err(Error::new(ErrorKind::InvalidData, "damaged local pipe")));
                }
            }
        }
        let n = b.remaining().min(s.left);
        let mut part = ReadBuf::new(b.initialize_unfilled_to(n));
        ready!(Pin::new(&mut s.inner).poll_read(c, &mut part))?;
        let n = part.filled().len();
        if n == 0 {
            return Poll::Ready(Err(ErrorKind::UnexpectedEof.into()));
        }
        b.advance(n);
        s.left -= n;
        Poll::Ready(Ok(()))
    }
}

/// Like a buffered writer: what `poll_write` took is only sure to leave with a flush.
impl<T: AsyncWrite + Unpin> AsyncWrite for Framed<T> {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<Result<usize>> {
        if self.closed {
            return Poll::Ready(Err(ErrorKind::BrokenPipe.into()));
        }
        ready!(self.drain(c))?;
        let n = b.len().min(MAX);
        if n > 0 {
            self.out.extend_from_slice(&(n as u32).to_le_bytes());
            self.out.extend_from_slice(&b[..n]);
            if let Poll::Ready(Err(e)) = self.drain(c) {
                return Poll::Ready(Err(e));
            }
        }
        Poll::Ready(Ok(n))
    }

    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<Result<()>> {
        ready!(self.drain(c))?;
        Pin::new(&mut self.inner).poll_flush(c)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<Result<()>> {
        if !self.closed {
            self.closed = true;
            self.out.extend_from_slice(&[0; 4]);
        }
        self.poll_flush(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{duplex, split, AsyncReadExt, AsyncWriteExt};

    fn run(f: impl std::future::Future<Output = ()>) {
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(f);
    }

    #[test]
    fn one_direction_ends_and_the_other_goes_on() {
        // A tiny pipe cuts every length and every piece.
        for size in [1, 3, 7, 100_000] {
            run(async {
                let (a, b) = duplex(size);
                let (mut ar, mut aw) = split(Framed::new(a));
                let (mut br, mut bw) = split(Framed::new(b));
                let n = if size < 100 { 5_000 } else { 300_000 };
                let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
                let one = async {
                    aw.write_all(&data).await.unwrap();
                    aw.shutdown().await.unwrap();
                    assert!(aw.write(b"x").await.is_err());
                    let mut back = vec![];
                    ar.read_to_end(&mut back).await.unwrap();
                    assert_eq!(back, data);
                };
                let two = async {
                    // The answer starts only after the end was seen.
                    let mut got = vec![];
                    br.read_to_end(&mut got).await.unwrap();
                    bw.write_all(&got).await.unwrap();
                    bw.shutdown().await.unwrap();
                    assert_eq!(br.read(&mut [0; 9]).await.unwrap(), 0);
                };
                tokio::join!(one, two);
            });
        }
    }

    #[test]
    fn a_lost_program_and_damage_are_noticed() {
        run(async {
            for (bytes, end) in [
                (&b""[..], None),
                (&[2, 0], Some(ErrorKind::UnexpectedEof)),
                (&[2, 0, 0, 0, 7], Some(ErrorKind::UnexpectedEof)),
                (&[1, 0, 1, 0], Some(ErrorKind::InvalidData)),
                (&[255; 4], Some(ErrorKind::InvalidData)),
            ] {
                let (mut a, b) = duplex(64);
                a.write_all(bytes).await.unwrap();
                drop(a);
                let r = Framed::new(b).read_to_end(&mut vec![]).await;
                assert_eq!(r.err().map(|e| e.kind()), end);
            }
        });
    }
}
