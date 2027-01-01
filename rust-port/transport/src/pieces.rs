//! How an engine outlives a link. Between it and this program, both pipes
//! carry pieces: a length of 4 bytes, little-endian, and that many bytes.
//! Length 0 ends the link. Whatever comes before the engine's own 0 belongs
//! to the old link. A closed pipe ends the engine, as without pieces.
use std::{
    pin::Pin,
    task::{ready, Context, Poll},
};
use tokio::io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};

/// Of one piece. The engine refuses more as well.
pub const MAX: usize = 1 << 20;
const OWN: usize = 64 << 10;

/// The engine's input. It outlives the link that writes to it, so a piece that
/// the link left half written still becomes whole.
pub struct Input<W> {
    /// None once it is closed.
    to: Option<W>,
    piece: Vec<u8>,
    sent: usize,
}

impl<W: AsyncWrite + Unpin> Input<W> {
    pub fn new(to: W) -> Self {
        Self { to: Some(to), piece: vec![], sent: 0 }
    }

    pub fn is_open(&self) -> bool {
        self.to.is_some()
    }

    fn rest(&mut self, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        while self.sent < self.piece.len() {
            let to = self.to.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
            let n = ready!(Pin::new(&mut *to).poll_write(c, &self.piece[self.sent..]))?;
            if n == 0 {
                return Poll::Ready(Err(io::ErrorKind::WriteZero.into()));
            }
            self.sent += n;
        }
        self.piece.clear();
        self.sent = 0;
        Poll::Ready(Ok(()))
    }

    /// The link has ended.
    async fn end(&mut self) -> io::Result<()> {
        self.flush().await?;
        self.piece.extend([0; 4]);
        self.flush().await
    }
}

impl<W: AsyncWrite + Unpin> AsyncWrite for Input<W> {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
        ready!(self.rest(c))?;
        let n = b.len().min(OWN);
        // An empty piece would end the link.
        if n > 0 {
            self.piece.extend((n as u32).to_le_bytes());
            self.piece.extend(&b[..n]);
        }
        Poll::Ready(Ok(n))
    }

    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        ready!(self.rest(c))?;
        match &mut self.to {
            Some(to) => Pin::new(to).poll_flush(c),
            None => Poll::Ready(Ok(())),
        }
    }

    /// Closes the pipe: the coordinator ended the session in order.
    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.to.is_some() {
            ready!(self.as_mut().poll_flush(c))?;
            self.to = None;
        }
        Poll::Ready(Ok(()))
    }
}

/// The engine's output, without the lengths.
pub struct Output<R> {
    pub from: R,
    head: [u8; 4],
    have: usize,
    left: usize,
    /// The engine was told that the link has ended.
    asked: bool,
    /// The engine has answered.
    over: bool,
    /// The engine has written something, so it has loaded.
    pub spoke: bool,
}

impl<R: AsyncRead + Unpin> Output<R> {
    pub fn new(from: R) -> Self {
        Self { from, head: [0; 4], have: 0, left: 0, asked: false, over: false, spoke: false }
    }

    /// Reads up to the engine's answer, and throws the rest of the old link away.
    async fn discard(&mut self) -> io::Result<()> {
        let mut old = vec![0; OWN];
        while !self.over {
            if self.read(&mut old).await? == 0 && !self.over {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        Ok(())
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for Output<R> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let s = &mut *self;
        while s.left == 0 {
            if s.over {
                return Poll::Ready(Ok(()));
            }
            let mut head = ReadBuf::new(&mut s.head[s.have..]);
            ready!(Pin::new(&mut s.from).poll_read(c, &mut head))?;
            match head.filled().len() {
                0 if s.have == 0 => return Poll::Ready(Ok(())),
                0 => return Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into())),
                n => s.have += n,
            }
            if s.have == 4 {
                s.have = 0;
                s.left = u32::from_le_bytes(s.head) as usize;
                s.over = s.left == 0;
                s.spoke = true;
                if s.left > MAX || s.over && !s.asked {
                    return Poll::Ready(Err(io::Error::new(io::ErrorKind::InvalidData, "the engine broke the rules for pieces")));
                }
            }
        }
        let n = b.remaining().min(s.left);
        let mut part = ReadBuf::new(b.initialize_unfilled_to(n));
        ready!(Pin::new(&mut s.from).poll_read(c, &mut part))?;
        let got = part.filled().len();
        if got == 0 && n > 0 {
            return Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into()));
        }
        b.advance(got);
        s.left -= got;
        Poll::Ready(Ok(()))
    }
}

/// Ends the old link on both pipes. Afterwards the next byte of the output is
/// the first one of the next link. Both at once, because an engine that can't
/// write doesn't read.
pub async fn settle<W: AsyncWrite + Unpin, R: AsyncRead + Unpin>(input: &mut Input<W>, output: &mut Output<R>) -> io::Result<()> {
    output.asked = true;
    tokio::try_join!(input.end(), output.discard())?;
    (output.asked, output.over) = (false, false);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block<T>(f: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(f)
    }

    #[test]
    fn a_piece_is_whole_wherever_the_link_breaks() {
        block(async {
            // The pipe takes 7 bytes at a time, so the link dies inside a piece.
            let (to, mut engine) = io::duplex(7);
            let mut input = Input::new(to);
            let lost = tokio::time::timeout(std::time::Duration::from_millis(20), input.write_all(&[5; 100])).await;
            assert!(lost.is_ok(), "the first piece only waits in memory");
            let lost = tokio::time::timeout(std::time::Duration::from_millis(20), input.flush()).await;
            assert!(lost.is_err());
            let read = async {
                let mut all: Vec<u8> = vec![];
                let mut b = [0; 50];
                while all.len() < 108 {
                    let n = engine.read(&mut b).await.unwrap();
                    all.extend(&b[..n]);
                }
                all
            };
            let (end, all) = tokio::join!(input.end(), read);
            end.unwrap();
            let want = [&100u32.to_le_bytes()[..], &[5; 100], &[0; 4]].concat();
            assert_eq!(all, want);
            // In order: closed, and nothing else.
            input.shutdown().await.unwrap();
            assert!(!input.is_open());
            assert_eq!(engine.read(&mut [0; 9]).await.unwrap(), 0);
        });
    }

    #[test]
    fn old_output_never_reaches_the_next_link() {
        block(async {
            let old = [&9u32.to_le_bytes()[..], b"old reply"].concat();
            let new = [&3u32.to_le_bytes()[..], b"new"].concat();
            let all = [&old[..], &old, &[0; 4], &new].concat();
            // The old link took any part of the first two pieces' content.
            for taken in 0..=18 {
                let mut output = Output::new(&all[..]);
                let mut b = vec![0; taken];
                output.read_exact(&mut b).await.unwrap();
                assert_eq!(b, b"old replyold reply"[..taken]);
                settle(&mut Input::new(io::sink()), &mut output).await.unwrap();
                let mut next = vec![];
                output.read_to_end(&mut next).await.unwrap();
                assert_eq!(next, b"new");
            }
            // Without the engine's answer there is no next link.
            for cut in 0..26 {
                let mut output = Output::new(&all[..cut]);
                assert!(settle(&mut Input::new(io::sink()), &mut output).await.is_err(), "{cut}");
            }
            // The engine can't end a link by itself.
            assert!(Output::new(&[0; 4][..]).read(&mut [0; 9]).await.is_err());
            let long = (MAX as u32 + 1).to_le_bytes();
            assert!(settle(&mut Input::new(io::sink()), &mut Output::new(&long[..])).await.is_err());
        });
    }
}
