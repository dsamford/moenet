//! The engine's side of `prefill --keep`. See transport/src/pieces.rs: both
//! pipes carry a length of 4 bytes, little-endian, and that many bytes. Length
//! 0 ends the link, and this engine answers with the same once nothing of it
//! is left. Closed input ends the engine.
use std::{
    io::{self, Read, Write},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

const MAX: u32 = 1 << 20;
const BUFFER: usize = 64 << 10;

/// One link's input. It ends for good at the 0, and `over` says so.
pub(super) struct Input<R> {
    from: R,
    left: u32,
    over: Arc<AtomicBool>,
}

impl<R: Read> Input<R> {
    pub fn new(from: R, over: Arc<AtomicBool>) -> Self {
        Self {
            from,
            left: 0,
            over,
        }
    }
}

impl<R: Read> Read for Input<R> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        if b.is_empty() || self.over.load(Ordering::Acquire) {
            return Ok(0);
        }
        if self.left == 0 {
            let mut head = [0; 4];
            // Closed between two pieces: the ordinary end.
            if self.from.read(&mut head[..1])? == 0 {
                return Ok(0);
            }
            self.from.read_exact(&mut head[1..])?;
            self.left = u32::from_le_bytes(head);
            match self.left {
                0 => {
                    self.over.store(true, Ordering::Release);
                    return Ok(0);
                }
                1..=MAX => (),
                _ => return Err(io::ErrorKind::InvalidData.into()),
            }
        }
        let n = b.len().min(self.left as usize);
        let got = self.from.read(&mut b[..n])?;
        if got == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.left -= got as u32;
        Ok(got)
    }
}

/// Every flush is a piece. Large writes aren't copied.
pub(super) struct Output<W: Write> {
    to: W,
    wait: Vec<u8>,
}

impl<W: Write> Output<W> {
    pub fn new(to: W) -> Self {
        Self { to, wait: vec![] }
    }

    fn piece(&mut self, b: &[u8]) -> io::Result<()> {
        self.to.write_all(&(b.len() as u32).to_le_bytes())?;
        self.to.write_all(b)
    }

    fn send(&mut self) -> io::Result<()> {
        if self.wait.is_empty() {
            return Ok(());
        }
        let wait = std::mem::take(&mut self.wait);
        self.piece(&wait)?;
        self.wait = wait;
        self.wait.clear();
        Ok(())
    }

    /// The answer to the end of a link. The last thing that it gets.
    pub fn end(mut self) -> io::Result<()> {
        self.send()?;
        self.to.write_all(&[0; 4])?;
        self.to.flush()
    }
}

impl<W: Write> Write for Output<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if self.wait.len() + b.len() <= BUFFER {
            self.wait.extend_from_slice(b);
            return Ok(b.len());
        }
        self.send()?;
        let b = &b[..b.len().min(MAX as usize)];
        self.piece(b)?;
        Ok(b.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.send()?;
        self.to.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_come_back_whole_and_a_link_ends_at_its_zero() {
        let mut out = Output::new(vec![]);
        let long: Vec<u8> = (0..3_000_000u32).map(|i| i as u8).collect();
        out.write_all(b"short").unwrap();
        out.write_all(&long).unwrap();
        out.write_all(b"tail").unwrap();
        out.flush().unwrap();
        out.flush().unwrap(); // nothing waits, so no empty piece
        let mut bytes = out.to;
        bytes.extend([0; 4]);
        bytes.extend([1, 0, 0, 0, 77]);
        let mut all = &bytes[..];
        let over = Arc::new(AtomicBool::new(false));
        let mut got = vec![];
        let mut first = Input::new(&mut all, over.clone());
        first.read_to_end(&mut got).unwrap();
        assert!(over.load(Ordering::Acquire));
        assert_eq!(first.read(&mut [0; 4]).unwrap(), 0);
        assert!(got == [b"short", &long[..], b"tail"].concat());
        // The next link begins right behind it, and ends with the pipe.
        let over = Arc::new(AtomicBool::new(false));
        let mut got = vec![];
        Input::new(&mut all, over.clone())
            .read_to_end(&mut got)
            .unwrap();
        assert_eq!((got, over.load(Ordering::Acquire)), (vec![77], false));
        for bad in [&[0, 0, 32, 0][..], &[5, 0], &[5, 0, 0, 0, 1]] {
            assert!(Input::new(bad, over.clone())
                .read_to_end(&mut vec![])
                .is_err());
        }
    }
}
