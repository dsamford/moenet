//! The sidecar owns both pipes exclusively. SA_RESTART would otherwise leave
//! a worker holding its cards forever if a controller stalled mid-request.
use crate::lifetime;
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    os::fd::{AsFd, AsRawFd},
};

pub(super) struct Pipe(File);

pub(super) fn open() -> io::Result<(BufReader<Pipe>, BufWriter<Pipe>)> {
    // Buffer above poll so bytes read ahead from the next round remain
    // visible without waiting for another write. Leave the FD flags alone.
    let input = io::stdin().as_fd().try_clone_to_owned()?;
    let output = io::stdout().as_fd().try_clone_to_owned()?;
    Ok((
        BufReader::new(Pipe(input.into())),
        BufWriter::new(Pipe(output.into())),
    ))
}

impl Pipe {
    fn wait(&self, events: libc::c_short, mut stopped: impl FnMut() -> bool) -> io::Result<()> {
        let mut fd = libc::pollfd {
            fd: self.0.as_raw_fd(),
            events,
            revents: 0,
        };
        while !stopped() {
            // SAFETY: the file remains open and poll borrows one writable
            // descriptor for this call. A signal may run on another thread.
            let n = unsafe { libc::poll(&mut fd, 1, 100) };
            if n > 0 {
                // Forward EOF, HUP and pipe errors to the actual read/write.
                return Ok(());
            }
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
        // Interrupted is automatically retried by read_until and write_all.
        Err(io::Error::other("draft session stopped"))
    }
}

impl Read for Pipe {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if !bytes.is_empty() {
            self.wait(libc::POLLIN, lifetime::cancelled)?;
        }
        self.0.read(bytes)
    }
}

impl Write for Pipe {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if !bytes.is_empty() {
            self.wait(libc::POLLOUT, lifetime::cancelled)?;
        }
        // POLLOUT only promises room for a small write. Bound each chunk
        // to the POSIX minimum PIPE_BUF even for a long verification reply.
        self.0.write(&bytes[..bytes.len().min(512)])
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::os::fd::OwnedFd;

    #[test]
    fn idle_draft_wait_polls_stop_and_preserves_buffered_rounds() -> io::Result<()> {
        let (rx, tx) = io::pipe()?;
        let mut input = BufReader::new(Pipe(OwnedFd::from(rx).into()));
        let mut output = Pipe(OwnedFd::from(tx).into());
        let mut polls = 0;
        let stop = input.get_ref().wait(libc::POLLIN, || {
            polls += 1;
            polls > 1
        });
        assert_eq!(stop.unwrap_err().kind(), io::ErrorKind::Other);
        output.write_all(b"first\nsecond\n")?;
        let mut line = String::new();
        assert_eq!(input.read_line(&mut line)?, 6);
        assert_eq!(input.read_line(&mut line)?, 7);
        assert_eq!(line, "first\nsecond\n");
        drop(output);
        assert_eq!(input.read_line(&mut line)?, 0);
        Ok(())
    }
}
