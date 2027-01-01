//! Command buffers that were sent to an Apple GPU and not checked yet. The
//! order and the limits are kept apart from Objective-C, so that their tests
//! run on every system.
use super::Result;
use std::collections::VecDeque;

/// Buffers that may be unfinished at once. A queue from `newCommandQueue`
/// allows 64, and its `commandBuffer` blocks when none is free. Waiting here
/// first, at fewer, keeps that wait visible and its errors checked.
pub(super) const IN_FLIGHT: usize = 32;

pub(super) trait Command {
    /// None while it is queued or running.
    fn outcome(&self) -> Option<Result<()>>;
    /// Return once the GPU has completed or failed it.
    fn wait(&self);
}

/// One queue completes its buffers in the order in which they were sent.
pub(super) struct Line<C> {
    sent: VecDeque<C>,
    failed: Option<String>,
}

impl<C: Command> Line<C> {
    pub(super) fn new() -> Self {
        Self {
            sent: VecDeque::with_capacity(IN_FLIGHT),
            failed: None,
        }
    }
    fn ready(&self) -> Result<()> {
        self.failed.clone().map_or(Ok(()), Err)
    }
    /// Wait until one more buffer may be sent.
    pub(super) fn room(&mut self) -> Result<()> {
        self.ready()?;
        while self.sent.len() >= IN_FLIGHT {
            self.retire()?;
        }
        Ok(())
    }
    /// Take over a buffer that was sent after all others here.
    pub(super) fn push(&mut self, command: C) {
        self.sent.push_back(command);
    }
    /// Wait for the oldest buffer and check it.
    fn retire(&mut self) -> Result<()> {
        let Some(first) = self.sent.front() else {
            return Ok(());
        };
        first.wait();
        let outcome = first
            .outcome()
            .unwrap_or_else(|| Err("Metal returned from a wait too early".into()));
        self.settle(outcome)
    }
    /// The oldest buffer has ended. After a failure the later ones computed
    /// with wrong data: wait for them too, so that nothing stays running.
    fn settle(&mut self, outcome: Result<()>) -> Result<()> {
        self.sent.pop_front();
        if let Err(reason) = &outcome {
            self.failed = Some(reason.clone());
            self.drain();
        }
        outcome
    }
    /// Wait for everything without looking at the results.
    pub(super) fn drain(&mut self) {
        for command in self.sent.drain(..) {
            command.wait();
        }
    }
    pub(super) fn finish(&mut self) -> Result<()> {
        self.ready()?;
        while !self.sent.is_empty() {
            self.retire()?;
        }
        Ok(())
    }
    /// Whether everything sent is complete. Never waits for a good buffer.
    pub(super) fn idle(&mut self) -> Result<bool> {
        self.ready()?;
        while let Some(first) = self.sent.front() {
            let Some(outcome) = first.outcome() else {
                return Ok(false);
            };
            self.settle(outcome)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    /// A GPU that completes a buffer only when somebody waits for it or the
    /// test lets it run on.
    #[derive(Default)]
    struct Gpu {
        done: Cell<u64>,
        sent: Cell<u64>,
        waits: Cell<u64>,
        broken: Cell<Option<u64>>,
    }
    struct Fake(Rc<Gpu>, u64);
    impl Command for Fake {
        fn outcome(&self) -> Option<Result<()>> {
            (self.0.done.get() >= self.1).then(|| {
                if self.0.broken.get() == Some(self.1) {
                    Err(format!("buffer {} failed", self.1))
                } else {
                    Ok(())
                }
            })
        }
        fn wait(&self) {
            self.0.waits.set(self.0.waits.get() + 1);
            self.0.done.set(self.0.done.get().max(self.1));
        }
    }
    fn send(line: &mut Line<Fake>, gpu: &Rc<Gpu>, count: u64) -> Result<()> {
        for _ in 0..count {
            line.room()?;
            gpu.sent.set(gpu.sent.get() + 1);
            line.push(Fake(Rc::clone(gpu), gpu.sent.get()));
        }
        Ok(())
    }
    fn start() -> (Line<Fake>, Rc<Gpu>) {
        (Line::new(), Rc::default())
    }

    #[test]
    fn a_full_line_waits_for_the_oldest_buffer_only() {
        let (mut line, gpu) = start();
        send(&mut line, &gpu, IN_FLIGHT as u64).unwrap();
        assert_eq!(gpu.waits.get(), 0);
        send(&mut line, &gpu, 1).unwrap();
        assert_eq!((gpu.waits.get(), gpu.done.get()), (1, 1));
        assert_eq!(line.sent.len(), IN_FLIGHT);
        line.finish().unwrap();
        assert_eq!(gpu.done.get(), IN_FLIGHT as u64 + 1);
        line.finish().unwrap();
    }

    #[test]
    fn idle_sees_progress_without_waiting() {
        let (mut line, gpu) = start();
        assert!(line.idle().unwrap());
        send(&mut line, &gpu, 3).unwrap();
        assert!(!line.idle().unwrap());
        gpu.done.set(2);
        assert!(!line.idle().unwrap());
        assert_eq!(line.sent.len(), 1);
        gpu.done.set(3);
        assert!(line.idle().unwrap());
        assert_eq!(gpu.waits.get(), 0);
    }

    #[test]
    fn a_failed_buffer_ends_the_line_and_leaves_nothing_running() {
        for polled in [false, true] {
            let (mut line, gpu) = start();
            send(&mut line, &gpu, 5).unwrap();
            gpu.broken.set(Some(2));
            let seen = if polled {
                gpu.done.set(2);
                line.idle().map(drop)
            } else {
                line.finish()
            };
            assert_eq!(seen.unwrap_err(), "buffer 2 failed");
            assert_eq!(gpu.done.get(), 5);
            assert!(line.sent.is_empty());
            // Later calls repeat the reason instead of sending more.
            assert!(send(&mut line, &gpu, 1).is_err());
            assert_eq!(line.finish().unwrap_err(), "buffer 2 failed");
            assert!(line.idle().is_err());
        }
    }
}
