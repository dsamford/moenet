//! Ordered reader with one active item and at most one item of lookahead.
use crate::Result;
use std::sync::mpsc::sync_channel;

pub(crate) fn pipeline<B: Default + Send, T: Send>(
    count: usize,
    prefetch: bool,
    read: impl Fn(usize, B) -> Result<T> + Send,
    mut consume: impl FnMut(usize, T) -> Result<B>,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    if !prefetch || count == 1 {
        let mut buffer = B::default();
        for i in 0..count {
            buffer = consume(i, read(i, buffer)?)?;
        }
        return Ok(());
    }

    std::thread::scope(|scope| {
        // Keep both channels inside this closure. On error or unwind their
        // consumer ends drop before scope joins the reader, unblocking either
        // a pending handoff or a wait for a recycled buffer.
        let (recycle, free) = sync_channel(2);
        let (publish, ready) = sync_channel(0);
        for _ in 0..2 {
            recycle.send(B::default()).expect("reader has not started");
        }
        std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                for i in 0..count {
                    let Ok(buffer) = free.recv() else { break };
                    let item = read(i, buffer);
                    let failed = item.is_err();
                    if publish.send(item).is_err() || failed {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        for i in 0..count {
            let item = ready.recv().map_err(|_| "prefetch reader stopped")??;
            let buffer = consume(i, item)?;
            if i < count - 2 {
                // A reader can stop early on an error. Receive that error
                // through the ordered handoff instead of masking it here.
                let _ = recycle.send(buffer);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[test]
    fn ordered_reuse_and_buffer_limits() {
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        static MADE: AtomicUsize = AtomicUsize::new(0);
        struct Buffer(usize);
        impl Default for Buffer {
            fn default() -> Self {
                assert!(LIVE.fetch_add(1, SeqCst) < 2);
                Self(MADE.fetch_add(1, SeqCst))
            }
        }
        impl Drop for Buffer {
            fn drop(&mut self) {
                LIVE.fetch_sub(1, SeqCst);
            }
        }

        for prefetch in [false, true] {
            for count in [0, 1, 2, 17] {
                let parallel = prefetch && count > 1;
                let buffers = if parallel { 2 } else { count.min(1) };
                let caller = std::thread::current().id();
                let mut seen = Vec::new();
                pipeline(
                    count,
                    prefetch,
                    |i, b: Buffer| {
                        assert_eq!(std::thread::current().id() != caller, parallel);
                        Ok((i, b))
                    },
                    |i, (index, b)| {
                        assert_eq!(i, index);
                        assert_eq!(b.0, i % buffers);
                        seen.push(index);
                        Ok(b)
                    },
                )
                .unwrap();
                assert_eq!(seen, (0..count).collect::<Vec<_>>());
                assert_eq!(MADE.swap(0, SeqCst), buffers);
                assert_eq!(LIVE.load(SeqCst), 0);
            }
        }
    }

    #[test]
    fn failures_preserve_order_and_cancel_the_reader() {
        for prefetch in [false, true] {
            for fail_read in [false, true] {
                let reads = AtomicUsize::new(0);
                let mut consumed = Vec::new();
                let error = pipeline(
                    12,
                    prefetch,
                    |i, ()| {
                        reads.fetch_add(1, SeqCst);
                        if fail_read && i == 3 {
                            return Err("read".into());
                        }
                        Ok(i)
                    },
                    |i, item| {
                        assert_eq!(i, item);
                        if !fail_read && i == 3 {
                            return Err("consume".into());
                        }
                        consumed.push(i);
                        Ok(())
                    },
                )
                .unwrap_err();
                assert_eq!(error, if fail_read { "read" } else { "consume" });
                assert_eq!(consumed, [0, 1, 2]);
                let extra = usize::from(prefetch && !fail_read);
                assert!((4..=4 + extra).contains(&reads.load(SeqCst)));
            }
        }
    }

    #[test]
    fn either_side_can_unwind_without_stranding_the_other() {
        for reader in [false, true] {
            let result = std::panic::catch_unwind(|| {
                pipeline(
                    8,
                    true,
                    |i, ()| {
                        assert!(!reader || i != 1);
                        Ok(())
                    },
                    |i, ()| {
                        assert!(reader || i != 1);
                        Ok(())
                    },
                )
            });
            assert!(result.is_err());
        }
    }
}
