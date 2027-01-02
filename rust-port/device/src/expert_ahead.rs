//! Advisory paging for one CUDA expert matrix bank. The owner keeps every
//! CUDA call and the borrowed mapping cannot escape the current fill wave.
use moenet_reference::{gguf::DeviceBank, Result};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;

type Job = (usize, u32);
const GROUP: usize = 8;
// Eight Flash matrices occupy 44.625 MiB before page rounding. The mapped
// reader clips this ceiling again according to current physical headroom.
const BYTES: u64 = 48 << 20;

fn reader() -> Option<&'static ThreadPool> {
    static READER: OnceLock<Option<ThreadPool>> = OnceLock::new();
    READER
        .get_or_init(|| ThreadPoolBuilder::new().num_threads(1).build().ok())
        .as_ref()
}

// The retained copies stay on the CUDA owner. Only the bounded file hint
// runs on the helper. Both mappings remain live until the scope has joined,
// including when demand fails before the streamed copies can start.
#[cfg(all(windows, target_pointer_width = "64"))]
pub(super) fn during_retained(
    file: &DeviceBank,
    streamed: &[Job],
    retained: usize,
    demand: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let n = super::upload_bounds::first_stream_group(retained, streamed.len(), GROUP);
    if n != 0 {
        if let Some(pool) = reader() {
            return concurrent(pool, demand, || {
                file.hint_encoded(BYTES, streamed[..n].iter().map(|&(id, _)| id));
            });
        }
    }
    demand()
}

fn concurrent(
    pool: &ThreadPool,
    demand: impl FnOnce() -> Result<()>,
    hint: impl FnOnce() + Send,
) -> Result<()> {
    pool.in_place_scope(|scope| {
        scope.spawn(move |_| hint());
        demand()
    })
}

pub(super) fn run(
    file: &DeviceBank,
    kept: usize,
    schedule: &[Job],
    mut fill: impl FnMut(usize, u32) -> Result<()>,
) -> Result<()> {
    // Share one reader across cards. If unavailable, preserve ordinary
    // demand paging without creating threads or changing upload order.
    if cfg!(all(windows, target_pointer_width = "64"))
        && schedule.len() > GROUP
        && schedule.last().is_some_and(|&(id, _)| id >= kept)
    {
        if let Some(reader) = reader() {
            return grouped(reader, kept, schedule, fill, |next| {
                file.hint_encoded(BYTES, next.iter().map(|&(id, _)| id));
            });
        }
    }
    schedule.iter().try_for_each(|&(id, slot)| fill(id, slot))
}

fn grouped(
    reader: &ThreadPool,
    kept: usize,
    schedule: &[Job],
    mut fill: impl FnMut(usize, u32) -> Result<()>,
    hint: impl Fn(&[Job]) + Sync,
) -> Result<()> {
    for (index, batch) in schedule.chunks(GROUP).enumerate() {
        // The caller sorted the misses in file order. Skip the pinned
        // prefix only for hints. Every job still needs its physical slot.
        let next = super::upload_bounds::following_group(index * GROUP, schedule.len(), GROUP)
            .map_or(&[][..], |(lo, hi)| &schedule[lo..hi]);
        let next = &next[next.partition_point(|&(id, _)| id < kept)..];
        let mut demand = || batch.iter().try_for_each(|&(id, slot)| fill(id, slot));
        if next.is_empty() {
            demand()?;
        } else {
            // Only the hint runs on the reader. Join before advancing or
            // returning a transfer error, even if the OS ignores the hint.
            concurrent(reader, demand, || hint(next))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Mutex, thread};

    #[test]
    fn first_stream_group_is_bounded_and_failure_joins_the_reader() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };
        for n in 0..=512 {
            assert_eq!(
                super::super::upload_bounds::first_stream_group(0, n, GROUP),
                0
            );
            assert_eq!(
                super::super::upload_bounds::first_stream_group(1, n, GROUP),
                n.min(GROUP)
            );
        }
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let joined = AtomicBool::new(false);
        let barrier = Barrier::new(2);
        let owner = thread::current().id();
        let result = concurrent(
            &pool,
            || {
                assert_eq!(thread::current().id(), owner);
                barrier.wait();
                Err("upload failed".into())
            },
            || {
                barrier.wait();
                assert_ne!(thread::current().id(), owner);
                joined.store(true, Ordering::Release);
            },
        );
        assert_eq!(result.unwrap_err(), "upload failed");
        assert!(joined.load(Ordering::Acquire));
    }

    #[test]
    fn only_one_group_ahead_preserving_owner_order_and_pinned_slots() {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let owner = thread::current().id();
        let jobs: Vec<Job> = (0..512).map(|id| (id, 511 - id as u32)).collect();
        for n in [0, 1, GROUP, GROUP + 1, 2 * GROUP + 3, jobs.len()] {
            for kept in [0, GROUP + 3, 2 * GROUP, jobs.len()] {
                let hinted = Mutex::new(Vec::new());
                let mut filled = Vec::new();
                grouped(
                    &pool,
                    kept,
                    &jobs[..n],
                    |id, slot| {
                        assert_eq!(thread::current().id(), owner);
                        filled.push((id, slot));
                        Ok(())
                    },
                    |next| {
                        assert_ne!(thread::current().id(), owner);
                        assert!((1..=GROUP).contains(&next.len()));
                        hinted.lock().unwrap().extend_from_slice(next);
                    },
                )
                .unwrap();
                assert_eq!(filled, jobs[..n]);
                assert_eq!(
                    hinted.into_inner().unwrap(),
                    jobs[GROUP.max(kept).min(n)..n]
                );
            }
        }
    }

    #[test]
    fn failed_upload_joins_the_hint_and_stops_demand() {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let jobs: Vec<Job> = (0..3 * GROUP).map(|id| (id, id as u32)).collect();
        let hinted = Mutex::new(Vec::new());
        let mut count = 0;
        let err = grouped(
            &pool,
            0,
            &jobs,
            |id, _| {
                count += 1;
                if id == 2 {
                    return Err("copy failed".into());
                }
                Ok(())
            },
            |next| hinted.lock().unwrap().extend_from_slice(next),
        )
        .unwrap_err();
        assert_eq!(err, "copy failed");
        assert_eq!(count, 3);
        assert_eq!(hinted.into_inner().unwrap(), jobs[GROUP..2 * GROUP]);
    }
}
