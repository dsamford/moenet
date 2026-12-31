//! Wall-clock breakdown for a serial streamed trace. Matrix workers may
//! split output rows. Their join is included in the enclosing measurement.
//! No expert IDs, activations or input tokens are collected.
use std::cell::Cell;
use std::time::{Duration, Instant};

#[derive(Default, Clone, Copy, Debug)]
pub struct DecodeProfile {
    pub total: Duration,
    pub expert_reads: Duration,
    pub expert_products: Duration,
    pub head: Duration,
    pub bytes_read: u64,
    pub matrices: usize,
    /// Views created on misses. Page faults in products are not file.read calls.
    pub mapped_matrices: usize,
    pub mapped_bytes: u64,
    /// Advisory ranges submitted to the OS. Counts include failed calls.
    pub page_ranges: usize,
    pub page_charged: u64,
    pub page_failures: usize,
    /// Hits and misses count distinct up/down pairs per tile, before reuse
    /// across rows. All cache counters are zero in ordinary streaming modes.
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub cache_evictions: usize,
    /// Retained encoded bytes after the last pair request of this call.
    pub cache_bytes: u64,
    /// Logical matrix payload bytes served by the expert cache.
    pub cache_saved_bytes: u64,
}

thread_local! {
    static COUNTERS: Cell<Option<DecodeProfile>> = const { Cell::new(None) };
}

pub(crate) fn measure<T>(run: impl FnOnce() -> T) -> (T, DecodeProfile) {
    struct Restore(Option<DecodeProfile>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COUNTERS.set(self.0);
        }
    }
    let _restore = Restore(COUNTERS.replace(Some(DecodeProfile::default())));
    let start = Instant::now();
    let result = run();
    let mut p = COUNTERS.get().unwrap_or_default();
    p.total = start.elapsed();
    (result, p)
}

#[inline]
pub(crate) fn start() -> Option<Instant> {
    COUNTERS.get().is_some().then(Instant::now)
}

// Carry counters back with a completed pair. The reader may run on a
// separate thread, so its duration can overlap expert products.
pub(crate) fn include_reads(reads: DecodeProfile) {
    if let Some(mut p) = COUNTERS.get() {
        p.expert_reads += reads.expert_reads;
        p.expert_products += reads.expert_products;
        p.bytes_read += reads.bytes_read;
        p.matrices += reads.matrices;
        p.mapped_matrices += reads.mapped_matrices;
        p.mapped_bytes += reads.mapped_bytes;
        p.page_ranges += reads.page_ranges;
        p.page_charged += reads.page_charged;
        p.page_failures += reads.page_failures;
        if reads.cache_hits != 0 || reads.cache_misses != 0 {
            p.cache_bytes = reads.cache_bytes;
            p.cache_hits += reads.cache_hits;
            p.cache_misses += reads.cache_misses;
            p.cache_evictions += reads.cache_evictions;
            p.cache_saved_bytes += reads.cache_saved_bytes;
        }
        COUNTERS.set(Some(p));
    }
}

#[cfg(feature = "mapped")]
pub(crate) fn paging(ranges: usize, charged: u64, failed: bool) {
    if let Some(mut p) = COUNTERS.get() {
        p.page_ranges += ranges;
        p.page_charged += charged;
        p.page_failures += usize::from(failed);
        COUNTERS.set(Some(p));
    }
}

#[cfg(feature = "mapped")]
pub(crate) fn view(bytes: u64) {
    if let Some(mut p) = COUNTERS.get() {
        p.mapped_matrices += 1;
        p.mapped_bytes += bytes;
        COUNTERS.set(Some(p));
    }
}

pub(crate) fn cache_access(hit: bool, retained: u64, saved: u64, evictions: usize) {
    if let Some(mut p) = COUNTERS.get() {
        p.cache_hits += usize::from(hit);
        p.cache_misses += usize::from(!hit);
        p.cache_evictions += evictions;
        p.cache_bytes = retained;
        p.cache_saved_bytes += saved;
        COUNTERS.set(Some(p));
    }
}

#[inline]
pub(crate) fn finish(start: Option<Instant>, record: impl FnOnce(&mut DecodeProfile, Duration)) {
    if let Some(timer) = start {
        if let Some(mut p) = COUNTERS.get() {
            record(&mut p, timer.elapsed());
            COUNTERS.set(Some(p));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_measurements_restore_state_on_error() {
        assert!(start().is_none());
        let (_, outer) = measure(|| {
            finish(start(), |p, _| p.matrices += 1);
            let (result, inner) = measure(|| {
                finish(start(), |p, _| p.matrices += 2);
                Err::<(), _>("test")
            });
            assert!(result.is_err());
            assert_eq!(inner.matrices, 2);
            assert!(std::thread::spawn(start).join().unwrap().is_none());
        });
        assert_eq!(outer.matrices, 1);
        assert!(start().is_none());
    }
}
