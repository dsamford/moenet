//! Per-target cache of immutable encoded expert pairs.
//!
//! Each ordered request touches exactly one (block, logical expert) key.
//! Routing and the reduction order are independent of admission and eviction.
//! All layers of one streamed target share this object. The mutex is acquired
//! by its reader, never held across inference or a prefetch handoff.
use crate::{profile, resident, weights::Weight, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub(crate) type Shared = Arc<Mutex<Cache>>;
type Key = (usize, usize);
type Pair = (Weight, Weight);
type Buffers = (Vec<u8>, Vec<u8>);

#[derive(Debug)]
struct Entry {
    pair: Pair,
    bytes: u64,
    age: u64,
}

#[derive(Debug)]
pub(crate) struct Cache {
    limit: u64,
    used: u64,
    clock: u64,
    entries: BTreeMap<Key, Entry>,
    oldest: BTreeMap<u64, Key>,
}

impl Cache {
    #[cfg(feature = "parallel")]
    pub(crate) fn wave(&self, bytes: u64, count: usize) -> usize {
        resident::wave_pairs(bytes, self.limit, count)
    }
    // The single-lane decoder has exclusive access to the streamed target.
    // Take immutable handles in dispatch order, never admitting new pairs
    // or mutating recency on a partial hit. Products join before the next
    // cache request, so no evicted pair can be pinned by this batch.
    #[cfg(feature = "parallel")]
    pub(crate) fn batch(&mut self, keys: &[Key], ggml: bool) -> Result<Option<Vec<Pair>>> {
        if !keys.iter().all(|k| self.entries.contains_key(k)) {
            return Ok(None);
        }
        let mut pairs = Vec::with_capacity(keys.len());
        for &key in keys {
            self.clock = self.clock.checked_add(1).ok_or("expert age overflow")?;
            let (mut up, mut down) = self.touch(key).ok_or("missing cached expert")?;
            up.ggml = ggml;
            down.ggml = ggml;
            pairs.push((up, down));
        }
        Ok(Some(pairs))
    }

    fn touch(&mut self, key: Key) -> Option<Pair> {
        let entry = self.entries.get_mut(&key)?;
        self.oldest.remove(&entry.age);
        entry.age = self.clock;
        self.oldest.insert(entry.age, key);
        profile::cache_access(true, self.used, entry.bytes, 0);
        Some(entry.pair.clone())
    }
    pub(crate) fn shared(limit: u64) -> Shared {
        Arc::new(Mutex::new(Self {
            limit,
            used: 0,
            clock: 0,
            entries: BTreeMap::new(),
            oldest: BTreeMap::new(),
        }))
    }

    /// A selected expert always needs both matrices. Never retain half a
    /// pair, or evict useful entries for a pair that can never fit.
    pub(crate) fn fetch(
        &mut self,
        key: Key,
        sizes: (u64, u64),
        mut buffers: Buffers,
        read: impl FnOnce(Buffers) -> Result<Pair>,
    ) -> Result<Pair> {
        let bytes = sizes
            .0
            .checked_add(sizes.1)
            .ok_or("expert pair size overflow")?;
        if bytes > self.limit {
            let pair = read(buffers)?;
            profile::cache_access(false, self.used, 0, 0);
            return Ok(pair);
        }
        self.clock = self.clock.checked_add(1).ok_or("expert age overflow")?;
        if let Some(pair) = self.touch(key) {
            return Ok(pair);
        }

        let mut evicted = 0;
        let next = loop {
            if let Some(next) = resident::replace(self.used, self.limit, 0, bytes) {
                break next;
            }
            let (_, key) = self
                .oldest
                .pop_first()
                .ok_or("empty expert eviction queue")?;
            let entry = self.entries.remove(&key).ok_or("unknown expert victim")?;
            self.used = resident::replace(self.used, self.limit, entry.bytes, 0)
                .ok_or("invalid expert cache usage")?;
            evicted += 1;
            // into_buffer returns empty if an outstanding product or the
            // prefetch pipeline still owns this matrix. Never mutate it.
            // A layer can have different encodings, so reuse only exact
            // lengths. The transient slot is already in the base budget.
            if buffers.0.is_empty() && buffers.1.is_empty() {
                let a = entry.pair.0.into_buffer();
                let b = entry.pair.1.into_buffer();
                if (a.len() as u64, b.len() as u64) == sizes {
                    buffers = (a, b);
                }
            }
        };
        let pair = read(buffers)?;
        self.entries.insert(
            key,
            Entry {
                pair: pair.clone(),
                bytes,
                age: self.clock,
            },
        );
        self.oldest.insert(self.clock, key);
        self.used = next;
        profile::cache_access(false, self.used, 0, evicted);
        Ok(pair)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::DType;

    fn matrix(value: f32, n: usize, mut bytes: Vec<u8>) -> Weight {
        bytes.clear();
        bytes.extend((0..n).flat_map(|_| value.to_le_bytes()));
        Weight::new(DType::F32, n, 1, 1, bytes).unwrap()
    }

    fn request(cache: &mut Cache, key: Key, n: usize) -> Pair {
        let v = (key.0 * 512 + key.1) as f32;
        let pair = cache
            .fetch(key, (4 * n as u64, 4), Buffers::default(), |(a, b)| {
                Ok((matrix(v, n, a), matrix(-v, 1, b)))
            })
            .unwrap();
        assert_eq!(pair.0.row(0, 0).unwrap(), vec![v; n]);
        assert_eq!(pair.1.row(0, 0).unwrap(), vec![-v]);
        assert_eq!(cache.entries.len(), cache.oldest.len());
        assert_eq!(
            cache.entries.values().map(|e| e.bytes).sum::<u64>(),
            cache.used
        );
        assert!(cache.used <= cache.limit);
        pair
    }

    #[test]
    #[cfg(feature = "parallel")]
    fn batch_keeps_lru_order_and_a_miss_changes_nothing() {
        let shared = Cache::shared(16);
        let mut cache = shared.lock().unwrap();
        assert_eq!(cache.wave(8, 7), 2);
        assert_eq!(cache.wave(9, 2), 1);
        assert_eq!(cache.wave(u64::MAX, 2), 1);
        assert_eq!(cache.wave(0, 1), 0);
        request(&mut cache, (0, 0), 1);
        request(&mut cache, (0, 1), 1);
        let age = cache.clock;
        let (batch, stats) = profile::measure(|| cache.batch(&[(0, 0), (1, 0)], true).unwrap());
        assert!(batch.is_none());
        assert_eq!(stats.cache_hits, 0);
        assert_eq!(cache.clock, age);
        let (pairs, stats) =
            profile::measure(|| cache.batch(&[(0, 1), (0, 0)], true).unwrap().unwrap());
        assert_eq!((stats.cache_hits, stats.cache_saved_bytes), (2, 16));
        assert!(pairs.iter().all(|(u, d)| u.ggml && d.ggml));
        drop(pairs);
        request(&mut cache, (1, 0), 1);
        assert!(!cache.entries.contains_key(&(0, 1)));
        assert!(cache.entries.contains_key(&(0, 0)));
    }
    #[test]
    fn pair_lru_and_in_flight_ownership() {
        let shared = Cache::shared(16);
        let mut cache = shared.lock().unwrap();
        let (_, p) = profile::measure(|| {
            request(&mut cache, (3, 11), 1);
            let held = request(&mut cache, (4, 11), 1);
            request(&mut cache, (3, 11), 1);
            request(&mut cache, (5, 11), 1);
            assert!(!cache.entries.contains_key(&(4, 11)));
            // One oversized pair bypasses the cache and leaves its contents intact.
            request(&mut cache, (6, 22), 4);
            request(&mut cache, (3, 11), 1);
            // A larger, admissible pair can require multiple evictions.
            request(&mut cache, (7, 22), 3);
            assert_eq!(held.0.row(0, 0).unwrap(), [2059.]);
            assert_eq!(held.1.row(0, 0).unwrap(), [-2059.]);
            assert_eq!(cache.entries.len(), 1);
        });
        assert_eq!((p.cache_misses, p.cache_hits, p.cache_evictions), (5, 2, 3));
        assert_eq!((p.cache_bytes, p.cache_saved_bytes), (16, 16));
    }

    #[test]
    fn exact_and_short_budgets_and_failed_replacement() {
        for limit in [0, 7, 8] {
            let shared = Cache::shared(limit);
            let mut c = shared.lock().unwrap();
            let (_, p) = profile::measure(|| {
                request(&mut c, (1, 2), 1);
                request(&mut c, (1, 2), 1);
            });
            assert_eq!(p.cache_hits, usize::from(limit == 8));
            assert_eq!(p.cache_misses, 2 - p.cache_hits);
            assert_eq!(p.cache_bytes, if limit == 8 { 8 } else { 0 });
            let failed = c.fetch((1, 3), (4, 4), Buffers::default(), |_| {
                Err("short read".into())
            });
            assert_eq!(failed.unwrap_err(), "short read");
            assert!(!c.entries.contains_key(&(1, 3)));
            request(&mut c, (1, 3), 1);
        }
        assert_eq!(resident::reserved_cost(100, 20, true, 7), Some(147));
        assert_eq!(resident::reserved_cost(u64::MAX - 1, 1, false, 1), None);
        assert_eq!(resident::replace(10, 10, 11, 0), None);
        assert_eq!(resident::replace(10, 10, 7, 8), None);
        assert_eq!(resident::replace(10, 10, 7, 7), Some(10));
    }

    #[test]
    fn identical_telemetry_with_and_without_read_ahead() {
        for buffered in [false, true] {
            let shared = Cache::shared(16);
            let (run, p) = profile::measure(|| {
                crate::prefetch::pipeline(
                    8,
                    buffered,
                    |i, ()| {
                        Ok(profile::measure(|| {
                            request(&mut shared.lock().unwrap(), (3, i % 2), 1)
                        }))
                    },
                    |i, (pair, counters)| {
                        profile::include_reads(counters);
                        assert_eq!(pair.0.row(0, 0)?, [1536. + (i % 2) as f32]);
                        Ok(())
                    },
                )
            });
            run.unwrap();
            assert_eq!((p.cache_hits, p.cache_misses, p.cache_evictions), (6, 2, 0));
            assert_eq!((p.cache_bytes, p.cache_saved_bytes), (16, 48));
        }
    }

    #[test]
    fn all_short_mixed_size_traces_match_reference_queue() {
        // Three distinct charges (8, 12, 16). Exercise every six-request
        // sequence at exact, fractional and undersized budgets.
        for limit in [7, 8, 15, 16, 20, 27, 28, 35, 36] {
            for mut sequence in 0..3usize.pow(6) {
                let shared = Cache::shared(limit);
                let mut c = shared.lock().unwrap();
                let mut queue: Vec<(usize, u64)> = Vec::new();
                for _ in 0..6 {
                    let id = sequence % 3;
                    sequence /= 3;
                    let bytes = 8 + 4 * id as u64;
                    let hit = queue.iter().any(|&(k, _)| k == id);
                    if bytes <= limit {
                        queue.retain(|&(k, _)| k != id);
                        queue.push((id, bytes));
                        while queue.iter().map(|&(_, n)| n).sum::<u64>() > limit {
                            queue.remove(0);
                        }
                    }
                    let (_, p) = profile::measure(|| request(&mut c, (1, id), id + 1));
                    assert_eq!(p.cache_hits, usize::from(hit));
                    assert!(c.oldest.values().map(|k| k.1).eq(queue.iter().map(|k| k.0)));
                }
            }
        }
    }
}
