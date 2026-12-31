//! First-use hints for mapped tensors. The normal checked demand path is
//! authoritative. No prediction, pinning, discarded views or copied pages.
use crate::{profile, resident, resident::hint_allowance as allowance, weights::Weight};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug)]
pub(crate) struct Experts {
    pub(crate) budget: u64,
    seen: Vec<AtomicBool>,
}

impl Experts {
    pub(crate) fn new(budget: u64, n: usize) -> Self {
        Self {
            budget,
            seen: (0..n).map(|_| AtomicBool::new(false)).collect(),
        }
    }
    // A cache eviction releases a view, but the OS may still have every
    // page. Avoid repeatedly submitting large ranges on a thrashing trace.
    pub(crate) fn first(&self, id: usize) -> bool {
        self.seen
            .get(id)
            .is_some_and(|s| !s.swap(true, Ordering::Relaxed))
    }
}

fn plan<'a>(
    input: impl IntoIterator<Item = &'a [u8]>,
    page: u64,
    mut remaining: u64,
) -> (Vec<&'a [u8]>, u64) {
    let initial = remaining;
    let mut out = Vec::new();
    for data in input {
        if page == 0 || remaining < page {
            break;
        }
        // Charge the leading partial page even when the slice begins in
        // the middle of a tensor or the mapping is not page aligned.
        let offset = data.as_ptr() as u64 % page;
        let len = data.len() as u64;
        let Some(total) = offset.checked_add(len) else {
            continue;
        };
        if let Some((lo, hi, charge)) = resident::page_window(offset, len, total, remaining, page) {
            out.push(&data[..hi - lo]);
            remaining -= charge;
        }
    }
    out.sort_unstable_by_key(|data| data.as_ptr());
    (out, initial - remaining)
}

pub(crate) fn hint<'a>(budget: u64, input: impl IntoIterator<Item = &'a [u8]>) {
    let mut input = input.into_iter().peekable();
    if budget == 0 || input.peek().is_none() {
        return;
    }
    let Some((page, physical, available)) = moenet_checkpoint_map::memory() else {
        return;
    };
    let (spans, charge) = plan(input, page, allowance(budget, physical, available));
    if !spans.is_empty() {
        let ok = moenet_checkpoint_map::prefetch(&spans);
        profile::paging(spans.len(), charge, !ok);
    }
}

pub(crate) fn dense<'a>(budget: u64, weights: impl IntoIterator<Item = &'a Weight>) {
    hint(
        budget,
        weights
            .into_iter()
            .filter_map(Weight::mapped_data)
            .filter(|b| b.len() >= 64 * 1024),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unaligned_slices_charge_all_pages_and_stop_at_limit() {
        let data = vec![0; 4096 * 10];
        let aligned = (4096 - data.as_ptr() as usize % 4096) % 4096;
        let data = &data[aligned..];
        let spans = [&data[12000..14000], &data[1..11000], &data[14800..]];
        let (out, charged) = plan(spans, 4096, 4 * 4096 + 16);
        assert_eq!(charged, 4 * 4096);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ptr(), spans[1].as_ptr());
        assert_eq!(out[0].len(), 8191);
        assert_eq!(out[1].len(), 2000);
        assert_eq!(plan(spans, 4096, 4095).1, 0);
    }

    #[test]
    fn low_memory_and_first_use() {
        let gib = 1 << 30;
        assert_eq!(allowance(gib, 128 * gib, 7 * gib), 0);
        assert_eq!(allowance(gib, 128 * gib, 9 * gib), gib / 8);
        assert_eq!(allowance(gib, 128 * gib, 24 * gib), gib);
        assert_eq!(allowance(gib, 4 * gib, 5 * gib), 0);
        assert_eq!(resident::hint_split(512 << 20), (128 << 20, 384 << 20));
        assert_eq!(resident::hint_split(31), (15, 16));
        let e = Experts::new(1, 3);
        assert!(e.first(2));
        assert!(!e.first(2));
        assert!(!e.first(3));
        assert!(e.first(1));
    }
}
