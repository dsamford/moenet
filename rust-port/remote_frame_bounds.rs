//! DFlash2 response arithmetic and verification policy. Mask, size and
//! pipeline primitives are shared with production Rust. The wire model
//! assumes authenticated, correctly decoded little-endian header fields.
//! FP32 contents, kernel computations and network delivery are separate.
use crate::pipeline::{verified_rows, Window};
use crate::remote_bounds::*;
use vstd::prelude::*;

verus! {

/// Each wire tap has exactly one destination. Skipped slots do not consume
/// remote space. This proof also covers all sparse four-bit masks.
proof fn one_destination(bits: u32, ordinal: int)
    requires bits < 16, 0 <= ordinal < rank(bits, 4),
    ensures exists|i:int| remote(bits, i) && rank(bits, i) == ordinal
        && forall|j:int| remote(bits, j) && rank(bits, j) == ordinal ==> i == j,
{
    let i = if ordinal < rank(bits, 1) { 0int }
        else if ordinal < rank(bits, 2) { 1int }
        else if ordinal < rank(bits, 3) { 2int } else { 3int };
    assert(remote(bits, i) && rank(bits, i) == ordinal);
    assert forall|j:int| remote(bits, j) && rank(bits, j) == ordinal implies i == j by {
        assert(0 <= j < 4);
    }
}

/// For an arbitrary normalized tap cell, the source lies strictly after
/// the two headers and residuals. Trimming the target's rejected suffix
/// changes the destination length only. Source strides use the full rows.
proof fn offsets(bits: u32, rows: int, kept: int, row: int, slot: int, channel: int)
    requires bits < 16, 0 <= slot <= 4, 0 <= channel < 3072, 0 <= row < kept <= rows <= 16,
    ensures ({
        let tap_base = 16 + 3 * rows * 12288 + 32;
        let source = tap_base + (rank(bits, slot) * rows + row) * 12288 + 4 * channel;
        let destination = row * 15360 + slot * 3072 + channel;
        &&& remote(bits, slot) ==> tap_base <= source
            && source + 4 <= tap_base + rank(bits, 4) * rows * 12288
        &&& 0 <= destination < kept * 15360
        &&& destination / 15360 == row
        &&& (destination % 15360) / 3072 == slot
        &&& destination % 3072 == channel
        &&& slot == 4 ==> !remote(bits, slot)
    }),
{
    if remote(bits, slot) {
        assert(0 <= rank(bits, slot) < rank(bits, 4));
        vstd::arithmetic::mul::lemma_mul_inequality(0, rank(bits, slot), rows);
        vstd::arithmetic::mul::lemma_mul_inequality(rank(bits, slot) + 1, rank(bits, 4), rows);
        assert((rank(bits, slot) + 1) * rows == rank(bits, slot) * rows + rows)
            by(nonlinear_arith);
    }
}

/// A reply must match the submitted position and size, fit the context
/// and advance the physical sequence exactly once, including after rewind.
fn accept_frame(previous: &mut u32, seq: u32, pos: u32, rows: u32,
                start: u32, sent: u32, capacity: u32) -> (ok: bool)
    ensures
        ok == (seq == *old(previous) + 1 && pos == start && rows == sent
            && 1 <= rows <= 16 && pos + rows <= capacity <= 1048576),
        ok ==> *final(previous) == seq && seq > 0,
        !ok ==> *final(previous) == *old(previous),
{
    if *previous == u32::MAX || seq != *previous + 1 || pos != start || rows != sent
        || rows == 0 || rows > 16 || capacity > 1048576 || pos > capacity
        || rows > capacity - pos { return false; }
    *previous = seq;
    true
}

/// In a target verification round the anchor is retained even on a first
/// mismatch. A shortened target vector can stop at EOG before a bonus.
fn retained(w: &mut Window, start: u32, draft: &[u32], target: &[u32]) -> (keep: Option<u32>)
    requires old(w).valid(), old(w).capacity <= 1048576,
    ensures
        final(w).valid(),
        keep.is_none() ==> *final(w) == *old(w),
        keep.is_some() ==> ({
            let k = keep.unwrap() as int;
            &&& 1 <= k <= target.len() <= draft.len() + 1 <= 8
            &&& final(w).end == start + k
            &&& old(w).end - final(w).end == draft.len() + 1 - k
            &&& 0 <= old(w).end - final(w).end <= 7
            &&& final(w).top == old(w).top
            &&& forall|i:int| 0 <= i < k - 1 ==> draft@[i] == target@[i]
            &&& k < target.len() ==> draft@[k - 1] != target@[k - 1]
        }),
{
    let k = match verified_rows(draft, target) {
        Some(n) => n,
        None => return None,
    };
    if start < w.base || start > w.end || w.end - start != draft.len() as u32 + 1 {
        return None;
    }
    if w.rewind(start + k as u32) { Some(k as u32) } else { None }
}

}

pub fn check() {
    for seq in [0, 1, u32::MAX] {
        for pos in [0, 1, 65534, 65535, 65536, 65537, 1048560, 1048575, 1048576, u32::MAX] {
            for rows in (0..=17).chain([u32::MAX]) {
                let valid = seq != 0 && (1..=16).contains(&rows)
                    && u64::from(pos) + u64::from(rows) <= 1048576;
                let expected = valid.then(|| if pos < 65536 {
                    (u32::from_le_bytes(*b"MSG1"), (pos << 16) | rows)
                } else {
                    (u32::from_le_bytes(*b"MSG2"), (pos << 6) | (rows - 1))
                });
                assert_eq!(packed_header(seq, pos, rows), expected);
            }
        }
    }
    let taps = [3, 12, 22, 32];
    for first in 0..=40 {
        for end in 0..=40 {
            let expected = taps.iter().enumerate().fold(0, |n, (i, &block)| {
                if 3 <= first && first <= block && block < end && end <= 38 {
                    n | (1u32 << i)
                } else { n }
            });
            assert_eq!(mask(first, end), expected);
            for bits in 0u32..=16 {
                for rows in [0, 1, 8, 15, 16, 17, u32::MAX] {
                    let ok = first >= 3 && first < end && end <= 38 && bits == expected
                        && (1..=16).contains(&rows);
                    assert_eq!(frame_bytes(first,end,bits,rows),
                        ok.then(|| 48 + 4 * 3072 * rows * (3 + bits.count_ones())));
                }
            }
        }
    }
    let mut seq = 0;
    assert!(accept_frame(&mut seq, 1, 0, 16, 0, 16, 1048576));
    for (n, pos, rows) in [(1,16,4), (2,17,4), (2,16,3), (3,16,4), (2,u32::MAX,4)] {
        assert!(!accept_frame(&mut seq,n,pos,rows,16,4,1048576));
        assert_eq!(seq,1);
    }
    assert!(accept_frame(&mut seq, 2, 16, 4, 16, 4, 1048576));
    seq = u32::MAX;
    assert!(!accept_frame(&mut seq, 0, 0, 1, 0, 1, 1));
    for guesses in 0..=7 {
        for outputs in 1..=guesses+1 {
            for mismatch in 0..outputs {
                let mut w = Window::seek(65535, 1048576, 7);
                assert!(w.append(65535, guesses + 1));
                let mut target = vec![42; outputs as usize];
                target[mismatch as usize] = 99;
                let draft = vec![42; guesses as usize];
                assert_eq!(retained(&mut w,65535,&draft,&target), Some(mismatch + 1));
                assert_eq!(w.end,65535 + mismatch + 1);
                assert!(w.append(w.end, 1));
            }
        }
    }
    println!("Passed Nano remote tap masks, response sizes, ordered frames and prefix rollback.");
}
