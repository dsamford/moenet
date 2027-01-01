//! CUDA single-pass convolution with ordered state update. Launch checks are
//! shared by the worker and executable verifier. Widths are in FP32 words.
use vstd::prelude::*;

verus! {

#[inline]
pub fn prepare_grid(rows: u32, heads: u32) -> (out: Option<u32>)
    ensures
        out.is_some() == (1 <= rows <= 4096 && (heads == 24 || heads == 40)),
        out.is_some() ==> ({
            &&& out.unwrap() * 512 == rows * heads * 704
            &&& 1 <= out.unwrap() <= 225280
            &&& 0 < rows * heads * 772 <= u32::MAX
        }),
{
    if rows == 0 || rows > 4096 { return None; }
    match heads {
        24 => Some(rows * 33),
        40 => Some(rows * 55),
        _ => None,
    }
}

#[inline]
pub fn recurrence_grid(rows: u32, heads: u32) -> (out: Option<u32>)
    ensures
        out.is_some() == (1 <= rows <= 4096 && (heads == 24 || heads == 40)),
        out.is_some() ==> 1 <= out.unwrap() <= 1280 && out.unwrap() * 2 == heads * 64,
{
    if rows == 0 || rows > 4096 || (heads != 24 && heads != 40) { return None; }
    Some(heads * 32)
}

proof fn flatten(row:int, rows:int, col:int, stride:int)
    requires 0 <= row < rows, 0 <= col < stride,
    ensures 0 <= row * stride + col < rows * stride,
        (row * stride + col) / stride == row,
        (row * stride + col) % stride == col,
{
    assert(0 <= row * stride + col < rows * stride) by (nonlinear_arith)
        requires 0 <= row < rows, 0 <= col < stride;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        row * stride + col, stride, row, col);
}

/// Each original convolution channel has exactly one (group, lane, register)
/// writer. Adjacent registers are the same 32-word stripes read by the
/// independent normalization kernel. No warp straddles a bank or gate cut.
pub proof fn fused_conv_owner(rows:int, heads:int, row:int, ch:int)
    requires 0 <= row < rows <= 4096, heads == 24 || heads == 40,
        0 <= ch < heads * 704,
    ensures ({
        let tiles = heads * 704 / 512;
        let group = row * tiles + ch / 512;
        let tid = ch % 512 / 128 * 32 + ch % 32;
        let reg = ch % 128 / 32;
        let first = (group - row * tiles) * 512 + tid / 32 * 128;
        &&& 0 <= group < rows * tiles
        &&& group / tiles == row
        &&& 0 <= tid < 128 && 0 <= reg < 4
        &&& first + tid % 32 + 32 * reg == ch
        &&& first == ch / 128 * 128 && tid % 32 == ch % 32
        &&& (first < heads * 512) == (ch < heads * 512)
        &&& (first >= heads * 640) == (ch >= heads * 640)
        &&& row * (heads * 704) + ch < rows * (heads * 704) <= 115343360
    }),
{
    let tiles = heads * 704 / 512;
    assert(0 <= ch / 512 < tiles);
    flatten(row, rows, ch / 512, tiles);
    flatten(row, rows, ch, heads * 704);
    assert(rows * (heads * 704) <= 115343360) by (nonlinear_arith)
        requires 1 <= rows <= 4096, 1 <= heads <= 40;
}

/// A fully populated causal window uses three prior projection rows
/// directly. Positions that reach outside this tile take the ring path.
pub proof fn direct_taps(base:int, pos:int, row:int, k:int)
    requires 0 <= base <= pos, 3 <= row < 4096, 0 <= k < 4,
        pos + row < 1048576,
    ensures ({
        let at = pos + row;
        let src = at + k - 3;
        &&& base + 3 <= at + k < u32::MAX
        &&& pos <= src <= at
        &&& src - pos == row - (3 - k)
    }),
{}

/// The final 64*H channels stage the gate in precisely the readout word
/// owned by lane zero of one update warp. Both indices invert uniquely.
pub proof fn gate_owner(rows:int, heads:int, row:int, unit:int)
    requires 0 <= row < rows <= 4096, heads == 24 || heads == 40,
        0 <= unit < heads * 64,
    ensures ({
        let ch = heads * 640 + unit;
        let out = row * (heads * 64) + unit;
        let gate = row * (heads * 772) + heads * 704 + unit;
        let group = unit / 2;
        let tid = unit % 2 * 32;
        &&& heads * 640 <= ch < heads * 704
        &&& 0 <= out < rows * (heads * 64) <= 10485760
        &&& out / (heads * 64) == row && out % (heads * 64) == unit
        &&& 0 <= gate < (row + 1) * (heads * 772) <= u32::MAX
        &&& 0 <= group < heads * 32 && 0 <= tid < 64 && tid % 32 == 0
        &&& group * 2 + tid / 32 == ch - heads * 640
    }),
{
    flatten(row, rows, unit, heads * 64);
    flatten(row, row + 1, heads * 704 + unit, heads * 772);
    assert(rows * (heads * 64) <= 10485760) by (nonlinear_arith)
        requires 1 <= rows <= 4096, 1 <= heads <= 40;
    assert((row + 1) * (heads * 772) <= u32::MAX) by (nonlinear_arith)
        requires 0 <= row < 4096, 1 <= heads <= 40;
}

/// Recover the unique update warp, lane and register responsible for
/// each retained state word. The same mapping loads the initial snapshot.
pub proof fn state_owner(heads:int, slot:int, unit:int, col:int)
    requires heads == 24 || heads == 40, 0 <= slot < 64,
        0 <= unit < heads * 64, 0 <= col < 128,
    ensures ({
        let group = unit / 2;
        let tid = unit % 2 * 32 + col % 32;
        let reg = col / 32;
        let snapshot = heads * 64 * 128;
        let word = slot * snapshot + unit * 128 + col;
        &&& 0 <= group < heads * 32 && 0 <= tid < 64 && 0 <= reg < 4
        &&& group * 2 + tid / 32 == unit && tid % 32 + 32 * reg == col
        &&& 0 <= word < 64 * snapshot <= 20971520
        &&& word / snapshot == slot && (word % snapshot) / 128 == unit
        &&& word % 128 == col
    }),
{
    let snapshot = heads * 64 * 128;
    flatten(slot, 64, unit * 128 + col, snapshot);
    assert(slot * snapshot + unit * 128 == (slot * (heads * 64) + unit) * 128)
        by (nonlinear_arith) requires snapshot == heads * 64 * 128;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        slot * snapshot + unit * 128 + col, 128, slot * (heads * 64) + unit, col);
}

/// Advancing the rolling state cursor even across unsaved positions gives
/// exactly the boundary slot computed by the reference modulo operation.
pub proof fn next_slot(pos:int, row:int, slots:int)
    requires 0 <= pos, 0 <= row < 4096, pos + row < 1048576, 1 <= slots <= 64,
    ensures ({
        let s = (pos + row) % slots;
        let next = if s + 1 == slots { 0int } else { s + 1 };
        &&& 0 <= next < slots
        &&& next == (pos + row + 1) % slots
    }),
{
    let s = (pos + row) % slots;
    vstd::arithmetic::div_mod::lemma_add_mod_noop(pos + row, 1, slots);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(slots, slots, 1, 0);
    if slots > 1 {
        vstd::arithmetic::div_mod::lemma_small_mod(1, slots as nat);
        if s + 1 < slots {
            vstd::arithmetic::div_mod::lemma_small_mod((s + 1) as nat, slots as nat);
        }
    }
}
}
