//! Native segment planner arithmetic. The device kernels and the driver
//! remain outside the Verus trusted model. Offsets are word indices in the
//! writable arena, but bytes in the read-only quantized weight banks.
use vstd::prelude::*;

verus! {

/// A later start omits the dense prefix. It can never justify placing
/// both borders by themselves on a Flash coordinator.
pub fn check_borders(flash:bool, front:bool, first_end:usize, empty:bool) -> (probe:bool)
    ensures
        probe == (empty || (flash && front && first_end == 0)),
        !probe && flash && front ==> first_end > 0,
{
    empty || (flash && front && first_end == 0)
}

/// A stage includes the head on its named owner exactly once. Arithmetic
/// overflow must decline the quote even with a maximal owner budget.
pub fn price_head(stage:u64, head:u64) -> (total:Option<u64>)
    ensures
        total.is_some() == (stage + head <= u64::MAX),
        total.is_some() ==> total.unwrap() == stage + head,
        head == 0 ==> total == Some(stage),
{
    stage.checked_add(head)
}

/// A zero window denotes an all-history drafter (or no draft). A finite
/// window captures complete tiles overlapping the final window. The first
/// such tile can reposition the draft before feeding any new rows.
pub struct DraftTile {
    pub capture: bool,
    pub enter: bool,
    pub feed: bool,
}

pub fn draft_tile(at: usize, rows: usize, total: usize, window: usize) -> (r: Option<DraftTile>)
    ensures
        r.is_some() == (rows > 0 && at + rows <= total),
        r.is_some() ==> ({
            let v = r.unwrap();
            &&& v.capture == (window > 0 && at + rows + window > total)
            &&& v.enter == (v.capture && at + window <= total)
            &&& v.feed == (at + rows < total && (window == 0 || v.capture))
            &&& at + rows == total ==> !v.feed && (window == 0 || v.capture)
            &&& v.enter ==> total - at >= window && total - at < window + rows
            &&& window > 0 && !v.capture ==> total - (at + rows) >= window
        }),
{
    if at >= total || rows == 0 || rows > total - at { return None; }
    let after = total - at - rows;
    let capture = after < window;
    Some(DraftTile {
        capture,
        enter: capture && total - at >= window,
        feed: after > 0 && (window == 0 || capture),
    })
}

/// Once a readout is taken, every later tile is captured and none may
/// reposition the draft again. This also holds across pass boundaries.
pub proof fn draft_suffix(at: int, rows: int, next: int, n: int, total: int, window: int)
    requires 0 <= at, rows > 0, at + rows <= next, n > 0, next + n <= total,
        at + rows + window > total,
    ensures next + window > total, next + n + window > total,
{}

/// Keep the mandatory draft allocation available when sizing an optional
/// expert block. The caller rounds the draft up to the Windows page size.
#[allow(dead_code)]
pub fn optional_pin_budget(physical:u64, commit:u64, cap:u64, page:u64, draft:u64) -> (r:u64)
    ensures
        r <= cap,
        r > 0 ==> page > 0 && r % page == 0,
        r > 0 ==> r + draft + 8589934592 <= physical,
        r > 0 ==> r + draft + 8589934592 <= commit,
{
    if physical < draft || commit < draft {
        return 0;
    }
    pin_budget(physical - draft, commit - draft, cap, page)
}

/// A snapshot of both limits, in bytes. Reserve 8 GiB for other work.
/// Rounding the allowance down to a page also covers a partial final page.
#[allow(dead_code)]
pub fn pin_budget(available:u64, commit:u64, limit:u64, page:u64) -> (r:u64)
    ensures
        r <= limit,
        page == 0 ==> r == 0,
        r > 0 ==> r + 8589934592 <= available && r + 8589934592 <= commit,
        page > 0 ==> r % page == 0,
        page > 0 && r + page <= limit && r + page + 8589934592 <= available
            ==> r + page + 8589934592 > commit,
{
    let spare = 8589934592u64;
    let free = if available < commit { available } else { commit };
    if page == 0 || free <= spare { return 0; }
    let room = free - spare;
    let cap = if limit < room { limit } else { room };
    let left = cap % page;
    assert(left <= cap) by {
        if cap < page {
            vstd::arithmetic::div_mod::lemma_small_mod(cap as nat, page as nat);
        }
    }
    let whole = cap - left;
    assert(whole % page == 0) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(cap as int, page as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(page as int, (cap / page) as int);
        assert(whole as int == (cap / page) as int * page as int);
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic((cap / page) as int, page as int);
    }
    whole
}

/// RDNA4 projects four 16-column panels per group. Invert each
/// accumulator coordinate across both 16-row sets. Adjacent columns
/// and the two K16 fragments need no reduction in a different wave.
pub proof fn rdna4_output(row:int, col:int)
    requires 0<=row<32, 0<=col<64,
    ensures ({
        let tid=(col/16)*32+(row%16)/8*16+col%16;
        let reg=row%8;
        let set=row/16;
        &&& 0<=tid<128 && 0<=reg<8 && 0<=set<2
        &&& (tid/32)*16+tid%16==col
        &&& set*16+(tid%32)/16*8+reg==row
        &&& (tid%32)/16*8+reg<16
    }),
{
    if row%16<8 {} else {}
}

/// In the paired FP32 recurrence each column is written by one
/// lane of one wave. No state row can straddle a head boundary.
pub proof fn paired_state(heads:int, unit:int, col:int)
    requires heads==12 || heads==24 || heads==40, 0<=unit<heads*64, 0<=col<128,
    ensures ({
        let group=unit/16;
        let tid=(unit%16)/2*32+col%32;
        &&& 0<=group<heads*4 && 0<=tid<256
        &&& group/4==unit/64
        &&& group*16+2*(tid/32)+unit%2==unit
        &&& (col/32)*32+tid%32==col
        &&& 0<=unit*128+col<heads*64*128
    }),
{
    if heads==12 {} else if heads==24 {} else {}
}

/// Independent limits for context length and the live attention tile.
/// No launch holds more than 256 rows of index scores. The host still
/// checks the aggregate arena when reserving all persistent KV layers.
#[allow(clippy::manual_range_contains)]
pub fn context(capacity:usize, rows:u32) -> (r:Option<(u32,u32)>)
    ensures
        r.is_some() == (4096 <= capacity <= 1048576 && 1 <= rows <= 4096),
        r.is_some() ==> ({
            let (n,tile) = r.unwrap();
            &&& n == capacity && rows <= n
            &&& tile == if rows < 256 {rows} else {256u32}
            &&& 0 < tile*n <= 268435456
            &&& 0 < n*128 <= 134217728
        }),
{
    if capacity < 4096 || capacity > 1048576 || rows == 0 || rows > 4096 { return None; }
    let tile = if rows < 256 {rows} else {256};
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(tile as int,256,capacity as int,1048576);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(tile as int,capacity as int);
    }
    Some((capacity as u32,tile))
}

/// Reserve all generated positions before the first tile. A generated
/// token is evaluated as input only when another output is requested.
#[allow(dead_code)] // Used only by the qualification generator.
pub fn generation_fits(prompt:usize, cap:usize, capacity:usize) -> (ok:bool)
    ensures ok == (1<=prompt && 1<=cap && prompt+cap<=capacity<=1048576),
{
    capacity<=1048576 && prompt>0 && cap>0 && prompt<capacity && cap<=capacity-prompt
}

pub proof fn incremental_position(prompt:int,cap:int,capacity:int,step:int)
    requires 1<=prompt, 0<=step<cap, prompt+cap<=capacity<=1048576,
    ensures
        0<=prompt+step-1<capacity,
        prompt+step<capacity,
        step+1<cap ==> prompt+step+1<capacity,
        step+1==cap && prompt+cap==capacity ==> prompt+step==capacity-1,
{}

pub proof fn residual_spool(rows:int,row:int,element:int)
    requires 4096<=rows<=1048576, 0<=row<rows, 0<=element<9216,
    ensures
        0<=4*(9216*row+element)<36864*rows<=38654705664,
        73728*rows<=77309411328,
        (4*(9216*row+element))/36864==row,
        (4*(9216*row+element))%36864==4*element,
{}

proof fn attention_mma_inverse(t:int)
    requires 0<=t<128,
    ensures ({
        let c=t/16+((t/2)%2)*8;
        let r=(t/4)%4*2+t%2;
        &&& 0<=c<16 && 0<=r<8
        &&& t==(c%8)*16+(r/2)*4+(c/8)*2+r%2
    }),
{
    assert(t/2/2==t/4);
    assert(t/4/4==t/16);
    assert(t==16*(t/16)+4*((t/4)%4)+2*((t/2)%2)+t%2);
}

pub proof fn attention_mma_writer(t:int,u:int)
    requires 0<=t<128, 0<=u<128,
    ensures ({
        let ct=t/16+((t/2)%2)*8;
        let rt=(t/4)%4*2+t%2;
        let cu=u/16+((u/2)%2)*8;
        let ru=(u/4)%4*2+u%2;
        &&& 0<=ct<16 && 0<=rt<8
        &&& ct==cu && rt==ru ==> t==u
    }),
{
    attention_mma_inverse(t);
    attention_mma_inverse(u);
}

/// Allocate a nonempty interval on a 64-byte boundary. The exclusive
/// cursor also fits a u32, including padding left by prior allocations.
#[allow(clippy::manual_div_ceil)]
pub fn reserve(cursor:u32, words:u64) -> (r:Option<(u32,u32)>)
    ensures
        r.is_some() == (words > 0 && ((cursor as int + 15) / 16) * 16 + words <= u32::MAX),
        r.is_some() ==> {
            let (start,end) = r.unwrap();
            &&& cursor <= start < cursor + 16
            &&& start % 16 == 0
            &&& end == start + words
            &&& start < end
        },
{
    let start = (cursor as u64 + 15) / 16 * 16;
    if words == 0 || start > u32::MAX as u64 || words > u32::MAX as u64 - start {
        return None;
    }
    Some((start as u32, (start + words) as u32))
}

/// A convolution needs the current and three preceding inputs. State
/// snapshots must cover the full inclusive rewind window.
pub fn history(max_rows:u32, rollback:u32) -> (r:Option<(u32,u32)>)
    ensures
        r.is_some() == (1 <= max_rows <= 4096 && rollback <= 63),
        r.is_some() ==> {
            let (slots,columns) = r.unwrap();
            &&& slots == rollback + 1
            &&& columns == rollback + max_rows + 4
            &&& 1 <= slots <= 64
            &&& 5 <= columns <= 4163
        },
{
    if max_rows == 0 || max_rows > 4096 || rollback > 63 { return None; }
    Some((rollback + 1, rollback + max_rows + 4))
}

proof fn distinct(old:int, new:int, period:int)
    requires 0 <= old < new < old + period,
    ensures old % period != new % period,
{
    vstd::arithmetic::div_mod::lemma_sub_mod_noop(new,old,period);
    vstd::arithmetic::div_mod::lemma_small_mod((new-old) as nat,period as nat);
    vstd::arithmetic::div_mod::lemma_small_mod(0,period as nat);
    if old % period == new % period {
        assert((new-old)%period == 0int%period);
        assert(false);
    }
}

/// Every pair of still-needed positions maps to different ring columns.
/// Every pair of still-rollbackable boundaries has distinct state slots.
pub proof fn live_window(old:int, new:int, rows:int, rollback:int)
    requires
        1 <= rows <= 4096, 0 <= rollback <= 63,
        0 <= old < new <= old + rollback + rows + 3,
    ensures
        old % (rollback + rows + 4) != new % (rollback + rows + 4),
        new - old <= rollback ==> old % (rollback + 1) != new % (rollback + 1),
{
    distinct(old,new,rollback+rows+4);
    if new - old <= rollback { distinct(old,new,rollback+1); }
}

/// Maximal bank of whole matrices within the device's per-allocation cap
/// and the kernel byte index. Alignment guarantees complete word loads.
pub fn bank_chunk(matrix_bytes:u64, remaining:u32, device_max:u64) -> (r:Option<(u32,u32)>)
    ensures
        r.is_some() == (matrix_bytes > 0 && matrix_bytes % 4 == 0
            && remaining > 0 && matrix_bytes <= device_max && matrix_bytes <= 4294967292),
        r.is_some() ==> {
            let (count,bytes) = r.unwrap();
            &&& 1 <= count <= remaining
            &&& bytes == count * matrix_bytes
            &&& bytes % 4 == 0
            &&& 4 <= bytes <= 4294967292
            &&& bytes <= device_max
            &&& count < remaining ==> bytes + matrix_bytes > device_max
                || bytes + matrix_bytes > 4294967292
        },
{
    let cap = if device_max < 4294967292u64 {device_max} else {4294967292u64};
    if matrix_bytes == 0 || matrix_bytes % 4 != 0 || remaining == 0 || matrix_bytes > cap {
        return None;
    }
    let fit = cap / matrix_bytes;
    let count = if fit < remaining as u64 {fit} else {remaining as u64};
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(cap as int,matrix_bytes as int);
        assert(0 <= cap % matrix_bytes < matrix_bytes);
        assert(1 <= fit && 1 <= count && 4 <= count * matrix_bytes <= cap) by (nonlinear_arith)
            requires
                4 <= matrix_bytes <= cap,
                cap == matrix_bytes * fit + cap % matrix_bytes,
                0 <= cap % matrix_bytes < matrix_bytes,
                remaining > 0, count == if fit < remaining {fit as int} else {remaining as int};
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(matrix_bytes as int,4);
        assert(count * matrix_bytes == (count * (matrix_bytes / 4)) * 4) by (nonlinear_arith)
            requires matrix_bytes == (matrix_bytes / 4) * 4;
    }
    let bytes = count * matrix_bytes;
    Some((count as u32,bytes as u32))
}

/// A 32-bit unaligned projection read can span two device words.
pub proof fn word_span(bytes:u32,offset:u32)
    requires bytes % 4 == 0, offset + 4 <= bytes,
    ensures
        offset / 4 < bytes / 4,
        offset % 4 != 0 ==> offset / 4 + 1 < bytes / 4,
{}

/// One signed half-unit code from the low nibble of each byte. Negative
/// zero, like positive zero, expands to a signed byte with all bits clear.
pub open spec fn mx_code(v:u32, shift:u32) -> u32 {
    let n = (v >> shift) & 15u32;
    if n == 0u32 {0u32} else if n == 1u32 {1u32} else if n == 2u32 {2u32} else if n == 3u32 {3u32} else if n == 4u32 {4u32} else if n == 5u32 {6u32} else if n == 6u32 {8u32} else if n == 7u32 {12u32} else if n == 8u32 {0u32} else if n == 9u32 {255u32} else if n == 10u32 {254u32} else if n == 11u32 {253u32} else if n == 12u32 {252u32} else if n == 13u32 {250u32} else if n == 14u32 {248u32} else {244u32}
}

proof fn mx_proof(v:u32, lo:u32, mid:u32, high:u32, sign:u32, positive:u32, out:u32)
    requires
        lo == v & 16843009u32,
        mid == (v >> 1) & 16843009u32,
        high == (v >> 2) & 16843009u32,
        sign == (v >> 3) & 16843009u32,
        positive == ((lo + mid*2 + high*4 + (high & mid)*2 + (high & lo)
            + (high & mid & lo)*2) as u32),
        out == (((positive ^ ((sign * 127) as u32)) + sign) as u32) ^ (sign << 7),
    ensures
        forall|j:u32| (j<=24 && j%8==0) ==>
            ((out>>j) & 255u32) == #[trigger] mx_code(v,j),
{
    assert forall|j:u32| (j<=24 && j%8==0) implies
        ((out>>j) & 255u32) == #[trigger] mx_code(v,j) by {
        let n = (v >> j) & 15u32;
        let expected = mx_code(v,j);
        assert(((out>>j) & 255u32) == expected) by (bit_vector)
            requires
                j<=24, j%8u32==0u32,
                n == (v >> j) & 15u32,
                expected == (if n == 0u32 {0u32} else if n == 1u32 {1u32} else if n == 2u32 {2u32} else if n == 3u32 {3u32} else if n == 4u32 {4u32} else if n == 5u32 {6u32} else if n == 6u32 {8u32} else if n == 7u32 {12u32} else if n == 8u32 {0u32} else if n == 9u32 {255u32} else if n == 10u32 {254u32} else if n == 11u32 {253u32} else if n == 12u32 {252u32} else if n == 13u32 {250u32} else if n == 14u32 {248u32} else {244u32}),
                lo == v & 16843009u32,
                mid == (v >> 1) & 16843009u32,
                high == (v >> 2) & 16843009u32,
                sign == (v >> 3) & 16843009u32,
                positive == ((lo + mid*2 + high*4 + (high & mid)*2 + (high & lo)
                    + (high & mid & lo)*2) as u32),
                out == (((positive ^ ((sign * 127) as u32)) + sign) as u32) ^ (sign << 7);
    }
}

/// Mirror the exact scalar operations of device/src/projection.rs.
/// check.rs compares the executable expression against that source.
#[allow(dead_code)]
pub fn proj_mx(v:u32) -> (out:u32)
    ensures
        forall|j:u32| (j<=24 && j%8==0) ==>
            ((out>>j) & 255u32) == #[trigger] mx_code(v,j),
{
    let lo:u32 = v & 16843009;
    let mid:u32 = (v >> 1) & 16843009;
    let high:u32 = (v >> 2) & 16843009;
    let sign:u32 = (v >> 3) & 16843009;
    assert(lo<=16843009 && mid<=16843009 && high<=16843009 && sign<=16843009
           && (high & mid)<=16843009 && (high & lo)<=16843009 && (high & mid & lo)<=16843009)
        by (bit_vector)
        requires
            lo == v & 16843009u32,
            mid == (v >> 1) & 16843009u32,
            high == (v >> 2) & 16843009u32,
            sign == (v >> 3) & 16843009u32;
    let positive:u32 = lo + mid*2 + high*4 + (high & mid)*2 + (high & lo)
        + (high & mid & lo)*2;
    assert((positive ^ ((sign * 127) as u32)) <= 2147483647) by (bit_vector)
        requires sign<=16843009, positive<=202116108;
    let result:u32 = ((positive ^ (sign * 127)) + sign) ^ (sign << 7);
    proof { mx_proof(v,lo,mid,high,sign,positive,result); }
    result
}

}
