//! Planning for fully overwritten weight banks. Every packed chunk begins
//! and ends on a complete group of K tiles. These arithmetic guarantees
//! assume successful writes, stream ordering and no reads before completion.
use vstd::prelude::*;

verus! {

/// Only layers that already page from files participate. No automatic
/// policy changes a plan's GPU slots or competes with the pinned store.
#[allow(dead_code)]
pub fn flash_defaults(flash_cuda:bool, baseline:bool, explicit:bool, slots:usize, store:u64) -> (on:bool)
    ensures
        on == (flash_cuda && !baseline && !explicit && 0 < slots < 512 && store == 0),
{
    flash_cuda && !baseline && !explicit && slots > 0 && slots < 512 && store == 0
}

/// Across one model's disjoint stage ranges, at most half physical RAM,
/// 64 GiB and the available bytes above 8 GiB. Values are logical mapping
/// charges; applications sharing a machine still check pressure at each wave.
#[allow(dead_code)]
pub fn flash_host_cap(total:u64, free:u64) -> (cap:u64)
    ensures
        2 * cap <= total,
        cap <= 68719476736,
        cap > 0 ==> cap + 8589934592 <= free,
        free <= 8589934592 ==> cap == 0,
{
    if free <= 8589934592 { return 0; }
    let room = free - 8589934592;
    let half = total / 2;
    let limit = if half < room { half } else { room };
    if limit < 68719476736 { limit } else { 68719476736 }
}

/// Budget the logical charge of one complete up/down pair, with page
/// rounding at both ends of both matrices. This is a host view budget,
/// independent of GPU residency and the Windows standby list.
pub fn host_pair_charge(up:u64, down:u64, page:u64) -> (r:Option<u64>)
    ensures
        r.is_some() == (0 < up <= 4294967296 && 0 < down <= 4294967296 && 0 < page <= 65536),
        r.is_some() ==> r.unwrap() == up + down + 4 * (page - 1),
        r.is_some() ==> 0 < r.unwrap() && r.unwrap() >= up + down,
{
    if up == 0 || up > 4294967296 || down == 0 || down > 4294967296
        || page == 0 || page > 65536 { return None; }
    Some(up + down + 4 * (page - 1))
}

/// Admission only changes where a miss reads its original bytes. A
/// repeated ID costs nothing. Never overdraw the layer's committed share.
pub fn host_admit(left:u64, cost:u64, held:bool, reused:bool) -> (r:(bool,u64))
    ensures
        r.1 <= left,
        held ==> r == (true,left),
        !r.0 ==> r.1 == left,
        r.0 && !held ==> reused && 0 < cost <= left && r.1 + cost == left,
        reused && 0 < cost <= left ==> r.0,
{
    if held { (true,left) }
    else if reused && 0 < cost && cost <= left { (true,left-cost) }
    else { (false,left) }
}

/// A large pooled sweep may read existing retained entries, but new
/// admissions must leave at least two thirds of the layer for later use.
/// Outside a sweep every remaining byte can serve a complete pair.
pub fn host_room(limit:u64, left:u64, cost:u64, sweep:bool) -> (ok:bool)
    ensures
        ok ==> 0 < cost <= left <= limit,
        ok && sweep ==> limit - left + cost <= limit / 3,
        ok && sweep ==> (left - cost) * 3 >= 2 * limit,
        !sweep ==> ok == (0 < cost <= left <= limit),
        0 < cost <= left <= limit && limit - left + cost <= limit / 3 ==> ok,
{
    if left > limit || cost == 0 || cost > left { return false; }
    !sweep || limit - (left - cost) <= limit / 3
}

/// A concurrent hint may address only the leading slice of the other
/// (streamed) queue. The owner must have useful work to overlap with it.
pub fn first_stream_group(retained:usize, streamed:usize, width:usize) -> (n:usize)
    ensures
        n <= streamed,
        n > 0 ==> 0 < retained <= 512 && n <= width <= 8 && streamed <= 512,
        n > 0 ==> n == streamed || n == width,
        0 < retained <= 512 && 0 < streamed <= 512 && 0 < width <= 8 ==> n > 0,
{
    if retained == 0 || retained > 512 || streamed > 512 || width > 8 { return 0; }
    if streamed < width { streamed } else { width }
}

/// Divide a single allowance among all eligible layers of a model.
pub fn host_share(bytes:u64, layers:usize) -> (r:Option<u64>)
    ensures
        r.is_some() == (1 <= layers <= 512),
        r.is_some() ==> r.unwrap() * layers <= bytes,
        r.is_some() ==> bytes - r.unwrap() * layers < layers,
{
    if layers == 0 || layers > 512 { return None; }
    let share = bytes / layers as u64;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(bytes as int, layers as int);
        assert(share * layers == layers * share) by(nonlinear_arith);
    }
    Some(share)
}

/// Partitioning the model over cards never multiplies a host allowance.
/// The layer count in a partial stage cannot increase its per-layer share.
#[allow(dead_code)]
pub fn flash_window_share(bytes:u64, local:usize, routed:usize) -> (r:Option<u64>)
    ensures
        r.is_some() == (1 <= local <= routed <= 512),
        r.is_some() ==> r.unwrap() * routed <= bytes,
        r.is_some() ==> bytes - r.unwrap() * routed < routed,
        r.is_some() ==> r.unwrap() * local <= bytes,
{
    if local == 0 || local > routed { return None; }
    let share = host_share(bytes, routed);
    proof {
        if share.is_some() {
            let n = share.unwrap();
            vstd::arithmetic::mul::lemma_mul_inequality(local as int, routed as int, n as int);
            assert(n * local == local * n && n * routed == routed * n) by(nonlinear_arith);
        }
    }
    share
}

/// The read-ahead thread can only see the following group of misses.
/// The demand scheduler retains the current group on the owner thread.
pub fn following_group(start:usize, count:usize, width:usize) -> (r:Option<(usize,usize)>)
    ensures
        r.is_some() == (start < count <= 512 && 1 <= width <= 8 && start + width < count),
        r.is_some() ==> ({
            let (lo,hi) = r.unwrap();
            &&& lo == start + width
            &&& start < lo < hi <= count
            &&& hi - lo <= width <= 8
            &&& hi == count || hi == lo + width
        }),
{
    if start >= count || count > 512 || width == 0 || width > 8 || start + width >= count {
        return None;
    }
    let lo = start + width;
    Some((lo, if lo + width < count { lo + width } else { count }))
}

/// Counts are clipped before this update. Age per routing decision, so
/// speculative rows influence placement only and stale heat drains to zero.
pub fn expert_heat(previous:u16, count:u8) -> (score:u16)
    ensures
        score == (previous as int * 7) / 8 + count as int * 32,
        count == 0 && previous > 0 ==> score < previous,
        count > 0 ==> score >= 32,
{
    let aged = previous as u32 * 7 / 8;
    (aged + count as u32 * 32) as u16
}

/// Candidates have already excluded live hits. Only borrow the transient
/// end of the queue when it is a distinct, in-bounds shared slot. Never
/// replace another owner's persistent entry, even for a malformed queue.
pub fn spill_choice(first:usize, end:usize, tail:usize, slots:usize,
    front:usize, back:usize, colder:bool) -> (s:Option<usize>)
    ensures
        s.is_some() ==> s.unwrap() < slots <= 512,
        s.is_some() ==> (first <= s.unwrap() < end || tail <= s.unwrap() < slots),
        s.is_some() ==> (s.unwrap() == front || s.unwrap() == back),
        s.is_some() && s.unwrap() != front ==> colder && tail <= s.unwrap() && front < end,
        first <= end <= tail <= slots <= 512 && first <= front < end
            && tail <= back < slots && colder ==> s == Some(back),
{
    if first > end || end > tail || tail > slots || slots > 512 || front >= slots
        || !(first <= front && front < end || tail <= front) { return None; }
    Some(if colder && front < end && tail <= back && back < slots { back } else { front })
}

/// The pool belongs to one layer during a prompt pass. During decode
/// each layer retains a private interval, followed by a shared tail
/// large enough for a four-row speculative round if capacity permits.
pub fn spill_window(slots:usize, layers:usize, owner:usize)
    -> (r:Option<(usize,usize,usize)>)
    ensures
        r.is_some() == (0 < slots <= 512 && owner < layers <= 512),
        r.is_some() ==> ({
            let (first, end, tail) = r.unwrap();
            &&& first <= end <= tail < slots
            &&& slots <= 40 ==> tail == 0
            &&& slots >= 40 ==> tail + 40 <= slots
            &&& slots > 40 ==> first == owner * ((slots - 40) / (layers as int))
            &&& slots > 40 ==> end == (owner + 1) * ((slots - 40) / (layers as int))
            &&& slots > 40 ==> tail == layers * ((slots - 40) / (layers as int))
        }),
{
    if slots == 0 || slots > 512 || owner >= layers || layers > 512 { return None; }
    if slots <= 40 { return Some((0,0,0)); }
    let share = (slots - 40) / layers;
    assert(share * layers <= slots - 40) by(nonlinear_arith)
        requires share == (slots - 40) / (layers as int), layers > 0, slots > 40;
    assert(owner * share <= (owner+1) * share <= layers * share == share * layers)
        by(nonlinear_arith) requires owner < layers, share >= 0;
    Some((owner * share, (owner+1) * share, layers * share))
}

pub proof fn distinct_windows(a:int,b:int,share:int)
    requires 0 <= a < b, 0 <= share,
    ensures (a + 1) * share <= b * share,
{
    assert((a+1)*share <= b*share) by(nonlinear_arith)
        requires a < b, 0 <= share;
}

/// Charge both matrices, including every scale. No fractional expert
/// or zero byte allocation may reach the allocator.
pub fn pool_bytes(full: u64, slots: usize) -> (r: Option<u64>)
    ensures
        r.is_some() ==> 1 <= slots <= 512 && 0 < r.unwrap() <= full,
        r.is_some() ==> r.unwrap() * 512 == full * slots,
        r.is_some() == (full > 0 && full % 512 == 0 && 1 <= slots <= 512),
{
    if full == 0 || full % 512 != 0 || slots == 0 || slots > 512 { return None; }
    let one = full / 512;
    assert(0 < one && one * 512 == full);
    assert(0 < one * slots <= full && one * slots * 512 == full * slots)
        by(nonlinear_arith) requires one * 512 == full, one > 0, 1 <= slots <= 512;
    Some(one * slots as u64)
}

/// Two disjoint destinations within the expired attention scratch.
/// Addresses are words. A matrix is copied only if it fits its own half.
pub fn dma_lane(first:u32, words:u32, end:u32, len:usize, lane:usize)
    -> (r:Option<u32>)
    ensures
        r.is_some() ==> 0 <= lane < 2 && 0 < len <= 8388608,
        r.is_some() ==> first <= r.unwrap() && r.unwrap() * 4 + len <= end * 4,
        r.is_some() && lane == 0 ==> r.unwrap() * 4 + len <= (first + words / 2) * 4,
        r.is_some() && lane == 1 ==> r.unwrap() == first + words / 2,
{
    if first >= end || end - first != words || lane > 1 || len == 0
        || len > 8388608 || (len + 3) / 4 > (words / 2) as usize {
        return None;
    }
    Some(if lane == 0 { first } else { first + words / 2 })
}

/// Each job goes to one of two queues. Its original index is retained
/// for scattering the physical mapping back onto the device.
pub fn route_queue(id:u32, retained:&[bool]) -> (q:Option<usize>)
    ensures
        q.is_some() == (retained.len() == 512 && id < 512),
        q.is_some() ==> q.unwrap() < 2,
        q.is_some() ==> (q.unwrap() == 0) == retained[id as int],
        q.is_some() ==> (q.unwrap() == 1) == !retained[id as int],
{
    if retained.len() != 512 || id >= 512 { return None; }
    Some(if retained[id as usize] { 0 } else { 1 })
}

/// Runtime repacking borrows only the expired attention partials. The
/// arena allocator places prior live tensors below first and expert
/// products at end. Even a truncated final chunk cannot cross either.
#[inline]
pub fn paging_room(first:u32, words:u32, end:u32) -> (r:Option<usize>)
    ensures
        r.is_some() == (words > 0 && first + words == end),
        r.is_some() ==> 0 < r.unwrap() <= 33554432,
        r.is_some() ==> first * 4 + r.unwrap() <= end * 4,
{
    if words == 0 || first >= end || end-first != words { return None; }
    if words >= 8388608 { Some(33554432) } else { Some(words as usize * 4) }
}

/// Publish a physical slot only after its inverse tag matches this exact
/// logical expert. A masked job is outside all real bank intervals.
#[inline]
pub fn wave_slot(logical:u32, slot:u32, tags:&[u32]) -> (r:Option<u32>)
    ensures
        r.is_some() == (logical < 512 && 1 <= tags.len() <= 512
            && (slot == u32::MAX || (slot < tags.len() && tags[slot as int] == logical))),
        r.is_some() ==> r.unwrap() == slot,
        r.is_some() && slot != u32::MAX ==> slot < tags.len() && tags[slot as int] == logical,
        r.is_some() && slot == u32::MAX ==> slot >= tags.len(),
{
    if logical >= 512 || tags.is_empty() || tags.len() > 512 {
        return None;
    }
    if slot != u32::MAX && (slot as usize >= tags.len() || tags[slot as usize] != logical) {
        return None;
    }
    Some(slot)
}

/// Two distinct unmasked experts cannot alias the same physical pair.
pub proof fn distinct_pairs(a:int,b:int,i:int,j:int,tags:Seq<u32>)
    requires 0<=i<tags.len(), 0<=j<tags.len(), tags[i]==a, tags[j]==b, a!=b,
    ensures i!=j,
{}

/// The sorted unique-expert list is traversed with chunks(slots). A job
/// referencing any entry belongs to exactly one such wave, including when
/// only a single expert remains at the end.
pub proof fn wave_owner(index:int, active:int, slots:int, wave:int)
    requires 0 <= index < active <= 512, 1 <= slots <= 512, 0 <= wave,
    ensures
        0 <= index/slots < (active-1)/slots+1,
        0 <= index%slots < slots,
        (wave*slots <= index < (wave+1)*slots) == (wave == index/slots),
{
    vstd::arithmetic::div_mod::lemma_div_is_ordered(index,active-1,slots);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(index,slots);
    vstd::arithmetic::mul::lemma_mul_is_commutative(slots,index/slots);
    assert(index == (index/slots)*slots + index%slots);
    assert((wave+1)*slots == wave*slots + slots) by(nonlinear_arith);
    if wave == index/slots {
        assert(wave*slots <= index < wave*slots + slots);
    } else if wave*slots <= index < (wave+1)*slots {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            index,slots,wave,index-wave*slots);
        assert(false);
    }
}

pub open spec fn bank_step(bytes:int, written:int, offset:int, len:int, next:int) -> bool {
    &&& bytes > 0 && len > 0
    &&& 0 <= written && written == offset
    &&& next == offset + len
    &&& written < next <= bytes
}

/// Authorize only a nonempty extension of the initialized prefix. The
/// caller commits the returned cursor only after a successful transfer
/// and publishes the bank only when that cursor equals its size.
#[inline]
pub fn bank_advance(bytes:usize, written:usize, offset:usize, len:usize)
    -> (out:Option<usize>)
    ensures
        out.is_some() == (bytes > 0 && len > 0 && written == offset && offset + len <= bytes),
        out.is_some() ==> bank_step(bytes as int, written as int, offset as int,
                                      len as int, out.unwrap() as int),
{
    if offset != written || len == 0 || offset >= bytes || len > bytes - offset {
        return None;
    }
    Some(offset + len)
}

/// Return the largest whole-group prefix of the remaining source that
/// fits in scratch. Compute by subtraction so even usize::MAX is safe.
#[inline]
pub fn pack_chunk(group:usize, available:usize, bytes:usize, pos:usize)
    -> (out:Option<usize>)
    ensures
        out.is_some() == (0 < group <= available && pos < bytes
            && bytes % group == 0 && pos % group == 0),
        out.is_some() ==> {
            let len = out.unwrap();
            &&& 0 < len <= available
            &&& pos + len <= bytes
            &&& len % group == 0
            &&& (pos + len) % (group as int) == 0
            &&& pos + len < bytes ==> len + group > available
        },
{
    if group == 0 || group > available || pos >= bytes
        || bytes % group != 0 || pos % group != 0 {
        return None;
    }
    let cap = available - available % group;
    let rest = bytes - pos;
    let len = if rest < cap {rest} else {cap};
    proof {
        let g = group as int;
        vstd::arithmetic::div_mod::lemma_mod_twice(available as int,g);
        vstd::arithmetic::div_mod::lemma_sub_mod_noop(available as int,(available % group) as int,g);
        vstd::arithmetic::div_mod::lemma_sub_mod_noop(bytes as int,pos as int,g);
        vstd::arithmetic::div_mod::lemma_small_mod(0,group as nat);
        assert(len % group == 0);
        vstd::arithmetic::div_mod::lemma_add_mod_noop(pos as int,len as int,g);
    }
    Some(len)
}

/// Convert byte coordinates into an exact nonempty interval of tile IDs.
/// Keep every device byte address within the kernel's u32 index range.
#[inline]
pub fn pack_tiles(tile:usize, offset:usize, len:usize, bank:usize)
    -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == ((tile == 136 || tile == 272 || tile == 544)
            && 0 < len && offset + len <= bank && offset % tile == 0
            && len % tile == 0 && bank <= u32::MAX),
        out.is_some() ==> {
            let (base,count) = out.unwrap();
            &&& base * tile == offset
            &&& count * tile == len
            &&& count > 0
            &&& base + count <= u32::MAX
            &&& (base + count) * tile <= bank
        },
{
    if (tile != 136 && tile != 272 && tile != 544)
        || len == 0 || offset > bank || len > bank - offset
        || offset % tile != 0 || len % tile != 0 || bank > u32::MAX as usize {
        return None;
    }
    let base = offset / tile;
    let count = len / tile;
    proof {
        if tile == 136 {
            assert((base + count) * 136 == offset + len);
        } else if tile == 272 {
            assert((base + count) * 272 == offset + len);
        } else {
            assert((base + count) * 544 == offset + len);
        }
    }
    Some((base as u32,count as u32))
}

/// The upload grid writes a complete tile, including all the scale bytes.
/// Invert matrix_pack's four layouts for an arbitrary destination byte.
/// The two Q8 words come from opposite halves of K. Only lanes divisible
/// by four store a scale. Compact tiles have no second group of rows.
pub open spec fn tile_written(halves:int, bytes:int, b:int) -> bool {
    let codes = halves * bytes * 128;
    let word = b / 4;
    if b < codes {
        let lane = word / (halves * bytes);
        let hi = word % halves;
        let upper = word / halves % bytes;
        &&& 0 <= lane < 32
        &&& 0 <= hi < halves
        &&& 0 <= upper < bytes
        &&& (lane * halves * bytes + upper * halves + hi) * 4 + b % 4 == b
    } else {
        let col = (b - codes) / bytes;
        let lane = col % 8 * 4;
        let hi = col / 8;
        &&& 0 <= lane < 32 && lane % 4 == 0
        &&& 0 <= hi < halves
        &&& codes + (lane / 4 + 8 * hi) * bytes + b % bytes == b
    }
}

#[verifier::rlimit(20)]
pub proof fn packed_byte(wide:bool, mx:bool, b:int)
    requires 0 <= b < (if wide {if mx {272int} else {544int}}
                            else {if mx {136int} else {272int}}),
    ensures tile_written(if wide {2int} else {1int}, if mx {1int} else {2int}, b),
{
    if wide {
        if mx { assert(tile_written(2,1,b)); } else {
            if b < 512 {
                let word = b / 4;
                assert(0 <= word < 128);
                assert(word / 4 * 4 + word / 2 % 2 * 2 + word % 2 == word);
                assert(word * 4 + b % 4 == b);
                assert(tile_written(2,2,b));
            } else {
                let col = (b - 512) / 2;
                assert(0 <= col < 16);
                assert(col % 8 + 8 * (col / 8) == col);
                assert(512 + col * 2 + b % 2 == b);
                assert(tile_written(2,2,b));
            }
        }
    } else {
        if mx { assert(tile_written(1,1,b)); } else { assert(tile_written(1,2,b)); }
    }
}

/// A pack_chunk offset or length in bytes is aligned both to a tile
/// and, in tile units, to the required number of K blocks.
pub proof fn group_alignment(x:int, tile:int, blocks:int)
    requires 0 <= x, tile == 136 || tile == 272 || tile == 544,
        0 < blocks, x % (tile * blocks) == 0,
    ensures x % tile == 0, (x / tile) % blocks == 0,
{
    vstd::arithmetic::div_mod::lemma_mod_breakdown(x,tile,blocks);
    if tile == 136 {
        assert(136 * ((x / tile) % blocks) + x % tile == 0);
    } else if tile == 272 {
        assert(272 * ((x / tile) % blocks) + x % tile == 0);
    } else {
        assert(544 * ((x / tile) % blocks) + x % tile == 0);
    }
}

/// Given the base and count returned by pack_tiles, each bank byte in
/// this launch has a live warp and a code or scale writer within its tile.
pub proof fn launch_byte(wide:bool, mx:bool, tile:int, base:int, count:int, b:int)
    requires
        tile == (if wide {if mx {272int} else {544int}}
                  else {if mx {136int} else {272int}}),
        0 <= base, base*tile <= b < (base+count)*tile <= u32::MAX,
    ensures ({
        let local = b / tile - base;
        &&& 0 <= local < count
        &&& 0 <= local / 8 < (count+7) / 8
        &&& 0 <= (local % 8) * 32 <= 224
        &&& (base + local)*tile + b % tile == b
        &&& tile_written(if wide {2int} else {1int},if mx {1int} else {2int},b%tile)
    }),
{
    if tile == 136 {
        assert(base <= b / 136 < base + count);
    } else if tile == 272 {
        assert(base <= b / 272 < base + count);
    } else {
        assert(base <= b / 544 < base + count);
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b,tile);
    packed_byte(wide,mx,b%tile);
}

/// One destination byte observed after a sequence of completed writes.
/// Each cut is the next write's start. The final cut is the bank size.
pub open spec fn committed(cuts:Seq<int>, n:int, b:int, old:u8, data:u8) -> (int,u8)
    decreases n,
{
    if n <= 0 { (0int,old) } else {
        let (count,value) = committed(cuts,n-1,b,old,data);
        if cuts[n-1] <= b < cuts[n] { (count+1,data) } else { (count,value) }
    }
}

/// No gaps or overlaps in a prefix of successful contiguous writes.
/// This applies to both packed tiles and plain byte copies, including
/// the separate source slices used for a subset of the experts.
pub proof fn prefix(cuts:Seq<int>, n:int, b:int, old:u8, data:u8)
    requires
        0 <= n < cuts.len(), cuts[0] == 0, 0 <= b,
        forall |i:int| 0 <= i < n ==> #[trigger] cuts[i] < cuts[i+1],
    ensures committed(cuts,n,b,old,data) ==
        if b < cuts[n] { (1int,data) } else { (0int,old) },
    decreases n,
{
    if n > 0 {
        assert(cuts[n-1] < cuts[n]);
        prefix(cuts,n-1,b,old,data);
    }
}

/// Chain the postconditions of successful bank_advance calls starting
/// with an empty bank. Every written byte has exactly one writer. Until
/// the final cursor equals the bank size, the cursor itself identifies
/// a byte still holding its old contents and publication must be blocked.
pub proof fn bank_publication(bank:int, cuts:Seq<int>, writes:Seq<(int,int)>,
                              n:int, b:int, old:u8, data:u8)
    requires
        0 <= n < cuts.len(), n <= writes.len(), cuts[0] == 0, 0 <= b < bank,
        forall |i:int| 0 <= i < n ==> bank_step(bank, cuts[i],
            (#[trigger] writes[i]).0, writes[i].1, cuts[i+1]),
    ensures
        0 <= cuts[n] <= bank,
        committed(cuts,n,b,old,data) ==
            if b < cuts[n] { (1int,data) } else { (0int,old) },
        cuts[n] == bank ==> committed(cuts,n,b,old,data) == (1int,data),
        cuts[n] < bank ==> committed(cuts,n,cuts[n],old,data) == (0int,old),
{
    assert forall |i:int| 0 <= i < n implies #[trigger] cuts[i] < cuts[i+1] by {
        assert(bank_step(bank, cuts[i], writes[i].0, writes[i].1, cuts[i+1]));
    }
    if n > 0 {
        assert(bank_step(bank, cuts[n-1], writes[n-1].0, writes[n-1].1, cuts[n]));
    }
    prefix(cuts,n,b,old,data);
    if cuts[n] < bank {
        prefix(cuts,n,cuts[n],old,data);
    }
}

/// At publication, any previous device contents give exactly the same
/// bytes as zero-initialized storage. This claim requires no reads or
/// publication of a partially written bank, including on upload failure.
pub proof fn full_overwrite(cuts:Seq<int>, n:int, bank:int, b:int, old:u8, data:u8)
    requires
        0 < n < cuts.len(), cuts[0] == 0, cuts[n] == bank, 0 <= b < bank,
        forall |i:int| 0 <= i < n ==> #[trigger] cuts[i] < cuts[i+1],
    ensures
        committed(cuts,n,b,old,data) == (1int,data),
        committed(cuts,n,b,old,data) == committed(cuts,n,b,0u8,data),
{
    prefix(cuts,n,b,old,data);
    prefix(cuts,n,b,0u8,data);
}

}
