//! Planning for fully overwritten weight banks. Every packed chunk begins
//! and ends on a complete group of K tiles. These arithmetic guarantees
//! assume successful writes, stream ordering and no reads before completion.
use vstd::prelude::*;

verus! {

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

pub proof fn packed_byte(wide:bool, mx:bool, b:int)
    requires 0 <= b < (if wide {if mx {272int} else {544int}}
                            else {if mx {136int} else {272int}}),
    ensures tile_written(if wide {2int} else {1int}, if mx {1int} else {2int}, b),
{
    if wide {
        if mx { assert(tile_written(2,1,b)); } else { assert(tile_written(2,2,b)); }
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
