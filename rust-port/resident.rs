//! Checked upper bounds on retained, in-flight and mapped expert payloads.
use vstd::prelude::*;

verus! {

/// Half-open absolute slice indices. Test the end against both the backing
/// length and Rust's maximum byte slice size before narrowing to usize.
#[inline]
pub fn view(offset:u64, len:u64, total:u64) -> (r:Option<(usize,usize)>)
    ensures
        r.is_some() == (len > 0 && offset + len <= total && offset + len <= isize::MAX),
        r.is_some() ==> {
            &&& r.unwrap().0 == offset
            &&& r.unwrap().1 == offset + len
            &&& r.unwrap().0 < r.unwrap().1 <= total
            &&& r.unwrap().1 <= isize::MAX
        },
{
    if len == 0 || offset > total || len > total - offset {return None;}
    let end = offset + len;
    if end > isize::MAX as u64 {return None;}
    Some((offset as usize, end as usize))
}

/// Select one whole encoded matrix without permitting a partial trailing
/// matrix or an otherwise valid prefix of a truncated tensor.
#[inline]
#[allow(clippy::manual_is_multiple_of)] // Keep the remainder explicit in the Verus contract.
pub fn matrix(offset:u64, bytes:u64, index:u64, matrix_bytes:u64, total:u64)
    -> (r:Option<(usize,usize)>)
    ensures
        r.is_some() == (bytes > 0 && offset + bytes <= total && offset + bytes <= isize::MAX
            && matrix_bytes > 0 && bytes % matrix_bytes == 0 && index < bytes / matrix_bytes),
        r.is_some() ==> {
            &&& r.unwrap().0 == offset + index * matrix_bytes
            &&& r.unwrap().1 == r.unwrap().0 + matrix_bytes
            &&& offset <= r.unwrap().0 < r.unwrap().1 <= offset + bytes <= total
            &&& r.unwrap().1 <= isize::MAX
        },
{
    if view(offset, bytes, total).is_none() || matrix_bytes == 0 {return None;}
    let count = bytes / matrix_bytes;
    if index >= count || bytes % matrix_bytes != 0 {return None;}
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(bytes as int, matrix_bytes as int);
        assert(index * matrix_bytes + matrix_bytes <= matrix_bytes * count) by (nonlinear_arith)
            requires 0 <= index < count, matrix_bytes > 0;
    }
    let start = offset + index * matrix_bytes;
    Some((start as usize, (start + matrix_bytes) as usize))
}

/// Withhold advisory reads if available memory falls below the larger
/// of 2 GiB and one sixteenth of installed memory.
#[cfg_attr(not(feature = "mapped"), allow(dead_code))]
pub fn hint_allowance(request:u64, physical:u64, available:u64) -> (bytes:u64)
    ensures
        bytes <= request,
        bytes > 0 ==> {
            &&& available <= physical
            &&& bytes * 8 + 2147483648 <= available
            &&& bytes * 8 + physical / 16 <= available
        },
{
    let floor = physical / 16;
    let reserve = if floor > 2147483648u64 { floor } else { 2147483648u64 };
    if available > physical || available <= reserve {return 0;}
    let spare = (available - reserve) / 8;
    if request < spare {request} else {spare}
}

/// At most two hint producers overlap in a streamed decode.
#[cfg_attr(not(feature = "mapped"), allow(dead_code))]
pub fn hint_split(bytes:u64) -> (r:(u64,u64))
    ensures
        r.0 + r.1 == bytes,
        r.0 <= 134217728,
        r.0 <= r.1,
        bytes <= 268435456 ==> r.0 == bytes / 2,
        bytes >= 268435456 ==> r.0 == 134217728,
{
    let half = bytes / 2;
    let experts = if half > 134217728 {134217728u64} else {half};
    (experts, bytes - experts)
}

/// Largest nonempty prefix whose touched pages fit. Charge the first and
/// last pages in full, even for an unaligned view or a short final page.
/// Validate the entire view before narrowing it to a scheduling window.
#[inline]
#[cfg_attr(not(feature = "mapped"), allow(dead_code))]
pub fn page_window(offset:u64, len:u64, total:u64, remaining:u64, page:u64)
    -> (r:Option<(usize,usize,u64)>)
    ensures
        r.is_some() == (len > 0 && offset + len <= total && offset + len <= isize::MAX
            && 0 < page <= remaining),
        r.is_some() ==> {
            let (start, end, charge) = r.unwrap();
            &&& start == offset
            &&& start < end <= offset + len <= total
            &&& end <= isize::MAX
            &&& page <= charge <= remaining
            &&& charge == ((offset % page + end - offset - 1) / (page as int) + 1) * page
            &&& charge - page < offset % page + end - offset <= charge
            &&& end < offset + len ==> {
                &&& offset % page + end - offset == charge
                &&& charge + page > remaining
            }
        },
{
    if view(offset, len, total).is_none() || page == 0 || remaining < page {return None;}
    let count = remaining / page;
    proof {
        vstd::arithmetic::div_mod::lemma_div_non_zero(remaining as int, page as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(remaining as int, page as int);
        assert(page <= count * page == page * count) by (nonlinear_arith)
            requires count >= 1, page > 0;
    }
    let budget = count * page;
    let skip = offset % page;
    let room = budget - skip;
    let take = if len < room {len} else {room};
    let last = skip + take - 1;
    proof {
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(last as int, page as int, count as int);
    }
    let pages = last / page + 1;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(last as int, page as int);
        assert(page <= pages * page <= count * page) by (nonlinear_arith)
            requires 1 <= pages <= count, page > 0;
        assert(pages * page == page * (pages - 1) + page) by (nonlinear_arith);
    }
    Some((offset as usize, (offset + take) as usize, pages * page))
}

/// Admit the largest wave of distinct equal-sized pairs that fits the cache.
/// A lone streamed pair uses the separately reserved working buffer even when
/// the cache cannot retain a pair. Zero bytes is an invalid pair size.
#[inline]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub fn wave_pairs(pair_bytes:u64, cache_bytes:u64, count:usize) -> (width:usize)
    ensures
        (width == 0) == (count == 0 || pair_bytes == 0),
        width <= count,
        count > 0 && pair_bytes > 0 ==> {
            &&& width == (if cache_bytes < pair_bytes {1int}
                else if cache_bytes / pair_bytes >= count {count as int}
                else {(cache_bytes / pair_bytes) as int})
            &&& cache_bytes >= pair_bytes ==> width * pair_bytes <= cache_bytes
            &&& width < count ==> (width + 1) * pair_bytes > cache_bytes
        },
{
    if count == 0 || pair_bytes == 0 {return 0;}
    if cache_bytes < pair_bytes {
        proof {
            assert(2 * pair_bytes > cache_bytes) by (nonlinear_arith)
                requires cache_bytes < pair_bytes;
        }
        return 1;
    }
    let cap = cache_bytes / pair_bytes;
    proof {
        vstd::arithmetic::div_mod::lemma_div_non_zero(cache_bytes as int, pair_bytes as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(cache_bytes as int, pair_bytes as int);
        assert((cap + 1) * pair_bytes == pair_bytes * cap + pair_bytes) by (nonlinear_arith);
        if cap >= count {
            assert(count * pair_bytes <= pair_bytes * cap) by (nonlinear_arith)
                requires count <= cap, pair_bytes > 0;
        } else {
            assert(cap * pair_bytes == pair_bytes * cap) by (nonlinear_arith);
        }
    }
    if cap >= count as u64 {count} else {cap as usize}
}

/// Charge the entire requested cache, including headroom that is still empty.
pub fn reserved_cost(base:u64, peak:u64, prefetch:bool, capacity:u64) -> (cost:Option<u64>)
    ensures
        cost.is_some() == (base + peak + (if prefetch {peak as int} else {0int}) + capacity <= u64::MAX),
        cost.is_some() ==> cost.unwrap() == base + peak + (if prefetch {peak as int} else {0int}) + capacity,
{
    match crate::quant::streamed_cost(base, peak, prefetch) {
        None => None,
        Some(stream) => {
            if capacity > u64::MAX - stream {None} else {Some(stream + capacity)}
        }
    }
}

/// One atomic pair transition. Reject invalid evidence, including a freed
/// amount greater than the stored charge, before doing machine arithmetic.
pub fn replace(used:u64, limit:u64, freed:u64, incoming:u64) -> (after:Option<u64>)
    ensures
        after.is_some() == (freed <= used <= limit && used - freed + incoming <= limit),
        after.is_some() ==> {
            &&& after.unwrap() == used - freed + incoming
            &&& after.unwrap() <= limit
            &&& incoming <= after.unwrap()
        },
{
    if used > limit || freed > used {return None;}
    let left=used-freed;
    if incoming > limit-left {None} else {Some(left+incoming)}
}

} // verus!
