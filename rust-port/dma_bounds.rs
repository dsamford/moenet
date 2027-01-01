//! CUDA upload scheduling. Offsets are byte counts relative to the
//! transfer and the start of a single context's pinned host allocation.
//! Event recording, successful waits, allocation lifetimes and DMA completion
//! are driver obligations outside the arithmetic proved here.
use vstd::prelude::*;

verus! {

pub const SLOT: usize = 8388608;
pub const COUNT: usize = 2;
pub const HOST_BYTES: usize = SLOT * COUNT;

pub const MAPS: usize = 4;
pub const MAP_BYTES: usize = 4096 * 10 * 4;

/// Host-side route mappings stay inside one slot until a completion event
/// allows reuse. A partial tile must still consist of whole u32 IDs.
pub fn map_offset(slot:usize, bytes:usize) -> (r:Option<usize>)
    ensures
        r.is_some() == (slot < MAPS && 0 < bytes <= MAP_BYTES && bytes % 4 == 0),
        r.is_some() ==> r.unwrap() == slot * MAP_BYTES,
        r.is_some() ==> r.unwrap() + bytes <= (slot+1) * MAP_BYTES <= MAPS * MAP_BYTES,
{
    assert(MAPS == 4 && MAP_BYTES == 163840);
    if slot >= MAPS || bytes == 0 || bytes > MAP_BYTES || bytes % 4 != 0 {
        None
    } else { Some(slot * MAP_BYTES) }
}

/// The half-open range must fit the allocation. The destination and every
/// addressed byte must be representable. A zero-byte operation is allowed
/// at a representable one-past address. No wrapping end pointer is formed.
#[inline]
pub fn dma_range(base:u64, capacity:usize, offset:usize, n:usize) -> (out:Option<u64>)
    ensures
        out.is_some() == (offset + n <= capacity && base + offset <= u64::MAX
            && (n == 0 || base + offset + n - 1 <= u64::MAX)),
        out.is_some() ==> {
            &&& out.unwrap() == base + offset
            &&& out.unwrap() + n <= base + capacity
            &&& n > 0 ==> out.unwrap() + n - 1 <= u64::MAX
        },
{
    if offset > capacity || n > capacity - offset || offset as u64 > u64::MAX - base {
        return None;
    }
    let dst = base + offset as u64;
    if n != 0 && (n - 1) as u64 > u64::MAX - dst {
        return None;
    }
    Some(dst)
}

/// The first slot is captured before iterating over data.chunks(SLOT).
/// Return the chunk's device address, host byte offset and exact length.
/// Reject a wrapped *whole transfer* before its first chunk is submitted.
#[inline]
pub fn dma_chunk(ptr:u64, n:usize, first:usize, i:usize)
    -> (out:Option<(u64,usize,usize)>)
    ensures
        out.is_some() == (first < COUNT && i * SLOT < n && ptr + n - 1 <= u64::MAX),
        out.is_some() ==> {
            let (dst,host,len) = out.unwrap();
            &&& i * SLOT <= usize::MAX
            &&& dst == ptr + i * SLOT
            &&& (dst - ptr) % (SLOT as int) == 0
            &&& host == ((first + i) % (COUNT as int)) * SLOT
            &&& host % SLOT == 0 && host + len <= HOST_BYTES <= isize::MAX
            &&& 0 < len <= SLOT
            &&& i * SLOT + len <= n
            &&& dst + len <= ptr + n
            &&& dst + len - 1 <= u64::MAX
            &&& (i + 1) * SLOT < n ==> len == SLOT && dst + len == ptr + (i + 1) * SLOT
            &&& (i + 1) * SLOT >= n ==> i * SLOT + len == n && dst + len == ptr + n
        },
{
    if first >= COUNT || n == 0 || i > (n-1)/SLOT { return None; }
    let start = i * SLOT;
    let rest = n - start;
    let len = if rest < SLOT { rest } else { SLOT };
    let dst = match dma_range(ptr,n,start,rest) {
        Some(dst) => dst,
        None => return None,
    };
    let host = ((first + i) % COUNT) * SLOT;
    Some((dst,host,len))
}

/// Every input byte belongs to exactly one live chunk. This avoids adding
/// SLOT-1 to n, which can overflow for the last partial chunk.
pub proof fn byte_owner(n:int, byte:int, candidate:int)
    requires 0 <= byte < n, 0 <= candidate,
    ensures ({
        let i = byte / (SLOT as int);
        let offset = byte % (SLOT as int);
        let rest = n - i * SLOT;
        let len = if rest < SLOT {rest} else {SLOT as int};
        &&& 0 <= i < (n + SLOT - 1) / (SLOT as int)
        &&& 0 <= offset < len
        &&& i * SLOT + offset == byte
        &&& candidate * SLOT <= byte < (candidate+1) * SLOT ==> candidate == i
    }),
{}

/// Any two different chunks have disjoint device ranges. In host memory
/// the slots coincide exactly at even distances. The most recent earlier
/// use is two submissions back. Waiting on that slot's recorded event
/// is still required before writing its bytes.
pub proof fn reuse(first:int, i:int, j:int)
    requires 0 <= first < COUNT, 0 <= i < j,
    ensures ({
        let a = (first + i) % (COUNT as int);
        let b = (first + j) % (COUNT as int);
        &&& i * SLOT + SLOT <= j * SLOT
        &&& (a == b) == ((j-i)%2 == 0)
        &&& a != b ==> a*SLOT + SLOT <= b*SLOT || b*SLOT + SLOT <= a*SLOT
        &&& a == b ==> i <= j - 2
        &&& j >= 2 ==> b == (first+j-2) % (COUNT as int)
        &&& b != (first+j-1) % (COUNT as int)
    }),
{}

/// Slot selection is continuous across transfers. Only committed chunks
/// advance the cursor. A bypassed upload consumes no slots.
pub proof fn advance(first:int, completed:int, i:int)
    requires 0 <= first < COUNT, 0 <= completed, 0 <= i,
    ensures ({
        let next = (first + completed) % (COUNT as int);
        &&& 0 <= next < COUNT
        &&& (next + 1) % (COUNT as int) == (first + completed + 1) % (COUNT as int)
        &&& (next + i) % (COUNT as int) == (first + completed + i) % (COUNT as int)
        &&& completed == 0 ==> next == first
    }),
{}

}
