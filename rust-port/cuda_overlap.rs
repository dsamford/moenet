//! Each position is a zero-based CUDA graph node. Predecessors use one-based
//! indices so that zero unambiguously denotes the root (no dependency).
use vstd::prelude::*;

verus! {

/// The measured graph policy is opt-in. A one- to four-row decode can
/// also run the router independently. The regular fork has less overhead
/// on wider batches. Other boards keep their original graph.
pub fn adaptive(qualified:bool, rows:u32) -> (level:u8)
    ensures
        level <= 2,
        (level == 0) == (!qualified || rows == 0 || rows > 512),
        (level == 2) == (qualified && 1 <= rows <= 4),
        (level == 1) == (qualified && 5 <= rows <= 512),
{
    if !qualified || rows == 0 || rows > 512 { 0 }
    else if rows <= 4 { 2 }
    else { 1 }
}

/// Two disjoint, nonempty runs [begin, mixer) and [mixer, join).
/// Both follow the last common node. The next node must wait for both tails.
pub fn branch_edges(begin: usize, mixer: usize, join: usize, count: usize)
    -> (r: Option<(usize, usize, usize)>)
    ensures
        r.is_some() == (begin < mixer && mixer < join && join < count),
        r.is_some() ==> ({
            let (fork, expert_tail, mixer_tail) = r.unwrap();
            &&& fork == begin
            &&& fork == 0 || fork - 1 < begin
            &&& fork < mixer
            &&& begin <= expert_tail - 1 < mixer
            &&& mixer <= mixer_tail - 1 < join
            &&& expert_tail - 1 == mixer - 1
            &&& mixer_tail - 1 == join - 1
            &&& expert_tail < mixer_tail < count
        }),
{
    if begin < mixer && mixer < join && join < count {
        Some((begin, mixer, join))
    } else {
        None
    }
}

/// A resident routed layer may fork the FP32 router and latent projection
/// from the same read as the mixer. Jobs in [products,mixer) consume both
/// the router's IDs and latent rows. All tail numbers are one-based.
pub fn route_edges(begin:usize, latent:usize, products:usize, mixer:usize)
    -> (r: Option<(usize, usize, usize)>)
    ensures
        r.is_some() == (begin < latent && latent < products && products < mixer),
        r.is_some() ==> ({
            let (root, ids, projection) = r.unwrap();
            &&& root == begin && root < latent
            &&& ids == latent && begin <= ids - 1 < latent
            &&& projection == products && latent <= projection - 1 < products
            &&& ids < projection && projection < mixer
        }),
{
    branch_edges(begin, latent, products, mixer)
}

/// A tape flush between the common read and any cut of a three-way fork
/// invalidates those marks. A paged route cannot take this path.
pub fn same_tape(start:u64, latent:u64, products:u64, mixer:u64) -> (valid:bool)
    ensures valid == (start == latent && start == products && start == mixer),
{
    start == latent && latent == products && products == mixer
}

/// The pager may submit the previous tape more than once while looking up
/// routes. Its last ID write precedes all launches left in the new tape.
pub fn branch_start(previous: u64, now: u64, mark: usize, mixer: usize) -> (r: Option<usize>)
    ensures
        r.is_some() == (previous <= now && mixer > 0 && (previous != now || mark < mixer)),
        r.is_some() ==> r.unwrap() < mixer,
        r.is_some() && previous == now ==> r.unwrap() == mark,
        r.is_some() && previous != now ==> r.unwrap() == 0,
{
    if previous > now { return None; }
    let begin = if previous == now { mark } else { 0 };
    if begin < mixer { Some(begin) } else { None }
}

/// Scratch for the shared FFN and its packed mixer inputs. Extents are
/// FP32 words. A Q8 input uses one byte per value and a scale per 32.
pub fn mixer_words(rows: u32, hidden: u32, k: u32) -> (r: Option<(u32,u32,u32)>)
    ensures
        r.is_some() ==> ({
            let (y,c,s) = r.unwrap();
            &&& y == rows * hidden
            &&& 4 * c == rows * k
            &&& 32 * s == rows * k
            &&& y <= 4 * c
            &&& y > 0 && c > 0 && s > 0
        }),
{
    if rows == 0 || rows > 4096 || hidden == 0 || hidden > k || k > 65536 || k % 32 != 0 {
        return None;
    }
    let blocks = k / 32;
    assert(blocks * 32 == k && 0 < blocks <= 2048);
    assert(0 < rows * blocks <= 8388608 &&
           0 < rows * hidden <= rows * blocks * 32 &&
           rows * blocks * 32 == rows * k) by (nonlinear_arith)
        requires 0 < rows <= 4096, 0 < blocks <= 2048,
                 blocks * 32 == k, 0 < hidden <= k;
    let scales = rows * blocks;
    Some((rows * hidden, scales * 8, scales))
}

}
