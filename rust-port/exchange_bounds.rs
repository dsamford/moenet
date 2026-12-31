//! Expert packet and MTP state contracts. The caller builds one ordered list
//! of job indices per owner and provides completed transfers and target states.
//! DMA completion, kernel execution and floating-point values are outside this model.
use vstd::prelude::*;

verus! {

/// Width counts binary32 values per job. Return byte lengths, never datum
/// counts. Up to 4096 rows times 10 experts fit in the full allocation.
#[inline]
pub fn packet_span(jobs:u32, active:u32, width:u32) -> (out:Option<(usize,usize)>)
    ensures
        out.is_some() == (1 <= jobs <= 40960 && 1 <= active <= jobs && 1 <= width <= 1536),
        out.is_some() ==> {
            let (full, packed) = out.unwrap();
            &&& full == jobs * width * 4
            &&& packed == active * width * 4
            &&& 4 <= packed <= full <= 251658240 <= isize::MAX
            &&& packed % 4 == 0 && full % 4 == 0
        },
{
    if jobs == 0 || jobs > 40960 || active == 0 || active > jobs || width == 0 || width > 1536 {
        return None;
    }
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(jobs as int,40960,width as int,1536);
        vstd::arithmetic::mul::lemma_mul_inequality(active as int,jobs as int,width as int);
        vstd::arithmetic::mul::lemma_mul_inequality(1,active as int,width as int);
    }
    Some(((jobs * width * 4) as usize, (active * width * 4) as usize))
}

/// The owner list stores job indices, not expert IDs. Repeated experts at
/// different job indices must remain separate even when rows are identical.
pub open spec fn owned(slots:Seq<u32>, owners:Seq<u32>, device:u32) -> bool {
    &&& slots.no_duplicates()
    &&& forall|i:int| 0 <= i < slots.len() ==>
        #[trigger] slots[i] < owners.len() && owners[slots[i] as int] == device
}

/// Different packet entries within one device or across different devices
/// cannot write overlapping bytes. The destination is indexed by the original
/// job, independent of completion order or expert weight residency.
pub proof fn exclusive(
    owners:Seq<u32>, a:Seq<u32>, b:Seq<u32>, da:u32, db:u32, i:int, j:int, width:int,
)
    requires
        owned(a,owners,da), owned(b,owners,db),
        0 <= i < a.len(), 0 <= j < b.len(), 1 <= width <= 1536,
        da != db || (a == b && i != j),
    ensures
        a[i] != b[j],
        (a[i] + 1) * width * 4 <= b[j] * width * 4
            || (b[j] + 1) * width * 4 <= a[i] * width * 4,
{
    assert(a[i] != b[j]);
    if a[i] < b[j] {
        vstd::arithmetic::mul::lemma_mul_inequality(a[i]+1,b[j] as int,width);
    } else {
        vstd::arithmetic::mul::lemma_mul_inequality(b[j]+1,a[i] as int,width);
    }
}

/// Every binary32 component has the same offset within its row before
/// packing and after scattering. The last component ends inside both spans.
pub proof fn stable_slot(slots:Seq<u32>, owners:Seq<u32>, device:u32, i:int, col:int, width:int)
    requires
        owned(slots,owners,device), slots.len() <= owners.len() <= 40960,
        0 <= i < slots.len(), 0 <= col < width <= 1536,
    ensures ({
        let job = slots[i] as int;
        let packed = (i * width + col) * 4;
        let full = (job * width + col) * 4;
        &&& owners[job] == device
        &&& 0 <= packed && packed + 4 <= slots.len() * width * 4
        &&& 0 <= full && full + 4 <= owners.len() * width * 4
        &&& full - job * width * 4 == packed - i * width * 4 == col * 4
    }),
{
    let job = slots[i] as int;
    vstd::arithmetic::mul::lemma_mul_inequality(0,i,width);
    vstd::arithmetic::mul::lemma_mul_inequality(0,job,width);
    vstd::arithmetic::mul::lemma_mul_inequality(i+1,slots.len() as int,width);
    vstd::arithmetic::mul::lemma_mul_inequality(job+1,owners.len() as int,width);
    assert((i+1)*width == i*width+width) by(nonlinear_arith);
    assert((job+1)*width == job*width+width) by(nonlinear_arith);
}

/// Flattened peer_pack and peer_scatter thread index. Both dispatches use
/// exactly the same slot lookup and within-row word offset.
pub proof fn packet_thread(slots:Seq<u32>, owners:Seq<u32>, device:u32, word:int, width:int)
    requires
        owned(slots,owners,device), slots.len() <= owners.len() <= 40960,
        1 <= width <= 1536, 0 <= word < slots.len() * width,
    ensures ({
        let i = word / width;
        let col = word % width;
        let job = slots[i] as int;
        &&& 0 <= i < slots.len()
        &&& 0 <= col < width
        &&& i * width + col == word
        &&& 0 <= job * width + col < owners.len() * width <= 62914560
        &&& owners[job] == device
    }),
{
    let i = word / width;
    let col = word % width;
    vstd::arithmetic::div_mod::lemma_mod_bound(word,width);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(word,width);
    assert(i*width == width*i) by(nonlinear_arith);
    if i >= slots.len() {
        vstd::arithmetic::mul::lemma_mul_inequality(slots.len() as int,i,width);
    }
    vstd::arithmetic::mul::lemma_mul_upper_bound(owners.len() as int,40960,width,1536);
    stable_slot(slots,owners,device,i,col,width);
}

/// The first pass of draft_pick visits four logits in each of 256 lanes.
/// Inverse equations identify a unique producer. Three words per group
/// require 768 words per row, larger than the 512 routing logits.
pub proof fn pick_thread(rows:int, group:int, lane:int, step:int)
    requires
        1 <= rows <= 16, 0 <= group < rows * 256,
        0 <= lane < 256, 0 <= step < 4,
    ensures ({
        let token = (group % 256) * 1024 + lane + step * 256;
        let word = (group / 256) * 262144 + token;
        &&& 0 <= token < 262144
        &&& 0 <= word < rows * 262144
        &&& word / 1024 == group
        &&& word % 256 == lane
        &&& (word % 1024) / 256 == step
        &&& 0 <= group * 3 && group * 3 + 3 <= rows * 768 <= 12288
        &&& 0 <= lane + 768 < 1024
    }),
{}

/// Every logit has a producer. The second pass consumes exactly the
/// matching first-pass triple for each row and lane.
pub proof fn pick_coverage(rows:int, word:int)
    requires 1 <= rows <= 16, 0 <= word < rows * 262144,
    ensures ({
        let row = word / 262144;
        let group = word / 1024;
        let step = (word % 1024) / 256;
        let lane = word % 256;
        &&& 0 <= group < rows * 256 && 0 <= lane < 256 && 0 <= step < 4
        &&& row * 262144 + (group % 256) * 1024 + lane + step * 256 == word
        &&& row * 256 + group % 256 == group
        &&& 0 <= row * 3 && row * 3 + 3 <= rows * 3
    }),
{}

/// The committed end excludes every speculative row. Check pos before
/// subtraction so even a hostile u32 position cannot wrap.
#[inline]
#[allow(clippy::manual_range_contains)]
pub fn draft_window(pos:u32, rows:u32, depth:u32, capacity:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (4096 <= capacity <= 1048576 && 1 <= rows <= 16 && depth <= 7 && pos + rows + depth <= capacity),
        out.is_some() ==> pos < out.unwrap() == pos + rows <= capacity - depth,
{
    if capacity < 4096 || capacity > 1048576 || rows == 0 || rows > 16 || depth > 7 || pos > capacity || rows + depth > capacity - pos {
        return None;
    }
    Some(pos + rows)
}

/// Positions index target hidden states. Seed is the initial carry at
/// position zero. The first committed input consumes the previous carry and
/// every later input consumes the preceding target state in the same batch.
pub proof fn carry<T>(history:Seq<T>, target:Seq<T>, seed:T, row:int)
    requires
        0 <= row < target.len() <= 16, history.len() + target.len() <= 1048576,
    ensures ({
        let pos = history.len() as int;
        let all = history + target;
        let old_carry = if pos == 0 {seed} else {history.last()};
        let input = if row == 0 {old_carry} else {target[row-1]};
        &&& (pos + row == 0 ==> input == seed)
        &&& (pos + row > 0 ==> input == all[pos + row - 1])
        &&& all.last() == target.last()
    }),
{}

/// Discard every proposal state. Replay pending and the accepted prefix
/// with the target states, including on full acceptance. The next carry is
/// target[accepted], never a discarded draft state or an unverified suffix.
pub proof fn replay<T>(history:Seq<T>, draft:Seq<T>, target:Seq<T>, accepted:int)
    requires
        0 <= accepted <= draft.len() <= 7,
        target.len() == 1 + draft.len(), history.len() + target.len() <= 1048576,
    ensures ({
        let pos = history.len() as int;
        let restored = (history + draft).take(pos);
        let committed = restored + target.take(1 + accepted);
        &&& restored == history
        &&& committed.len() == pos + 1 + accepted
        &&& committed.last() == target[accepted]
        &&& committed == (history + target).take(pos + 1 + accepted)
        &&& (history + target).len() - committed.len() == draft.len() - accepted
    }),
{
    let pos = history.len() as int;
    assert((history + draft).take(pos) =~= history);
    assert(history + target.take(1 + accepted) =~= (history + target).take(pos + 1 + accepted));
}

}
