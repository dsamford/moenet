//! Expert packet and MTP state contracts. The caller builds one ordered list
//! of job indices per owner and provides completed transfers and target states.
//! DMA completion, kernel execution and floating-point values are outside this model.
use vstd::prelude::*;

verus! {

/// A token ID and coordinate always select an in-bounds packed BF16
/// halfword. Do not multiply the element index by two in a signed int.
pub proof fn embedding_word(token:int,width:int,k:int)
    requires 0<=token<262144, width==3072 || width==5632, 0<=k<width,
    ensures ({
        let elem=token*width+k;
        &&& 0<=elem<=u32::MAX
        &&& 0<=elem/2<262144*width/2
        &&& elem%2==k%2
        &&& 2*(elem/2)+elem%2==elem
    }),
{
    if width==3072 {} else {}
}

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

/// The same two passes for one half of the vocabulary on each of two cards:
/// 128 groups and 131072 words per row. Every token has one producer, on the
/// card `side` that holds its matrix row.
pub proof fn half_pick(rows:int, side:int, row:int, token:int)
    requires 1 <= rows <= 8, 0 <= side < 2, 0 <= row < rows,
        side * 131072 <= token < (side + 1) * 131072,
    ensures ({
        let local = token - side * 131072;
        let word = row * 131072 + local;
        let group = word / 1024;
        let step = (word % 1024) / 256;
        let lane = word % 256;
        &&& 0 <= word < rows * 131072
        &&& 0 <= group < rows * 128 && group / 128 == row
        &&& (group / 128) * 131072 + (group % 128) * 1024 + lane + step * 256 == word
        &&& side * 131072 + (group % 128) * 1024 + lane + step * 256 == token
        &&& row * 128 + group % 128 == group
        &&& 0 <= group * 3 && group * 3 + 3 <= rows * 384
    }),
{}

/// A local CUDA prompt never needs a tile larger than the smallest supported
/// width covering the input. Longer prompts are split by the generator.
pub fn cuda_prompt_cap(tokens:usize) -> (width:usize)
    ensures
        width==16 || width==64 || width==128 || width==256 || width==512,
        tokens<=512 ==> tokens<=width,
        tokens>512 ==> width==512,
        width>16 ==> tokens>16,
        width>64 ==> tokens>64,
        width>128 ==> tokens>128,
        width>256 ==> tokens>256,
{
    if tokens<=16 {16} else if tokens<=64 {64} else if tokens<=128 {128}
    else if tokens<=256 {256} else {512}
}

/// Price the target and the draft together without adding two u64 sizes.
/// The caller has already removed the device headroom from room.
pub fn shared_target_room(room:u64, draft:u64, target:u64) -> (fits:bool)
    ensures fits == (target + draft <= room),
{
    draft <= room && target <= room-draft
}

/// The committed end excludes every speculative row. Check pos before
/// subtraction so even a hostile u32 position cannot wrap.
#[inline]
#[allow(clippy::manual_range_contains)]
pub fn draft_window(pos:u32, rows:u32, depth:u32, capacity:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (4096 <= capacity <= 1048576 && 1 <= rows <= 16 && depth <= 7 && pos + rows + depth <= capacity),
        out.is_some() ==> pos < out.unwrap() == pos + rows <= capacity - depth,
{
    draft_commit(pos,rows,depth,capacity,16)
}

/// Confirmed prompt commits may have a wider graph. Never use that
/// allocation as speculative depth or commit a proposed position.
#[inline]
#[allow(clippy::manual_range_contains)]
pub fn draft_commit(pos:u32, rows:u32, depth:u32, capacity:u32, limit:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == ((limit==16 || limit==64 || limit==128 || limit==256 || limit==512) &&
            4096 <= capacity <= 1048576 && 1 <= rows <= limit && depth <= 7 && pos + rows + depth <= capacity),
        out.is_some() ==> pos < out.unwrap() == pos + rows <= capacity - depth,
{
    if limit!=16 && limit!=64 && limit!=128 && limit!=256 && limit!=512 {return None;}
    if capacity < 4096 || capacity > 1048576 || rows == 0 || rows > limit || depth > 7 || pos > capacity || rows + depth > capacity - pos {
        return None;
    }
    Some(pos + rows)
}

/// Equal column shards keep each K dot intact. Check the three scratch
/// ranges in words before either GPU starts work.
#[allow(clippy::manual_is_multiple_of)]
pub fn column_pair(rows:u32, k:u32, half:u32, local:u32, input:u32, output:u32) -> (ok:bool)
    ensures
        ok ==> 1 <= rows <= 4096 && 0 < k <= 22528 && 0 < half <= 11264,
        ok ==> rows*k <= input && rows*half <= output && rows*2*half <= local,
        ok ==> rows*2*half <= u32::MAX && rows*k*4 <= u32::MAX,
{
    if rows==0 || rows>4096 || k==0 || k>22528 || half==0 || half>11264 || half%64!=0 {return false;}
    assert(rows*k*4<=u32::MAX && rows*k<=u32::MAX) by(nonlinear_arith)
        requires 1<=rows<=4096, 1<=k<=22528;
    assert(rows*2*half<=u32::MAX && rows*half<=u32::MAX) by(nonlinear_arith)
        requires 1<=rows<=4096, 1<=half<=11264;
    rows*k<=input && rows*half<=output && rows*2*half<=local
}

pub proof fn column_coverage(row:int,col:int,rows:int,half:int)
    requires 0<=row<rows<=4096, 0<half<=11264, 0<=col<half,
    ensures
        0<=row*half+col<rows*half,
        rows*half<=rows*half+row*half+col<2*rows*half,
        0<=row*(2*half)+col<row*(2*half)+half+col<2*rows*half,
{
    assert((row+1)*half<=rows*half) by(nonlinear_arith)
        requires 0<=row<rows, half>0;
    assert((row+1)*half==row*half+half) by(nonlinear_arith);
    assert(0<=row*half) by(nonlinear_arith) requires row>=0,half>0;
    assert(row*(2*half)==2*(row*half)) by(nonlinear_arith);
    assert(2*rows*half==2*(rows*half)) by(nonlinear_arith);
}

/// Each retained output consumes exactly the draw for its absolute
/// position, independent of how many rejected suffix rows were evaluated.
pub proof fn sampling_rewind(start:int, kept:int, proposed:int, row:int)
    requires
        0 <= start, 1 <= kept <= proposed+1 <= 8, kept <= row < proposed+1,
        start + proposed + 1 <= 1048576,
    ensures
        start + 1 + row == (start + kept) + 1 + (row - kept),
        0 <= row-kept < 8,
        5 <= 5 + row < 13,
        start + 1 + row <= 1048576,
{}

pub proof fn sampler_scratch(row:int, group:int, lane:int)
    requires 0 <= row < 8, 0 <= group < 256, 0 <= lane < 64,
    ensures
        0 <= (row*256+group)*64+lane < (row+1)*24*704,
        0 <= row*64+lane < (row+1)*3072,
        0 <= row*262144 + group*1024 < (row+1)*262144,
{}

pub proof fn column_copy<T>(a:Seq<T>, b:Seq<T>, i:int)
    requires a.len()==b.len(), 0<=i<a.len(),
    ensures (a+b)[i]==a[i], (a+b)[a.len()+i]==b[i],
{}

/// The DFlash2 anchor plus all masks must fit one verification frame.
/// Only confirmed readouts can advance the sliding-window cursor.
#[allow(clippy::manual_range_contains)]
pub fn dflash_commit(pos:u32, rows:u32, depth:u32, capacity:u32, limit:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == ((limit==16 || limit==64 || limit==128 || limit==256 || limit==512) &&
            4096 <= capacity <= 1048576 && 1 <= rows <= limit && depth <= 15 &&
            pos + rows + depth + (if depth>0 {1int} else {0int}) <= capacity),
        out.is_some() ==> pos < out.unwrap() == pos + rows <= capacity,
        out.is_some() && depth>0 ==> out.unwrap()+depth < capacity && depth+1 <= 16,
{
    let end = draft_commit(pos,rows,0,capacity,limit)?;
    if depth>15 || (depth>0 && depth >= capacity-end) {return None;}
    Some(end)
}

/// K and V each have a 2048-slot confirmed ring and a disjoint 16-row
/// speculative tile. A rejected suffix cannot evict a confirmed key.
pub proof fn dflash_slots(pos:int, offset:int, earlier:int, lane:int)
    requires 0 <= earlier < pos, pos-earlier <= 2048, 0 <= offset < 16, 0 <= lane < 256,
    ensures
        0 <= (earlier % 2048)*256+lane < 2048*256,
        2048*256 <= (2048+offset)*256+lane < 2064*256,
        pos-earlier < 2048 ==> (earlier%2048) != (pos%2048),
{
    if earlier%2048 == pos%2048 {
        assert((pos-earlier)%2048 == 0) by (nonlinear_arith)
            requires earlier%2048 == pos%2048;
    }
}

/// Preserve the fork's small-matrix reduction for a partial final frame.
/// The first range contains exactly all complete frames, and each lane in
/// the second range reads the target carry corresponding to its position.
pub fn commit_cut(rows:u32) -> (full:u32)
    ensures
        full<=rows<full+16,
        full%16==0,
        rows-full==rows%16,
        rows<=256 ==> full<=256,
        rows<=512 ==> full<=512 && full/16<=32,
{
    rows/16*16
}

/// Positions index target hidden states. Seed is the initial carry at
/// position zero. The first committed input consumes the previous carry and
/// every later input consumes the preceding target state in the same batch.
pub proof fn carry<T>(history:Seq<T>, target:Seq<T>, seed:T, row:int)
    requires
        0 <= row < target.len() <= 512, history.len() + target.len() <= 1048576,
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
