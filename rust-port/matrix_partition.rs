//! Specification of the routing scans in device/src/group.rs.
//! The first scan counts occurrences before a slot. The second enumerates
//! the next eight occurrences from each aligned leader, including itself.
use vstd::prelude::*;
use crate::matrix_bounds::record_limit;

verus! {

pub open spec fn before(ids:Seq<u32>, e:u32, end:int) -> int
    decreases end,
{
    if end <= 0 || end > ids.len() { 0 }
    else { before(ids,e,end-1) + if ids[end-1] == e { 1int } else { 0int } }
}

pub open spec fn rank(ids:Seq<u32>, i:int) -> int {
    before(ids,ids[i],i)
}

pub open spec fn covers(ids:Seq<u32>, a:int, i:int) -> bool {
    &&& 0 <= a <= i < ids.len()
    &&& ids[a] == ids[i]
    &&& rank(ids,a) % 8 == 0
    &&& 0 <= rank(ids,i) - rank(ids,a) < 8
}

proof fn bound(ids:Seq<u32>, e:u32, n:int)
    requires 0 <= n <= ids.len(),
    ensures 0 <= before(ids,e,n) <= n,
    decreases n,
{
    if n>0 { bound(ids,e,n-1); }
}

proof fn strict(ids:Seq<u32>, e:u32, i:int, end:int)
    requires 0 <= i < end <= ids.len(), ids[i]==e,
    ensures before(ids,e,i) < before(ids,e,end),
    decreases end,
{
    if i+1<end { strict(ids,e,i,end-1); }
}

/// A scan cannot skip an occurrence rank, including with unrelated jobs
/// interleaved between two jobs for the same expert.
proof fn locate(ids:Seq<u32>, e:u32, end:int, r:int)
    requires 0 <= end <= ids.len(), 0 <= r < before(ids,e,end),
    ensures exists |i:int| 0 <= i < end && ids[i] == e && #[trigger] rank(ids,i)==r,
    decreases end,
{
    if end > 0 {
        if r < before(ids,e,end-1) {
            locate(ids,e,end-1,r);
        } else {
            assert(ids[end-1]==e);
            assert(rank(ids,end-1)==r);
        }
    }
}

pub proof fn complete(ids:Seq<u32>, i:int)
    requires 0 <= i < ids.len() <= 40960,
    ensures exists |a:int| #[trigger] covers(ids,a,i)
        && rank(ids,i)%8 == rank(ids,i)-rank(ids,a),
{
    let r = rank(ids,i);
    bound(ids,ids[i],i);
    crate::matrix_bounds::group_rank(r,ids.len() as int);
    strict(ids,ids[i],i,i+1);
    locate(ids,ids[i],i+1,(r/8)*8);
    let a = choose |a:int| 0<=a<i+1 && ids[a]==ids[i] && #[trigger] rank(ids,a)==(r/8)*8;
    assert(covers(ids,a,i));
}

pub proof fn one_leader(ids:Seq<u32>, a:int, b:int, i:int)
    requires covers(ids,a,i), covers(ids,b,i),
    ensures a==b,
{
    assert(rank(ids,a)==rank(ids,b));
    if a<b { strict(ids,ids[i],a,b); }
    if b<a { strict(ids,ids[i],b,a); }
}

pub proof fn ordered_slots(ids:Seq<u32>, a:int, i:int, j:int)
    requires covers(ids,a,i), covers(ids,a,j), i<j, ids.len()<=40960,
    ensures
        0 <= rank(ids,i)-rank(ids,a) < rank(ids,j)-rank(ids,a) < 8,
        0 <= 10*a + 2 + (rank(ids,j)-rank(ids,a)) < 409600,
{
    strict(ids,ids[a],i,j);
}

/// The wide path starts a scan at the beginning of its 128-job tile.
/// Adding just this local count to the exclusive histogram prefix gives
/// the same rank as the short path's full scan.
pub open spec fn local_count(ids:Seq<u32>,e:u32,start:int,end:int) -> int
    decreases end,
{
    if end<=start || end<=0 || end>ids.len() {0} else {
        local_count(ids,e,start,end-1) + if ids[end-1]==e {1int} else {0int}
    }
}

pub proof fn histogram_scan(ids:Seq<u32>,e:u32,start:int,end:int)
    requires 0<=start<=end<=ids.len()<=40960, end-start<=128,
    ensures
        0<=local_count(ids,e,start,end)<=end-start,
        before(ids,e,start)+local_count(ids,e,start,end)==before(ids,e,end),
        0<=before(ids,e,end)<=40960,
    decreases end,
{
    bound(ids,e,end);
    if start<end { histogram_scan(ids,e,start,end-1); }
}

/// Prefix over experts. Count the jobs and the groups of eight
/// independently, including experts with an empty histogram.
pub open spec fn population(ids:Seq<u32>,end:int,experts:int) -> int
    decreases experts,
{
    if experts<=0 {0} else {
        population(ids,end,experts-1)+before(ids,(experts-1) as u32,end)
    }
}

pub open spec fn records(ids:Seq<u32>,experts:int) -> int
    decreases experts,
{
    if experts<=0 {0} else {
        records(ids,experts-1)+(before(ids,(experts-1) as u32,ids.len() as int)+7)/8
    }
}

proof fn add_job(ids:Seq<u32>,end:int,experts:int)
    requires 0<=end<ids.len(), 0<=experts<=512,
    ensures population(ids,end+1,experts) == population(ids,end,experts)
        + if ids[end]<experts {1int} else {0int},
    decreases experts,
{
    if experts>0 { add_job(ids,end,experts-1); }
}

proof fn histogram_total(ids:Seq<u32>,end:int,experts:int)
    requires 0<=end<=ids.len(), 0<=experts<=512,
        forall|i:int| 0<=i<end ==> #[trigger] ids[i]<experts,
    ensures population(ids,end,experts)==end,
    decreases end,experts,
{
    if end>0 {
        histogram_total(ids,end-1,experts);
        add_job(ids,end-1,experts);
        assert(ids[end-1]<experts);
    } else if experts>0 {
        histogram_total(ids,0,experts-1);
    }
}

/// Every nonempty group has at least one job. At most one group per
/// expert can have holes and it has at most seven.
proof fn padding(ids:Seq<u32>,experts:int)
    requires 0<=experts<=512,
    ensures ({
        let jobs=population(ids,ids.len() as int,experts);
        let groups=records(ids,experts);
        &&& 0<=groups<=jobs
        &&& jobs<=8*groups<=jobs+7*experts
    }),
    decreases experts,
{
    if experts>0 {
        padding(ids,experts-1);
        bound(ids,(experts-1) as u32,ids.len() as int);
    }
}

pub proof fn compact_limit(ids:Seq<u32>,experts:int)
    requires 1<=ids.len()<=40960, 1<=experts<=512,
        forall|i:int| 0<=i<ids.len() ==> #[trigger] ids[i]<experts,
    ensures 1<=records(ids,experts)<=record_limit(ids.len() as int,experts)<=5568,
{
    histogram_total(ids,ids.len() as int,experts);
    padding(ids,experts);
}

proof fn ordered_prefix(ids:Seq<u32>,a:int,b:int)
    requires 0<=a<=b<=512,
    ensures 0<=records(ids,a)<=records(ids,b),
    decreases b-a,
{
    padding(ids,a);
    if a<b {
        ordered_prefix(ids,a,b-1);
        bound(ids,(b-1) as u32,ids.len() as int);
    }
}

/// Compact scatter uses the expert's prefix, then the rank of this
/// job among those with the same ID. The two header words are skipped.
pub open spec fn compact_word(ids:Seq<u32>,i:int) -> int {
    10*(records(ids,ids[i] as int)+rank(ids,i)/8)+2+rank(ids,i)%8
}

pub proof fn compact_slot(ids:Seq<u32>,experts:int,i:int)
    requires 0<=i<ids.len()<=40960, 1<=experts<=512,
        forall|j:int| 0<=j<ids.len() ==> #[trigger] ids[j]<experts,
    ensures ({
        let word=compact_word(ids,i);
        let e=ids[i] as int;
        &&& 0<=word<10*record_limit(ids.len() as int,experts)<=55680
        &&& records(ids,e)<=word/10<records(ids,e+1)
        &&& word%10==2+rank(ids,i)%8
    }),
{
    compact_limit(ids,experts);
    let e=ids[i] as int;
    assert(e<experts);
    ordered_prefix(ids,e+1,experts);
    padding(ids,e);
    bound(ids,ids[i],i);
    strict(ids,ids[i],i,ids.len() as int);
    assert(records(ids,e+1)==records(ids,e)+(before(ids,ids[i],ids.len() as int)+7)/8);
}

pub proof fn disjoint_slots(ids:Seq<u32>,experts:int,i:int,j:int)
    requires 0<=i<j<ids.len()<=40960, 1<=experts<=512,
        forall|k:int| 0<=k<ids.len() ==> #[trigger] ids[k]<experts,
    ensures compact_word(ids,i)!=compact_word(ids,j),
{
    compact_slot(ids,experts,i);
    compact_slot(ids,experts,j);
    if ids[i]<ids[j] {
        ordered_prefix(ids,ids[i] as int+1,ids[j] as int);
    } else if ids[j]<ids[i] {
        ordered_prefix(ids,ids[j] as int+1,ids[i] as int);
    } else {
        strict(ids,ids[i],i,j);
    }
}

}
