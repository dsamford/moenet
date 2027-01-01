//! Matrix launch and writer coordinates. These are integer contracts.
//! The device instruction implementation and rounding are tested separately.
use vstd::prelude::*;

verus! {

pub open spec fn grid_ok(n:int,batches:int,columns:int,threads:int) -> bool {
    &&& 1 <= n <= 262144 && 1 <= batches <= 40960
    &&& (columns == 32 && threads == 64) || (columns == 128 && threads == 256)
        || (columns == 64 && (threads == 32 || threads == 64 || threads == 128 || threads == 256))
    &&& ((n + columns - 1) / columns) * batches * threads <= u32::MAX
}

pub open spec fn covers_grid(n:int,batches:int,columns:int,threads:int,count:int) -> bool {
    let tiles = (n + columns - 1) / columns;
    &&& (tiles - 1) * columns < n <= tiles * columns
    &&& count == tiles * batches
    &&& 1 <= count <= 335544320
    &&& count * threads <= u32::MAX
}

/// The largest routed launch can fit in u32 workgroups but overflow
/// a 32-bit global work-item ID. Check the product in a wider type.
#[allow(clippy::manual_div_ceil)]
fn work_grid(n:u32,batches:u32,columns:u32,threads:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == grid_ok(n as int,batches as int,columns as int,threads as int),
        out.is_some() ==> covers_grid(n as int,batches as int,columns as int,
                                       threads as int,out.unwrap() as int),
{
    if n==0 || n>262144 || batches==0 || batches>40960 {return None;}
    let tiles=if columns==32 && threads==64 {(n+31)/32}
        else if columns==128 && threads==256 {(n+127)/128}
        else if columns==64 && (threads==32 || threads==64 || threads==128 || threads==256) {(n+63)/64}
        else {return None;};
    assert(tiles == (n as int + columns - 1) / columns as int
        && (tiles - 1) * columns < n <= tiles * columns) by {
        if columns == 32 {} else if columns == 128 {} else {}
    }
    assert(1 <= tiles * batches <= 335544320) by (nonlinear_arith)
        requires 1 <= tiles <= 8192, 1 <= batches <= 40960;
    let count=tiles*batches;
    assert(count * threads <= u64::MAX) by (nonlinear_arith)
        requires 1 <= count <= 335544320, 1 <= threads <= 256;
    if (count as u64)*(threads as u64) > u32::MAX as u64 { return None; }
    Some(count)
}

/// Dense launches consume up to eight rows per batch. The original
/// sparse layout reserves one record per routed job, ten jobs per row.
#[allow(clippy::manual_div_ceil,clippy::manual_is_multiple_of)]
pub fn matrix_grid(n:u32,jobs:u32,mode:u32,columns:u32,threads:u32) -> (out:Option<u32>)
    ensures ({
        let batches = if mode==0 {(jobs as int + 7)/8} else {jobs as int};
        &&& out.is_some() == (((mode==0 && 1<=jobs<=4096)
               || (1<=mode<=2 && 1<=jobs<=40960 && jobs%10==0))
            && grid_ok(n as int,batches,columns as int,threads as int))
        &&& out.is_some() ==> covers_grid(n as int,batches,columns as int,
                                           threads as int,out.unwrap() as int)
        &&& out.is_some() && mode==0 ==> (batches-1)*8 < jobs <= batches*8
    }),
{
    if jobs==0 || jobs>40960 || mode>2 || (mode==0 && jobs>4096)
        || (mode!=0 && jobs%10!=0) {return None;}
    let batches=if mode==0 {(jobs+7)/8} else {jobs};
    work_grid(n,batches,columns,threads)
}

/// gfx1201 wave32 uses both register halves. One workgroup issues
/// four independent 16x16 tiles over 64 output columns.
#[allow(clippy::manual_div_ceil)]
pub fn wmma16_grid(n:u32, jobs:u32) -> (out:Option<u32>)
    ensures ({
        let batches=(jobs as int+15)/16;
        &&& out.is_some() == (1<=jobs<=4096 && grid_ok(n as int,batches,64,128))
        &&& out.is_some() ==> covers_grid(n as int,batches,64,128,out.unwrap() as int)
        &&& out.is_some() ==> (batches-1)*16 < jobs <= batches*16
    }),
{
    if jobs==0 || jobs>4096 {return None;}
    work_grid(n,(jobs+15)/16,64,128)
}

/// Two independent accumulator sets may share a single 16-column
/// weight panel. The group count covers the tail without padding reads.
#[allow(clippy::manual_div_ceil,clippy::manual_is_multiple_of)]
pub fn packed_grid(n:u32, rows:u32, reuse:bool) -> (out:Option<u32>)
    ensures ({
        let batches=if reuse {(rows as int+31)/32} else {(rows as int+15)/16};
        &&& out.is_some() == (n%16==0 && 1<=rows<=4096 && grid_ok(n as int,batches,64,128))
        &&& out.is_some() ==> covers_grid(n as int,batches,64,128,out.unwrap() as int)
        &&& out.is_some() && reuse ==> (batches-1)*32 < rows <= batches*32
        &&& out.is_some() && !reuse ==> (batches-1)*16 < rows <= batches*16
    }),
{
    if n%16!=0 || rows==0 || rows>4096 {return None;}
    if reuse { work_grid(n,(rows+31)/32,64,128) } else { wmma16_grid(n,rows) }
}

/// Groups of 128 rows by 128 columns for wide batches.
#[allow(clippy::manual_div_ceil,clippy::manual_is_multiple_of)]
pub fn wide_grid(n:u32, rows:u32) -> (out:Option<u32>)
    ensures ({
        let batches=(rows as int+127)/128;
        &&& out.is_some() == (n%16==0 && 1<=rows<=4096 && grid_ok(n as int,batches,128,256))
        &&& out.is_some() ==> covers_grid(n as int,batches,128,256,out.unwrap() as int)
        &&& out.is_some() ==> (batches-1)*128 < rows <= batches*128
    }),
{
    if n%16!=0 || rows==0 || rows>4096 {return None;}
    work_grid(n,(rows+127)/128,128,256)
}

/// Every Q8 code byte is recovered by the same column and K position
/// the WMMA reader uses. The 16 half scales occupy the disjoint suffix.
pub proof fn q8_panel(col:int,k:int)
    requires 0<=col<16, 0<=k<32,
    ensures ({
        let lane=col+16*((k/8)%2);
        let addr=(k/16)*256+lane*8+k%8;
        let word=addr/4;
        &&& 0<=lane<32 && 0<=addr<512<=512+2*col<544
        &&& (word/2)%16==col
        &&& (word/64)*16+((word/2)%32)/16*8+(word%2)*4+addr%4==k
        &&& ((512+2*col)/4-128)*2+col%2==col
    }),
{
    if k<8 {} else if k<16 {} else if k<24 {} else {}
}

/// Low and high MXFP4 codes share a byte. Its lane and K16
/// position remain recoverable, independently of the sign nibble.
pub proof fn mx_panel(col:int, k:int)
    requires 0<=col<16, 0<=k<32,
    ensures ({
        let addr=(k%16)/8*128 + col*8 + k%8;
        &&& 0<=addr<256<=256+col<272
        &&& (addr/8)%16==col
        &&& addr/128*8 + addr%8 + k/16*16==k
        &&& ((256+col)/4-64)*4+col%4==col
    }),
{
    if k<8 {} else if k<16 {} else if k<24 {} else {}
}

/// A live expert rank belongs to an even *relative* record. Prove
/// the paired read stays in this expert's own records, including tails.
pub proof fn wmma16_pair(first:int, total:int, rank:int, records:int)
    requires
        0<=rank<total<=40960,
        0<=first, first+(total+7)/8<=records<=5568,
    ensures ({
        let leader=first+2*(rank/16);
        let slot=rank%16;
        let addr=leader*10+2+slot+(if slot>=8 {2int} else {0int});
        &&& first<=leader<first+(total+7)/8
        &&& (leader-first)%2==0
        &&& (leader-first)*8+slot==rank
        &&& slot<total-(leader-first)*8
        &&& addr==(first+rank/8)*10+2+rank%8
        &&& first*10+2<=addr<(first+(total+7)/8)*10<=records*10
    }),
{
    if rank%16>=8 {} else {}
}

pub open spec fn record_limit(jobs:int,experts:int) -> int {
    let padded = (jobs + 7*experts)/8;
    if jobs < padded {jobs} else {padded}
}

/// At most seven unused slots per expert and at least one job per
/// group. The compact prefix proof in matrix_partition establishes both.
pub fn grouped_limit(jobs:u32,experts:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (1<=jobs<=40960 && 1<=experts<=512),
        out.is_some() ==> 1 <= out.unwrap() <= 5568,
        out.is_some() ==> out.unwrap() == record_limit(jobs as int,experts as int),
{
    if jobs==0 || jobs>40960 || experts==0 || experts>512 {return None;}
    let padded=(jobs+7*experts)/8;
    Some(if jobs<padded {jobs} else {padded})
}

/// Compact routing scratch, in u32 words. Each 128-job tile has a
/// histogram of 512 experts. Two more arrays store starts and counts.
/// The last component is the separate capacity of the ten-word records.
#[allow(clippy::manual_div_ceil)]
pub fn grouped_layout(jobs:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (1<=jobs<=40960),
        out.is_some() ==> {
            let (hist,meta,records)=out.unwrap();
            &&& hist == ((jobs+127)/128)*512
            &&& meta == hist+1024
            &&& records == record_limit(jobs as int,512)*10
            &&& records/10 <= hist
            &&& 512 <= hist <= 163840
            &&& 10 <= records <= 55680
            &&& meta + records <= 220544
        },
{
    match grouped_limit(jobs,512) {
        Some(groups) => {
            let hist=((jobs+127)/128)*512;
            Some((hist,hist+1024,groups*10))
        },
        None => None,
    }
}

pub proof fn histogram_offsets(jobs:int,job:int,expert:int)
    requires 0<=job<jobs<=40960, 0<=expert<512,
    ensures ({
        let hist=((jobs+127)/128)*512;
        let cell=job/128*512+expert;
        &&& 0<=cell<hist
        &&& cell/512==job/128 && cell%512==expert
        &&& hist<=hist+expert<hist+512<=hist+512+expert<hist+1024
        &&& hist+1024+record_limit(jobs,512)*10<=220544
    }),
{}

/// Float and quantized projections outside the matrix path use one
/// 256-thread workgroup per 8 or 64 columns. Splitting the job range
/// preserves each job's absolute ID, even in the final partial launch.
pub proof fn direct_launch(n:int,columns:int,jobs:int,start:int)
    requires 1<=n<=262144, columns==8 || columns==64, 0<=start<jobs<=40960,
    ensures ({
        let tiles=(n+columns-1)/columns;
        let cap=(u32::MAX as int / 256)/tiles;
        let chunk=if jobs-start<cap {jobs-start} else {cap};
        &&& 0<tiles<=32768
        &&& 0<chunk && start+chunk<=jobs
        &&& 0<chunk*tiles*256<=u32::MAX
        &&& start+chunk<jobs ==> (chunk+1)*tiles*256>u32::MAX
    }),
{
    let t=(n+columns-1)/columns;
    assert(1<=t<=32768) by { if columns==8 {} else {} }
    let limit=u32::MAX as int / 256;
    let cap=limit/t;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(limit,t);
    assert(0<=limit%t<t);
    assert(cap*t<=limit<(cap+1)*t) by (nonlinear_arith)
        requires limit==t*cap+limit%t, 0<=limit%t<t;
    assert(0<cap) by (nonlinear_arith) requires 1<=t<=32768, cap*t>limit-t, limit==16777215;
    if jobs-start<cap {
        assert(0<(jobs-start)*t<=limit) by (nonlinear_arith)
            requires 0<jobs-start<cap, t>0, cap*t<=limit;
    }
}

/// Compact launches reserve a record per possible group of eight
/// same-expert jobs and skip the unused tail after the device prefix.
pub fn grouped_grid(n:u32,jobs:u32,experts:u32,columns:u32,threads:u32) -> (out:Option<u32>)
    ensures ({
        let batches = record_limit(jobs as int,experts as int);
        &&& out.is_some() == (1<=jobs<=40960 && 1<=experts<=512
            && grid_ok(n as int,batches,columns as int,threads as int))
        &&& out.is_some() ==> covers_grid(n as int,batches,columns as int,
                                           threads as int,out.unwrap() as int)
    }),
{
    match grouped_limit(jobs,experts) {
        Some(batches) => work_grid(n,batches,columns,threads),
        None => None,
    }
}

/// Output ownership of the portable matrix kernels. Discard the padded
/// upper eight rows of the 16x16 AMD tiles. All other layouts are 8x64.
/// Kinds are RDNA4, CDNA4, Xe2, Apple SIMD and Apple tensor, respectively.
pub open spec fn valid(k:int,l:int,r:int)->bool {
    0<=l && 0<=r && (
        (k==0 && l<128 && r<8 && l%32<16)
     || (k==1 && l<256 && r<4 && l%64<32)
     || (k==2 && l<64 && r<8)
     || (k==3 && l<128 && r<4)
     || (k==4 && l<32 && r<16))
}
pub open spec fn cell(k:int,l:int,r:int)->(int,int) {
    if k==0 {((l%32)/16*8+r,l/32*16+l%16)}
    else if k==1 {((l%64)/16*4+r,l/64*16+l%16)}
    else if k==2 {(r,l)}
    else if k==3 {(l/64+2*r,l%64)}
    else {(r%8,l+(r/8)*32)}
}
pub open spec fn lane(k:int,row:int,col:int)->(int,int) {
    if k==0 {(col/16*32+col%16,row)}
    else if k==1 {(col/16*64+col%16+row/4*16,row%4)}
    else if k==2 {(col,row)}
    else if k==3 {(col+(row%2)*64,row/2)}
    else {(col%32,row+col/32*8)}
}

/// Both inverses hold, so every live output has exactly one writer. A
/// short tile only removes stores outside its live rectangle.
#[verifier::rlimit(20)]
pub proof fn unique_output(k:int,l:int,r:int)
    requires valid(k,l,r),
    ensures
        0<=cell(k,l,r).0<8,
        0<=cell(k,l,r).1<64,
        lane(k,cell(k,l,r).0,cell(k,l,r).1)==(l,r),
{
    if k==0 {} else if k==1 {} else if k==2 {} else if k==3 {} else {}
}

#[allow(dead_code)]
pub fn writer(kind:u32,row:u32,col:u32)->(out:Option<(u32,u32)>)
    ensures
        out.is_some()==(kind<5 && row<8 && col<64),
        out.is_some() ==> {
            let (l,r)=out.unwrap();
            &&& valid(kind as int,l as int,r as int)
            &&& cell(kind as int,l as int,r as int)==(row as int,col as int)
            &&& (l as int,r as int)==lane(kind as int,row as int,col as int)
        },
{
    if kind>=5 || row>=8 || col>=64 {return None;}
    if kind==0 {Some((col/16*32+col%16,row))}
    else if kind==1 {Some((col/16*64+col%16+row/4*16,row%4))}
    else if kind==2 {Some((col,row))}
    else if kind==3 {Some((col+(row%2)*64,row/2))}
    else {Some((col%32,row+col/32*8))}
}

/// The first occurrence in a bucket owns it. Even for a repeated
/// expert, each live job is uniquely reconstructible from its rank.
pub proof fn group_rank(rank:int,jobs:int)
    requires 0 <= rank < jobs <= 40960,
    ensures
        0 <= rank / 8 < 5120,
        0 <= rank % 8 < 8,
        (rank / 8) * 8 + rank % 8 == rank,
        0 <= (rank / 8) * 8 <= rank,
        (jobs - 1) * 10 + 2 + rank % 8 < 409600,
{}

}
