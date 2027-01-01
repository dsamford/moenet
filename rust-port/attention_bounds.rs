//! Attention window selection and the integer writer layout of the
//! four-head score and value kernels. Key ordinals refer to positions
//! in the selected list. Selection and floating-point math are separate.
use vstd::prelude::*;

verus! {

pub open spec fn visible(end:int) -> int {
    if end < 2048 {end} else {2048}
}

/// Return the live row count, exclusive absolute key limit, and number
/// of 64-key value chunks. Test by subtraction before adding any inputs.
#[allow(clippy::manual_div_ceil)]
pub fn attention_window(pos:u32,rows:u32,start:u32,heads:u32) -> (out:Option<(u32,u32,u32)>)
    ensures
        out.is_some() == (pos+rows<=1048576 && 1<=rows<=4096 && start<rows && (heads==8 || heads==16 || heads==32)),
        out.is_some() ==> {
            let (count,end,parts)=out.unwrap();
            &&& 1<=count<=256 && start+count<=rows
            &&& count==256 || start+count==rows
            &&& count<=end<=1048576 && end==pos+start+count
            &&& parts==(visible(end as int)+63)/64 && 1<=parts<=32
            &&& (parts-1)*64<visible(end as int)<=parts*64
        },
{
    if pos>1048576 || rows>4096 || rows>1048576-pos || start>=rows || (heads!=8 && heads!=16 && heads!=32) {
        return None;
    }
    let left=rows-start;
    let count=if left<256 {left} else {256};
    let end=pos+start+count;
    let keys=if end<2048 {end} else {2048};
    Some((count,end,(keys+63)/64))
}

/// A query has exactly one aligned window, including the partial tail.
/// All earlier queries see at most the key range of the final query.
pub proof fn query_window(pos:int,rows:int,query:int)
    requires 0<=pos, pos+rows<=1048576, rows<=4096, 0<=query<rows,
    ensures ({
        let start=(query/256)*256;
        let count=if rows-start<256 {rows-start} else {256int};
        let end=pos+start+count;
        let row=query%256;
        let keys=visible(pos+query+1);
        &&& 0<=query/256<16 && 0<=start<rows
        &&& 0<=row<count<=256 && start+row==query
        &&& end-count+row+1==pos+query+1<=end<=1048576
        &&& 1<=keys<=visible(end)<=2048
        &&& (keys-1)/8<(visible(end)+7)/8<=256
        &&& (keys-1)/64<(visible(end)+63)/64<=32
        &&& row*2048+keys<=256*2048
        &&& row*1048576+pos+query+1<=256*1048576
    }),
{}

/// Absolute FP16-cache addresses and compact score rows for DSA.
pub proof fn cache_index(capacity:int,pos:int,rows:int,q:int,key:int,lane:int)
    requires 4096<=capacity<=1048576,0<=pos,1<=rows<=256,pos+rows<=capacity,
        0<=q<rows,0<=key<=pos+q,0<=lane<128,
    ensures
        0<=key*128+lane<capacity*128<=134217728,
        0<=key*64+lane/2<capacity*64<=67108864,
        0<=q*capacity+key<256*capacity<=268435456,
        0<=key*128+lane<4294967296,
{
    vstd::arithmetic::mul::lemma_mul_inequality(q+1,256,capacity);
    assert((q+1)*capacity==q*capacity+capacity) by(nonlinear_arith);
}

/// Invert every flattened index. The product is bounded separately
/// for each concrete launch stride and scratch allocation.
proof fn flatten(row:int,rows:int,col:int,stride:int)
    requires 0<=row<rows, 0<=col<stride,
    ensures 0<=row*stride+col<rows*stride,
            (row*stride+col)/stride==row, (row*stride+col)%stride==col,
{
    assert(0<=row*stride+col<rows*stride) by (nonlinear_arith)
        requires 0<=row<rows, 0<=col<stride;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        row*stride+col,stride,row,col);
}

/// One quartet shares key data but produces four independent heads.
/// The query and final output are rebased to the start of the window.
pub proof fn quartet(start:int,count:int,row:int,heads:int,head:int,d:int)
    requires
        0<=start, start+count<=4096, 0<=row<count<=256,
        heads==8 || heads==16 || heads==32, 0<=head<heads, 0<=d<256,
    ensures ({
        let q=row*(heads/4)+head/4;
        let unit=q*4+head%4;
        let local=unit*256+d;
        let global=start*heads*256+local;
        &&& 0<=q<count*(heads/4)<=2048
        &&& q/(heads/4)==row && q%(heads/4)==head/4
        &&& unit==row*heads+head && unit/heads==row && unit%heads==head
        &&& local/256==unit && local%256==d
        &&& global==((start+row)*heads+head)*256+d
        &&& 0<=global<(start+count)*heads*256<=33554432
    }),
{
    let q=row*(heads/4)+head/4;
    let unit=q*4+head%4;
    flatten(row,count,head/4,heads/4);
    flatten(row,count,head,heads);
    if heads==8 {
        assert(q==row*2+head/4 && unit==row*8+head);
    } else if heads==16 {
        assert(q==row*4+head/4 && unit==row*16+head);
    } else {
        assert(q==row*8+head/4 && unit==row*32+head);
    }
    assert(unit==row*heads+head);
    assert(count*(heads/4)<=2048) by (nonlinear_arith)
        requires 0<count<=256, 0<heads/4<=8;
    let global=start*heads*256+(unit*256+d);
    assert(global==((start+row)*heads+head)*256+d) by (nonlinear_arith)
        requires global==start*heads*256+(unit*256+d),unit==row*heads+head;
    assert(0<=global<(start+count)*heads*256<=33554432) by (nonlinear_arith)
        requires 0<=start, 0<=row<count, start+count<=4096, 0<=head<heads<=32,
        0<=d<256, global==((start+row)*heads+head)*256+d;
}

/// Inverse of the physical launch coordinates. Both kernels flatten
/// (quartet, block) into a group. Score stores come from warp leaders
/// and value stores use every thread. Tail score lanes are predicated.
pub proof fn launch_inverse(groups:int,stride:int,group:int,tid:int)
    requires
        1<=groups<=2048, 1<=stride<=256, 0<=group<groups*stride, 0<=tid<256,
    ensures ({
        let q=group/stride;
        let block=group%stride;
        let key=block*8+tid/32;
        &&& 0<=q<groups && 0<=block<stride
        &&& q*stride+block==group
        &&& 0<=key<2048 && q*stride+key/8==group
        &&& tid%32==0 ==> (key%8)*32==tid
    }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(group,stride);
    let q=group/stride;
    let block=group%stride;
    assert(0<=q<groups) by (nonlinear_arith)
        requires group==stride*q+block, 0<=block<stride, 0<=group<groups*stride;
    assert(q*stride+block==group) by (nonlinear_arith) requires group==stride*q+block;
    let key=block*8+tid/32;
    assert(key/8==block && key%8==tid/32);
}

/// Each selected key has a score writer. The score address uniquely
/// recovers the quartet, the head in it, and the key ordinal.
pub proof fn score_owner(groups:int,q:int,slot:int,end:int,key:int)
    requires
        0<=q<groups<=2048, 0<=slot<4, 1<=end<=4096, 0<=key<visible(end),
    ensures ({
        let stride=(visible(end)+7)/8;
        let group=q*stride+key/8;
        let tid=(key%8)*32;
        let unit=q*4+slot;
        let word=unit*2048+key;
        &&& 0<=group<groups*stride<=524288
        &&& group/stride==q && 0<=tid<256 && tid%32==0
        &&& (group%stride)*8+tid/32==key
        &&& word==q*4*2048+key+slot*2048
        &&& 0<=word<groups*4*2048<=16777216
        &&& word/2048/4==q && word/2048%4==slot && word%2048==key
    }),
{
    let stride=(visible(end)+7)/8;
    flatten(q,groups,key/8,stride);
    assert(groups*stride<=524288) by (nonlinear_arith)
        requires 1<=groups<=2048, 1<=stride<=256;
}

/// A single chunk writes directly to the output. Multiple chunks
/// produce a dense temporary consumed at the same address by gather.
pub proof fn value_owner(groups:int,q:int,slot:int,parts:int,chunk:int,tid:int)
    requires 0<=q<groups<=2048, 0<=slot<4, 0<=chunk<parts<=32, 0<=tid<256,
    ensures ({
        let group=q*parts+chunk;
        let unit=q*4+slot;
        let word=(unit*parts+chunk)*256+tid;
        &&& 0<=group<groups*parts<=65536
        &&& group/parts==q && group%parts==chunk
        &&& 0<=word<groups*4*parts*256<=67108864
        &&& word==(q*4*parts+chunk)*256+tid+slot*parts*256
        &&& word/256/parts/4==q && word/256/parts%4==slot
        &&& word/256%parts==chunk && word%256==tid
        &&& parts==1 ==> word==unit*256+tid && word<2097152
    }),
{
    flatten(q,groups,chunk,parts);
    flatten(q*4+slot,groups*4,chunk,parts);
    assert(((q*4+slot)*parts+chunk)*256+tid==
        (q*4*parts+chunk)*256+tid+slot*parts*256) by (nonlinear_arith);
    assert(groups*parts<=65536 && groups*4*parts*256<=67108864) by (nonlinear_arith)
        requires 1<=groups<=2048, 1<=parts<=32;
}

/// Four disjoint 64-weight slices and one shared key slice. A value
/// loop iteration runs only for a key loaded before the barrier. Empty
/// chunks in an early causal row need no shared reads.
pub proof fn value_shared(q:int,slot:int,keys:int,chunk:int,i:int)
    requires 0<=q<2048, 0<=slot<4, 1<=keys<=2048, 0<=chunk<32,
        0<=i<64, chunk*64+i<keys,
    ensures ({
        let key=chunk*64+i;
        let weight=slot*64+i;
        let source=q*4*2048+key+slot*2048;
        &&& key/64==chunk && key%64==i && chunk<(keys+63)/64
        &&& 0<=weight<256<=256+i<320
        &&& weight/64==slot && weight%64==i
        &&& 0<=source<16777216
        &&& source/2048==q*4+slot && source%2048==key
    }),
{}

/// Groups of attn_score_eight (eight warps, each eight heads by 64 keys)
/// and attn_value_sixteen (one 64-key chunk of sixteen heads).
#[allow(clippy::manual_div_ceil)]
#[allow(dead_code)]
pub fn wide_grid(count:u32,heads:u32,end:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (1<=count<=256 && (heads==16 || heads==32) && 1<=end<=1048576),
        out.is_some() ==> {
            let (score,value)=out.unwrap();
            let chunks=(visible(end as int)+63)/64;
            &&& value==count*(heads/16)*chunks && 1<=value<=16384
            &&& score==(value*2+7)/8 && 1<=score<=4096
        },
{
    if count==0 || count>256 || (heads!=16 && heads!=32) || end==0 || end>1048576 {
        return None;
    }
    let keys=if end<2048 {end} else {2048};
    let chunks=(keys+63)/64;
    let sets=heads/16;
    assert(1<=chunks<=32 && 1<=sets<=2);
    assert(1<=count*sets<=512) by (nonlinear_arith) requires 1<=count<=256, 1<=sets<=2;
    let rows=count*sets;
    assert(1<=rows*chunks<=16384) by (nonlinear_arith) requires 1<=rows<=512, 1<=chunks<=32;
    let value=rows*chunks;
    Some(((value*2+7)/8,value))
}

/// Each score has one writer, the lane of this head in the warp that holds
/// its eight heads and its 64 keys. Warps past the last row stay idle.
pub proof fn wide_score_owner(count:int,heads:int,chunks:int,row:int,head:int,key:int)
    requires 1<=count<=256, heads==16 || heads==32, 0<=row<count, 0<=head<heads,
        1<=chunks<=32, 0<=key<chunks*64,
    ensures ({
        let sets=count*(heads/8);
        let set=row*(heads/8)+head/8;
        let warp=set*chunks+key/64;
        &&& warp/chunks==set && warp%chunks==key/64
        &&& set*8/heads==row && set*8+head%8==row*heads+head
        &&& 0<=warp<sets*chunks && warp/8<(sets*chunks+7)/8
    }),
{
    let sets=count*(heads/8);
    let set=row*(heads/8)+head/8;
    flatten(row,count,head/8,heads/8);
    flatten(set,sets,key/64,chunks);
    if heads==16 {
        assert(set==row*2+head/8 && row*heads==row*16);
    } else {
        assert(set==row*4+head/8 && row*heads==row*32);
    }
    assert(set*8+head%8==row*heads+head);
}

/// Groups of apple_find. Each of the eight 32-thread units of a group scores
/// 16 index heads, which are `most` rows, against 64 keys.
#[allow(clippy::manual_div_ceil)]
#[allow(dead_code)]
pub fn find_grid(count:u32,heads:u32,end:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (1<=count<=256 && (heads==4 || heads==8) && 1<=end<=1048576),
        out.is_some() ==> {
            let most=16int/(heads as int);
            &&& out.unwrap()==(count+most-1)/most*((end+511)/512)
            &&& 1<=out.unwrap()<=262144
        },
{
    if count==0 || count>256 || (heads!=4 && heads!=8) || end==0 || end>1048576 {
        return None;
    }
    let most=if heads==4 {4} else {2};
    let sets=(count+most-1)/most;
    let spans=(end+511)/512;
    assert(1<=sets<=128 && 1<=spans<=2048);
    assert(1<=sets*spans<=262144) by (nonlinear_arith) requires 1<=sets<=128, 1<=spans<=2048;
    Some(sets*spans)
}

/// Each score of apple_find has one writer: the group of its rows and of its
/// 512 keys, the unit of its 64 keys and one thread for each of 8 keys.
pub proof fn find_owner(count:int,most:int,end:int,row:int,key:int)
    requires 1<=count<=256, most==4 || most==2, 1<=end<=1048576,
        0<=row<count, 0<=key<end,
    ensures ({
        let sets=(count+most-1)/most;
        let group=key/512*sets+row/most;
        let unit=key%512/64;
        &&& group%sets==row/most && group/sets==key/512
        &&& 0<=group<sets*((end+511)/512)
        &&& 0<=unit<8 && (key/512*8+unit)*64+key%64==key
        &&& row/most*most+row%most==row && row%most<most
    }),
{
    let sets=(count+most-1)/most;
    let set=row/most;
    let span=key/512;
    let spans=(end+511)/512;
    assert(0<=set<sets && 0<=span<spans);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        span*sets+set,sets,span,set);
    assert(0<=span*sets+set<sets*spans) by (nonlinear_arith)
        requires 0<=set<sets, 0<=span<spans;
}

/// Sixteen weights of a key lie side by side and fill the shared memory.
pub proof fn wide_value_shared(i:int,head:int)
    requires 0<=i<64, 0<=head<16,
    ensures ({
        let word=i*16+head;
        let at=head*64+i;
        &&& 0<=word<1024 && word/16==i && word%16==head
        &&& 0<=at<1024 && at/64==head && at%64==i
    }),
{}

/// Prompt recurrence uses one 32-lane warp per 128-word vector.
/// Eight warps in each workgroup cover one query and three keys per
/// head with no partial workgroup for either supported model, or for
/// one of two cards that hold half of the Nano heads each.
pub proof fn rnn_grid(rows:int,heads:int)
    requires 1<=rows<=4096, heads==12 || heads==24 || heads==40,
    ensures
        1<=rows*heads/2<=81920,
        (rows*heads/2)*8==rows*(4*heads),
        (rows*heads/2)*256<=20971520,
        rows*(heads*704)<=115343360,
{
    if heads==12 {
        assert(rows*heads/2==rows*6);
    } else if heads==24 {
        assert(rows*heads/2==rows*12);
    } else {
        assert(rows*heads/2==rows*20);
    }
    assert((rows*heads/2)*8==rows*(4*heads)) by (nonlinear_arith)
        requires (rows*heads/2)*2==rows*heads;
    assert(rows*(heads*704)<=115343360) by (nonlinear_arith)
        requires 1<=rows<=4096, 1<=heads<=40;
}

/// Flatten the consumer's (row, query/key bank, head, coordinate)
/// and recover the unique normalization writer. A 704-word-per-head
/// row has a 512-word-per-head prefix followed by three value banks.
pub proof fn rnn_prepare_owner(rows:int,heads:int,row:int,bank:int,head:int,d:int)
    requires
        0<=row<rows<=4096, heads==12 || heads==24 || heads==40,
        0<=bank<4, 0<=head<heads, 0<=d<128,
    ensures ({
        let local=bank*heads+head;
        let vector=row*(4*heads)+local;
        let group=vector/8;
        let tid=vector%8*32+d%32;
        let reg=d/32;
        let stride=heads*704;
        let word=row*stride+local*128+d;
        &&& 0<=group<rows*heads/2 && 0<=tid<256 && 0<=reg<4
        &&& group*8+tid/32==vector && tid%32+32*reg==d
        &&& vector/(4*heads)==row && vector%(4*heads)==local
        &&& 0<=word<rows*stride<=115343360
        &&& word/stride==row && word%stride<heads*512
        &&& word%stride/128==local && word%stride%128==d
        &&& local/heads==bank && local%heads==head
    }),
{
    rnn_grid(rows,heads);
    let local=bank*heads+head;
    flatten(bank,4,head,heads);
    flatten(row,rows,local,4*heads);
    flatten(row,rows,local*128+d,heads*704);
}

/// Every dispatched thread/register reconstructs a live source. The
/// value suffix used by rnn_update begins strictly after these words.
pub proof fn rnn_prepare_inverse(rows:int,heads:int,group:int,tid:int,reg:int)
    requires 1<=rows<=4096, heads==12 || heads==24 || heads==40,
        0<=group<rows*heads/2, 0<=tid<256, 0<=reg<4,
    ensures ({
        let vector=group*8+tid/32;
        let row=vector/(4*heads);
        let local=vector%(4*heads);
        let d=tid%32+32*reg;
        &&& 0<=row<rows && 0<=local<4*heads && 0<=d<128
        &&& row*(4*heads)+local==vector
        &&& 0<=local/heads<4 && 0<=local%heads<heads
        &&& local/heads*heads+local%heads==local
        &&& vector/8==group && vector%8*32+d%32==tid && d/32==reg
    }),
{
    rnn_grid(rows,heads);
    let vector=group*8+tid/32;
    let row=vector/(4*heads);
    let local=vector%(4*heads);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(vector,4*heads);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(local,heads);
    assert(row*(4*heads)==(4*heads)*row) by (nonlinear_arith);
    assert(row*(4*heads)+local==vector);
    assert(0<=row<rows) by (nonlinear_arith)
        requires 0<=vector<rows*(4*heads), vector==(4*heads)*row+local, 0<=local<4*heads;
    let bank=local/heads;
    assert(bank*heads==heads*bank) by (nonlinear_arith);
    assert(bank*heads+local%heads==local);
    assert(0<=bank<4) by (nonlinear_arith)
        requires 0<=local<4*heads, local==heads*bank+local%heads, 0<=local%heads<heads;
}

pub proof fn rnn_value_suffix(rows:int,heads:int,row:int,step:int,unit:int)
    requires 0<=row<rows<=4096, heads==12 || heads==24 || heads==40,
        0<=step<3, 0<=unit<heads*64,
    ensures ({
        let stride=heads*704;
        let word=row*stride+4*(heads*128)+step*(heads*64)+unit;
        &&& 0<=word<rows*stride
        &&& word/stride==row && heads*512<=word%stride<stride
    }),
{
    flatten(step,3,unit,heads*64);
    flatten(row,rows,4*(heads*128)+step*(heads*64)+unit,heads*704);
}

/// rnn_update_eight runs heads*4 groups of two warps. Every state row and
/// element has one owner: eight rows a warp, 32 lanes by four registers.
pub proof fn rnn_eight_owner(heads:int,head:int,value:int,d:int)
    requires heads==24 || heads==40, 0<=head<heads, 0<=value<64, 0<=d<128,
    ensures ({
        let unit=head*64+value;
        let warp=unit/8;
        let word=warp*1024+(unit%8)*128+(d/32)*32+d%32;
        &&& 0<=warp/2<heads*4 && warp/8==head && warp*8+unit%8==unit
        &&& 0<=d/32<4 && word==unit*128+d && word<heads*64*128
    }),
{
}

}
