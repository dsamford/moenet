//! Shared arithmetic for negotiated prompt windows and native frame joining.
//! The reader separately checks sequence, request, phase and control boundaries.
use vstd::prelude::*;

verus! {

pub open spec fn supported_tile(r: u32) -> bool {
    r == 16 || r == 32 || r == 64 || r == 128 || r == 256 || r == 512 || r == 1024
}

/// Largest named tile that fits both the worker's requested width and
/// the expanded host queue. A one-frame queue does not require lookahead.
pub fn remote_ceiling(requested: u32, host_rows: u32) -> (out: Option<u32>)
    ensures
        out.is_some() == (supported_tile(requested) && 16 <= host_rows <= 2048 && host_rows % 8 == 0),
        out.is_some() ==> ({
            let n = out.unwrap();
            &&& supported_tile(n)
            &&& n <= requested && n <= host_rows
            &&& n == 16 || 2 * n <= host_rows
            &&& n == requested || 4 * n > host_rows
        }),
{
    if requested != 16 && requested != 32 && requested != 64 && requested != 128
        && requested != 256 && requested != 512 && requested != 1024 {
        return None;
    }
    if host_rows < 16 || host_rows > 2048 || host_rows % 8 != 0 { return None; }
    let mut n = requested;
    while n > 16 && 2 * n > host_rows
        invariant
            supported_tile(n),
            n <= requested,
            n == requested || 4 * n > host_rows,
        decreases n,
    {
        n /= 2;
    }
    Some(n)
}

/// Credits belong to one prompt and one worker. An unacknowledged
/// worker, an eight-row frame or a short tail requires an empty queue.
pub struct Credits {
    pub sent:u32,
    pub retired:u32,
    pub limit:u32,
}

impl Credits {
    pub open spec fn valid(self)->bool {
        &&& 1<=self.limit<=128
        &&& self.retired<=self.sent<=self.retired+self.limit
    }

    pub fn open(depth:u32, joined:bool)->(c:Self)
        requires 1<=depth<=128,
        ensures c.valid(), c.sent==0, c.retired==0, c.limit==if joined {depth as int} else {1},
    {
        Self{sent:0,retired:0,limit:if joined {depth} else {1}}
    }

    pub fn submit(&mut self, full:bool)->(ok:bool)
        requires old(self).valid(),
        ensures
            final(self).valid(), final(self).limit==old(self).limit,
            final(self).retired==old(self).retired,
            ok == (old(self).sent<u32::MAX && old(self).sent-old(self).retired<old(self).limit
                && (full || old(self).sent==old(self).retired)),
            !ok ==> *final(self)==*old(self),
            ok ==> final(self).sent==old(self).sent+1,
            ok && (!full || old(self).limit==1) ==> final(self).sent==final(self).retired+1,
    {
        if self.sent==u32::MAX || self.sent-self.retired>=self.limit
            || (!full && self.sent!=self.retired) { return false; }
        self.sent+=1;
        true
    }

    pub fn collect(&mut self, ordinal:u32)->(ok:bool)
        requires old(self).valid(),
        ensures
            final(self).valid(), final(self).limit==old(self).limit,
            final(self).sent==old(self).sent,
            ok == (ordinal==old(self).retired && ordinal<old(self).sent),
            !ok ==> *final(self)==*old(self),
            ok ==> final(self).retired==ordinal+1,
    {
        if ordinal!=self.retired || ordinal>=self.sent {return false;}
        self.retired+=1;
        true
    }
}

/// One host reservation covers eight rows replicated over all live queues.
/// Only complete reservations may be offered. ceil_mib is per process.
pub fn host_rows(available:u64, ceil_mib:u32, price:u64) -> (out:Option<u32>)
    ensures
        out.is_some() == (1<=ceil_mib<=4096 && price>0),
        out.is_some() ==> ({
            let rows = out.unwrap() as int;
            let bytes = (rows/8)*price;
            &&& rows<=2048 && rows%8==0
            &&& bytes*16<=available && bytes<=ceil_mib*1048576
            &&& rows==2048 || (bytes+price)*16>available || bytes+price>ceil_mib*1048576
        }),
{
    if ceil_mib==0 || ceil_mib>4096 || price==0 {return None;}
    let ceiling=(ceil_mib as u64)*1048576;
    let budget=if available/16<ceiling {available/16} else {ceiling};
    let units=budget/price;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(budget as int,price as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(budget as int,price as int);
        assert(units*price==price*units) by(nonlinear_arith);
        if units>=256 {
            vstd::arithmetic::mul::lemma_mul_inequality(256,units as int,price as int);
        }
    }
    if units>=256 {Some(2048)} else {Some((units as u32)*8)}
}

/// Narrow the current frame count by a row offer. A zero depth is a
/// valid memory report, but cannot be admitted as a working session.
#[allow(clippy::manual_is_multiple_of)]
pub fn narrow(rows:u32, depth:u32, offered:u32) -> (out:Option<u32>)
    ensures
        out.is_some()==((rows==8 || rows==16) && depth<=128 && offered<=2048 && offered%8==0),
        out.is_some() ==> ({
            let d=out.unwrap();
            &&& d<=depth && d*rows<=offered
            &&& d==depth || (d+1)*rows>offered
        }),
{
    if (rows!=8 && rows!=16) || depth>128 || offered>2048 || offered%8!=0 {return None;}
    let n=if rows==8 {offered/8} else {offered/16};
    Some(if n<depth {n} else {depth})
}

/// The half-window limit leaves room for a second batch to arrive.
/// The worker still checks measured native device allocation at admission.
#[allow(clippy::manual_range_contains)]
pub fn fits_join(depth:u32, width:u32, row_bytes:u64, spare:u64) -> (ok:bool)
    ensures
        ok == (1<=depth<=128 && 32<=width<=1024 && 2*width<=depth*16
            && 1<=row_bytes<=u32::MAX && 268435456+28*row_bytes*width<=spare),
{
    if depth==0 || depth>128 || width<32 || width>1024 || 2*width>depth*16
        || row_bytes==0 || row_bytes>u32::MAX as u64 {return false;}
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(28*row_bytes,28*(u32::MAX as int),width as int,1024);
    }
    268435456+28*row_bytes*(width as u64)<=spare
}

/// Descend in powers of two. Whenever the chosen tier falls short of the
/// requested ceiling and of 1,024, the next larger tier is unaffordable.
pub fn select_join(depth:u32, row_bytes:u64, spare:u64, ceiling:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (ceiling==16 || ceiling==32 || ceiling==64 || ceiling==128
            || ceiling==256 || ceiling==512 || ceiling==1024 || ceiling==2048 || ceiling==4096),
        out.is_some() ==> ({
            let w=out.unwrap() as int;
            &&& w<=ceiling
            &&& w==16 || w==32 || w==64 || w==128 || w==256 || w==512 || w==1024
            &&& w>16 ==> (1<=depth<=128 && 2*w<=depth*16 && 1<=row_bytes<=u32::MAX
                && 268435456+28*row_bytes*w<=spare)
            &&& w<ceiling && w<1024 && 1<=depth<=128 && 1<=row_bytes<=u32::MAX ==>
                (4*w>depth*16 || 268435456+28*row_bytes*(2*w)>spare)
        }),
{
    if ceiling!=16 && ceiling!=32 && ceiling!=64 && ceiling!=128 && ceiling!=256
        && ceiling!=512 && ceiling!=1024 && ceiling!=2048 && ceiling!=4096 {return None;}
    let mut width=if ceiling>1024 {1024} else {ceiling};
    while width>16
        invariant
            ceiling==16 || ceiling==32 || ceiling==64 || ceiling==128 || ceiling==256
                || ceiling==512 || ceiling==1024 || ceiling==2048 || ceiling==4096,
            width<=ceiling,
            width==16 || width==32 || width==64 || width==128 || width==256 || width==512 || width==1024,
            width<ceiling && width<1024 && 1<=depth<=128 && 1<=row_bytes<=u32::MAX ==>
                (4*width>depth*16 || 268435456+28*row_bytes*(2*width)>spare),
        decreases width,
    {
        if fits_join(depth,width,row_bytes,spare) {return Some(width);}
        width/=2;
    }
    Some(width)
}

/// Full, consecutive 16-row prompt frames only. Guard subtraction before
/// computing positions, including for untrusted u32 header values.
#[allow(clippy::manual_is_multiple_of,clippy::manual_range_contains)]
pub fn can_append(start:u32, current_rows:u32, next_pos:u32, next_rows:u32, limit:u32, capacity:u32)
    -> (ok:bool)
    ensures
        ok == (16<=current_rows && current_rows%16==0 && next_rows==16
            && current_rows+next_rows<=limit<=1024
            && start+current_rows==next_pos && next_pos+next_rows<=capacity<=1048576),
        ok ==> (current_rows+next_rows)%16==0 && start+current_rows+next_rows<=capacity,
{
    current_rows>=16 && current_rows%16==0 && next_rows==16
        && limit<=1024 && current_rows<limit && current_rows+16<=limit
        && capacity<=1048576 && next_pos<=capacity && capacity-next_pos>=16
        && start<=next_pos && next_pos-start==current_rows
}

/// Valid output is a sequence of whole frames, of which only the last one can
/// be short, also as the only one. Return half-open word indices.
#[allow(clippy::manual_is_multiple_of)]
pub fn reply_span(total_rows:u32, offset_rows:u32, rows:u32, stride:u32)
    -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (1<=stride<=1048576 && 1<=rows<=16 && offset_rows+rows<=total_rows<=1024
            && offset_rows%16==0 && (rows==16 || offset_rows+rows==total_rows)),
        out.is_some() ==> ({
            let (lo,hi)=out.unwrap();
            &&& lo==offset_rows*stride && hi==(offset_rows+rows)*stride
            &&& lo<hi<=total_rows*stride<=u32::MAX
            &&& hi-lo==rows*stride
        }),
{
    if stride==0 || stride>1048576 || rows==0 || rows>16 || total_rows>1024 || offset_rows>total_rows
        || offset_rows+rows>total_rows {return None;}
    if offset_rows%16!=0 || (rows!=16 && offset_rows+rows!=total_rows) {return None;}
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(total_rows as int,1024,stride as int,1048576);
        vstd::arithmetic::mul::lemma_mul_inequality(offset_rows+rows,total_rows as int,stride as int);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(rows as int,stride as int);
        assert((offset_rows+rows)*stride==offset_rows*stride+rows*stride) by(nonlinear_arith);
    }
    Some((offset_rows*stride,(offset_rows+rows)*stride))
}

/// Every word in a joined reply has exactly one original frame and
/// offset. The image of the final frame ends at the allocation boundary.
pub proof fn partition(frames:int, stride:int, word:int, other:int)
    requires 1<=frames<=64, 1<=stride<=1048576, 0<=word<frames*(16*stride),
    ensures ({
        let size=16*stride;
        let frame=word/size;
        &&& 0<=frame<frames
        &&& frame*size<=word<(frame+1)*size
        &&& other*size<=word<(other+1)*size ==> other==frame
    }),
{
    let size=16*stride;
    let frame=word/size;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(word,size);
    vstd::arithmetic::div_mod::lemma_mod_bound(word,size);
    assert(frame*size==size*frame && (frame+1)*size==frame*size+size) by(nonlinear_arith);
    if frame>=frames {
        vstd::arithmetic::mul::lemma_mul_inequality(frames,frame,size);
    }
    if other<frame {
        vstd::arithmetic::mul::lemma_mul_inequality(other+1,frame,size);
    } else if other>frame {
        vstd::arithmetic::mul::lemma_mul_inequality(frame+1,other,size);
    }
}


/// A same-host slot contains the full original MSG header and a binary32
/// payload. It belongs to the producer until the request notification and
/// returns to it only after the reply has been consumed.
pub fn slot_span(seq:u32, depth:u32, width:u32) -> (span:Option<(u32,u32)>)
    ensures
        span.is_some() == (seq>0 && 1<=depth<=128 && 16<=width<=2097152),
        span.is_some() ==> ({
            let (start,end)=span.unwrap();
            &&& start==((seq-1)%(depth as int))*width
            &&& end==start+width
            &&& end<=depth*width<=268435456
        }),
{
    if seq==0 || depth==0 || depth>128 || width<16 || width>2097152 {return None;}
    let id=(seq-1)%depth;
    proof {
        vstd::arithmetic::div_mod::lemma_mod_bound(seq-1,depth as int);
        vstd::arithmetic::mul::lemma_mul_inequality(id+1,depth as int,width as int);
        vstd::arithmetic::mul::lemma_mul_upper_bound(depth as int,128,width as int,2097152);
        assert((id+1)*width==id*width+width) by(nonlinear_arith);
    }
    let start=id*width;
    Some((start,start+width))
}

/// Two outstanding ordinals within one credit window cannot overlap.
/// The caller separately checks contiguous sequence and ordered retirement.
pub proof fn distinct_slots(a:int,b:int,d:int,w:int)
    requires 0<=a<b<a+d, d>=1, w>=16,
    ensures (a%d)*w+w<=(b%d)*w || (b%d)*w+w<=(a%d)*w,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a,d);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b,d);
    if a%d==b%d {
        if b/d<=a/d {
            vstd::arithmetic::mul::lemma_mul_inequality(b/d,a/d,d);
        } else {
            vstd::arithmetic::mul::lemma_mul_inequality(a/d+1,b/d,d);
        }
        assert(false) by(nonlinear_arith)
            requires a==d*(a/d)+a%d, b==d*(b/d)+b%d, a%d==b%d, a<b<a+d,
                (b/d)*d<=(a/d)*d || (a/d+1)*d<=(b/d)*d;
    }
    let i=a%d;
    let j=b%d;
    if i<j {
        vstd::arithmetic::mul::lemma_mul_inequality(i+1,j,w);
        assert((i+1)*w==i*w+w) by(nonlinear_arith);
    } else {
        vstd::arithmetic::mul::lemma_mul_inequality(j+1,i,w);
        assert((j+1)*w==j*w+w) by(nonlinear_arith);
    }
}

/// Width is resident local computation only. Zero request means omitted.
/// Even a trusted launcher cannot overrun the negotiated frame window.
#[allow(clippy::manual_range_contains)]
pub fn coordinator(nano:bool, frame:u32, depth:u32, request:u32) -> (result:Option<u32>)
    ensures
        result.is_some() == (1<=depth<=128 && (frame==8 || frame==16) &&
            (request==0 || (nano && frame==16 && (request==64 || request==128 || request==256) && request<=depth*16))),
        result.is_some() ==> result.unwrap()==(if request==0 {frame} else {request}),
        result.is_some() ==> result.unwrap()<=frame*depth,
{
    if depth==0 || depth>128 || (frame!=8 && frame!=16) {return None;}
    if request==0 {return Some(frame);}
    if !nano || frame!=16 || (request!=64 && request!=128 && request!=256) || request>16*depth {return None;}
    Some(request)
}

/// The next network interval starts at the current cursor. Every nonfinal
/// frame is exactly the advertised width. The final one ends at the batch
/// boundary and the whole interval fits in MSG2's supported context.
#[allow(clippy::manual_range_contains)]
pub fn frame_step(pos:u32,end:u32,frame:u32) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == ((frame==8 || frame==16) && pos<end<=1048576 && end<=pos+256),
        out.is_some() ==> ({
            let (n,next)=out.unwrap();
            &&& 1<=n<=frame
            &&& pos<next==pos+n<=end
            &&& n<frame ==> next==end
            &&& next<end ==> n==frame
            &&& end-pos<=frame ==> next==end
        }),
{
    if (frame!=16 && frame!=8) || pos>=end || end>1048576 || end-pos>256 {return None;}
    let n=if end-pos<frame {end-pos} else {frame};
    Some((n,pos+n))
}

/// Frame indices partition the local batch, including a partial final frame.
pub proof fn frame_partition(rows:int,word:int)
    requires 1<=rows<=256, 0<=word<rows,
    ensures ({
        let count=(rows+15)/16;
        let part=word/16;
        let start=part*16;
        let end=if start+16<=rows {start+16} else {rows};
        &&& 1<=count<=16
        &&& 0<=part<count
        &&& start<=word<end<=rows
        &&& part==count-1 ==> end==rows
        &&& part<count-1 ==> end==start+16
    }),
{}
}
