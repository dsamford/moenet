//! Verified integer portion of the GGML Q8_0 dot. The first two bytes
//! encode a half scale. Its conversion and the scaled sum are outside this proof.
use vstd::prelude::*;

verus! {

// A single reader can prepare the next pair while a previous one is in
// use. Account for both pairs before committing any checkpoint payload.
pub fn streamed_cost(resident:u64, pair:u64, prefetch:bool) -> (bytes:Option<u64>)
    ensures
        bytes.is_some() == (resident + pair + (if prefetch {pair as int} else {0int}) <= u64::MAX),
        bytes.is_some() ==> bytes.unwrap() == resident + pair + (if prefetch {pair as int} else {0int}),
{
    if pair > u64::MAX - resident { return None; }
    let one=resident+pair;
    if !prefetch { return Some(one); }
    if pair > u64::MAX - one { return None; }
    Some(one+pair)
}

// GGML encodes the first seven IQ2 signs explicitly. The high bit
// completes even parity without changing any explicit bit.
#[inline(always)]
pub fn iq2_signs(low:u8)->(mask:u8)
    ensures
        mask & 127u8 == low & 127u8,
        (mask ^ (mask>>1) ^ (mask>>2) ^ (mask>>3) ^ (mask>>4) ^
           (mask>>5) ^ (mask>>6) ^ (mask>>7)) & 1u8 == 0u8,
{
    let n=low & 127u8;
    let x=n^(n>>4);
    let y=x^(x>>2);
    let m=n|(((y^(y>>1))&1u8)<<7);
    assert((m & 127u8) == (low & 127u8) &&
        ((m ^ (m>>1) ^ (m>>2) ^ (m>>3) ^ (m>>4) ^
           (m>>5) ^ (m>>6) ^ (m>>7)) & 1u8) == 0u8) by (bit_vector)
        requires n == (low & 127u8), x==(n^(n>>4)), y==(x^(x>>2)),
            m==(n|(((y^(y>>1))&1u8)<<7));
    m
}

pub open spec fn prefix16(x:Seq<i8>,n:nat)->int
    recommends n<=x.len(),
    decreases n,
{
    if n==0 {0} else {prefix16(x,(n-1) as nat)+x[n-1]}
}

#[inline(always)]
pub fn group_sum(x:&[i8;16])->(s:i16)
    ensures s == prefix16(x@,16), -2048<=s<=2032,
{
    let mut total=0i16;
    let mut i=0usize;
    while i<16
        invariant i<=16, -(128*(i as int)) <= total <= 127*i, total==prefix16(x@,i as nat),
        decreases 16-i,
    {
        assert(prefix16(x@,(i+1) as nat)==total+x@[i as int]);
        total=total.wrapping_add(x[i] as i16);
        i+=1;
    }
    total
}

// A borrowed expert bank is read using a checked absolute seek and length.
// No unchecked arithmetic with multigigabyte offsets at the IO boundary.
pub fn matrix_span(base:u64, stride:u64, count:u32, slot:u32, file_len:u64)
    -> (r:Option<(u64,u64)>)
    ensures
        r.is_some() == (stride > 0 && slot < count && base + stride * count <= file_len),
        r.is_some() ==> {
            &&& r.unwrap().0 == base + slot * stride
            &&& r.unwrap().1 == stride
            &&& r.unwrap().0 + stride <= file_len
        },
{
    if stride == 0 || slot >= count || base > file_len {return None;}
    assert(stride*count <= u128::MAX) by (nonlinear_arith)
        requires 0<=stride<=u64::MAX, 0<=count<=u32::MAX;
    if (stride as u128)*(count as u128) > (file_len-base) as u128 {return None}
    assert(slot*stride+stride <= count*stride) by (nonlinear_arith)
        requires 0 <= slot < count, stride>0;
    Some((base+(slot as u64)*stride,stride))
}

// Two disjoint fields encode one signed K-quant value with zero point 32.
#[inline(always)]
pub fn q6(low:u8, high:u8) -> (v:i8)
    ensures
        -32 <= v <= 31,
        v + 32 == (low & 15u8) as int + 16 * ((high & 3u8) as int),
{
    let code=(low & 15u8) | ((high & 3u8) << 4);
    assert(code <= 63 && code as u16 == ((low & 15u8) as u16)
        + 16u16 * ((high & 3u8) as u16)) by (bit_vector)
        requires code == (low & 15u8) | ((high & 3u8) << 4);
    (code as i8) - 32
}

pub open spec fn signed(x:u8) -> int {
    if x < 128 { x as int } else { x as int - 256 }
}

// Q8 SIMD sign transfer. The unsigned magnitude of -128 is representable.
// An activation of -128 must take the widened path before sign transfer.
// These are arithmetic contracts on decoded lanes, independent of intrinsics.
pub open spec fn magnitude(w:i8) -> int {
    if w < 0 { -(w as int) } else { w as int }
}

pub open spec fn transfer(w:i8, x:i8) -> int {
    if w < 0 { -(x as int) } else if w == 0 { 0 } else { x as int }
}

pub proof fn q8_sign_transfer(w:i8, x:i8)
    requires -127 <= x,
    ensures
        0 <= magnitude(w) <= 128,
        -127 <= transfer(w,x) <= 127,
        magnitude(w) * transfer(w,x) == w * x,
        -16256 <= w * x <= 16256,
{
    if w < 0 {
        assert((-(w as int)) * (-(x as int)) == w * x) by (nonlinear_arith);
    } else if w == 0 {
        assert(w * x == 0) by (nonlinear_arith) requires w == 0;
    } else {
        assert(transfer(w, x) == x);
    }
    assert(-16256 <= w * x <= 16256) by (nonlinear_arith)
        requires -128 <= w <= 127, -127 <= x <= 127;
}

pub open spec fn q8_pair(w:i8, x:i8, v:i8, y:i8) -> int {
    magnitude(w) * transfer(w,x) + magnitude(v) * transfer(v,y)
}

// Neither signed 16-bit pair saturates, and adding the pair results in
// a widened 32-bit lane preserves the four original signed products.
pub proof fn q8_packed_lane(a:i8, b:i8, c:i8, d:i8, x:i8, y:i8, z:i8, t:i8)
    requires -127 <= x, -127 <= y, -127 <= z, -127 <= t,
    ensures
        -32512 <= q8_pair(a,x,b,y) <= 32512,
        -32512 <= q8_pair(c,z,d,t) <= 32512,
        -65024 <= q8_pair(a,x,b,y) + q8_pair(c,z,d,t) <= 65024,
        q8_pair(a,x,b,y) + q8_pair(c,z,d,t) == a*x + b*y + c*z + d*t,
{
    q8_sign_transfer(a,x);
    q8_sign_transfer(b,y);
    q8_sign_transfer(c,z);
    q8_sign_transfer(d,t);
}

pub open spec fn dot_prefix(q:Seq<u8>, x:Seq<i8>, n:nat) -> int
    recommends n <= x.len(), n+2 <= q.len(),
    decreases n,
{
    if n == 0 { 0 }
    else { dot_prefix(q,x,(n-1) as nat) + signed(q[n as int+1]) * x[n-1] }
}

// Bounds establish that wrapping_add is exact for every partial sum.
// The explicit intrinsic permits vector reduction in checked release builds.
// The caller reads the scale before the fixed-size integer reduction.
#[inline(always)]
pub fn q8_dot(q:&[u8;34],x:&[i8;32]) -> (out:i32)
    ensures out == dot_prefix(q@,x@,32), -524288 <= out <= 524288,
{
    let mut sum=0i32;
    let mut i=0usize;
    while i<32
        invariant
            i <= 32,
            -(16384 * (i as int)) <= sum <= 16384 * i,
            sum == dot_prefix(q@,x@,i as nat),
        decreases 32-i,
    {
        let byte=q[i+2];
        let v=byte as i8;
        let a=x[i];
        assert((byte as i8) as i16 == (if byte < 128 {byte as i16}
                 else {((byte as i16)-256) as i16})) by (bit_vector);
        assert(v == signed(q@[i+2]));
        assert(-16384 <= (a as int)*(v as int) <= 16384) by (nonlinear_arith)
            requires -128 <= a <= 127, -128 <= v <= 127;
        let product=(a as i32)*(v as i32);
        assert(product == signed(q@[i+2])*x@[i as int]);
        reveal_with_fuel(dot_prefix, 2);
        assert(dot_prefix(q@,x@,(i+1) as nat) == sum + product);
        sum=sum.wrapping_add(product);
        i+=1;
    }
    sum
}

} // verus!
