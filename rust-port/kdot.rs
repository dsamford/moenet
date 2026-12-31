//! Exact integer lanes of GGML K and IQ superblocks times Q8_K.
//! Applies even to arbitrary signed bytes, including -128 in all three arrays.
//! The model uses full signed-byte scales without quantizer-specific bounds.
use vstd::prelude::*;

verus! {

// Model iq2::pair_dots on already decoded inputs. Each call consumes 32
// codes, widens operands before forming 16 pair sums and scales the two
// halves independently. The i32 scales passed by IQ and K must fit i8.
// This proof assumes that widening, dot and lane order. It does not verify
// the SIMD library, unpacking, Q6_K correction or floating-point reduction.
pub open spec fn packed_pair(c:Seq<i8>, a:Seq<i8>, s:Seq<i8>, p:int, n:nat) -> int
    recommends c.len()==256, a.len()==256, s.len()==16, 0<=p<16, n<=8,
    decreases n,
{
    if n==0 {0} else {
        let i=32*(n-1)+2*p;
        packed_pair(c,a,s,p,(n-1) as nat)
            + s[2*(n-1)+p/8]*(c[i]*a[i]+c[i+1]*a[i+1])
    }
}

// Independent scalar specification: form each four-product contribution
// before scaling it, then accumulate one contribution per 32-code group.
pub open spec fn four_way(c:Seq<i8>, a:Seq<i8>, s:Seq<i8>, j:int, n:nat) -> int
    recommends c.len()==256, a.len()==256, s.len()==16, 0<=j<8, n<=8,
    decreases n,
{
    if n==0 {0} else {
        let i=32*(n-1)+4*j;
        four_way(c,a,s,j,(n-1) as nat)
            + s[2*(n-1)+j/4]*(c[i]*a[i]+c[i+1]*a[i+1]+c[i+2]*a[i+2]+c[i+3]*a[i+3])
    }
}

proof fn scaled_pair_bound(c:i8, x:i8, d:i8, y:i8, s:i8)
    ensures
        -16384 <= c*x <= 16384,
        -16384 <= d*y <= 16384,
        -32768 <= c*x+d*y <= 32768,
        -4194304 <= s*(c*x+d*y) <= 4194304,
{
    assert(-16384 <= c*x <= 16384) by (nonlinear_arith)
        requires -128<=c<=127, -128<=x<=127;
    assert(-16384 <= d*y <= 16384) by (nonlinear_arith)
        requires -128<=d<=127, -128<=y<=127;
    let t=c*x+d*y;
    assert(-4194304 <= s*t <= 4194304) by (nonlinear_arith)
        requires -128<=s<=127, -32768<=t<=32768;
}

// After every prefix of the eight calls, combine_dots joins pair lanes
// 2*j and 2*j+1 exactly. At n=8 each partial is bounded by 33,554,432
// and their sum by 67,108,864. All i32 additions therefore preserve value.
pub proof fn packed_schedule(c:Seq<i8>, a:Seq<i8>, s:Seq<i8>, j:int, n:nat)
    requires c.len()==256, a.len()==256, s.len()==16, 0<=j<8, n<=8,
    ensures
        -(4194304*(n as int)) <= packed_pair(c,a,s,2*j,n) <= 4194304*n,
        -(4194304*(n as int)) <= packed_pair(c,a,s,2*j+1,n) <= 4194304*n,
        i32::MIN <= packed_pair(c,a,s,2*j,n) <= i32::MAX,
        i32::MIN <= packed_pair(c,a,s,2*j+1,n) <= i32::MAX,
        packed_pair(c,a,s,2*j,n)+packed_pair(c,a,s,2*j+1,n)==four_way(c,a,s,j,n),
        -(8388608*(n as int)) <= four_way(c,a,s,j,n) <= 8388608*n,
        i32::MIN <= four_way(c,a,s,j,n) <= i32::MAX,
    decreases n,
{
    if n>0 {
        let k=(n-1) as nat;
        packed_schedule(c,a,s,j,k);
        let i=32*k+4*j;
        assert((2*j)/8==j/4 && (2*j+1)/8==j/4);
        let scale=s[2*k+j/4];
        scaled_pair_bound(c[i],a[i],c[i+1],a[i+1],scale);
        scaled_pair_bound(c[i+2],a[i+2],c[i+3],a[i+3],scale);
        let lo=c[i]*a[i]+c[i+1]*a[i+1];
        let hi=c[i+2]*a[i+2]+c[i+3]*a[i+3];
        assert(-65536 <= lo+hi <= 65536);
        assert(scale*(lo+hi)==scale*lo+scale*hi) by (nonlinear_arith);
        assert(-8388608 <= scale*(lo+hi) <= 8388608);
        reveal_with_fuel(packed_pair,2);
        reveal_with_fuel(four_way,2);
    }
}

pub open spec fn lane(c:Seq<i8>, a:Seq<i8>, scales:Seq<i8>, j:int, n:nat) -> int
    recommends c.len()==256, a.len()==256, scales.len()==16, 0<=j<8, n<=16,
    decreases n,
{
    if n==0 { 0 } else {
        let i=16*(n-1)+j;
        lane(c,a,scales,j,(n-1) as nat)
            + scales[n-1]*(c[i]*a[i]+c[i+8]*a[i+8])
    }
}

#[inline(always)]
fn pair(c:i8, x:i8, d:i8, y:i8, s:i8) -> (v:i32)
    ensures
        v == s*(c*x+d*y),
        -4194304 <= v <= 4194304,
{
    proof { scaled_pair_bound(c,x,d,y,s); }
    let t=(c as i32)*(x as i32)+(d as i32)*(y as i32);
    (s as i32)*t
}

// Process eight independent lanes together. At most 16 signed contributions
// per lane, each bounded by 2 * 128^3. No wrapping occurs at any prefix.
#[inline(always)]
pub fn dot(c:&[i8;256],a:&[i8;256],scales:&[i8;16])->(out:[i32;8])
    ensures forall |j:int| 0<=j<8 ==>
        #[trigger] out@[j]==lane(c@,a@,scales@,j,16)
            && -67108864<=out@[j]<=67108864,
{
    let mut sums=[0i32;8];
    let mut g=0usize;
    while g<16
        invariant
            g<=16,
            forall |j:int| 0<=j<8 ==>
                #[trigger] sums@[j]==lane(c@,a@,scales@,j,g as nat)
                    && -(4194304*(g as int))<=sums@[j]<=4194304*g,
        decreases 16-g,
    {
        let mut j=0usize;
        while j<8
            invariant
                g<16, j<=8,
                forall |h:int| 0<=h<8 ==> {
                    let n=g as int+(if h<j {1int} else {0int});
                    #[trigger] sums@[h]==lane(c@,a@,scales@,h,n as nat)
                        && -(4194304*n)<=sums@[h]<=4194304*n
                },
            decreases 8-j,
        {
            let i=16*g+j;
            let value=pair(c[i],a[i],c[i+8],a[i+8],scales[g]);
            let sum=sums[j];
            reveal_with_fuel(lane,2);
            assert(lane(c@,a@,scales@,j as int,(g+1) as nat)==sum+value);
            sums[j]=sum.wrapping_add(value);
            j+=1;
        }
        g+=1;
    }
    sums
}

pub open spec fn bias_prefix(m:Seq<u8>, b:Seq<i16>, n:nat)->int
    recommends m.len()==16, b.len()==16, n<=16,
    decreases n,
{
    if n==0 {0} else {
        bias_prefix(m,b,(n-1) as nat) + m[n-1]*b[n-1]
    }
}

// The affine correction uses the Q8_K activation sums over groups of 16.
// Bound over the entire i16 domain independently of their construction.
#[inline(always)]
pub fn bias(m:&[u8;16], b:&[i16;16])->(out:i32)
    ensures
        out==bias_prefix(m@,b@,16),
        -133693440<=out<=133693440,
{
    let mut total=0i32;
    let mut g=0usize;
    while g<16
        invariant
            g<=16,
            total==bias_prefix(m@,b@,g as nat),
            -(8355840*(g as int))<=total<=8355840*g,
        decreases 16-g,
    {
        let x=m[g];
        let y=b[g];
        assert(-8355840 <= (x as int)*(y as int) <= 8355840) by (nonlinear_arith)
            requires 0<=x<=255, -32768<=y<=32767;
        let term=(x as i32)*(y as i32);
        reveal_with_fuel(bias_prefix,2);
        assert(bias_prefix(m@,b@,(g+1) as nat)==total+term);
        total=total.wrapping_add(term);
        g+=1;
    }
    total
}

} // verus!
