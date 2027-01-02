//! The PTX instructions the kernels use, as operations on lanes. Results of
//! approximate instructions are close, not bit-equal to a card's.
use crate::lanes::{across, block, WARP};

pub fn xor(x: u32, d: u32) -> u32 {
    let me = block().lane % WARP;
    across("shfl.bfly", [x, 0, 0, 0, 0, 0])[(me ^ d) as usize][0]
}
/// Full-warp indexed shuffle with clamp 31. PTX uses the low five bits.
pub fn idx(x: u32, lane: u32) -> u32 {
    across("shfl.idx", [x, 0, 0, 0, 0, 0])[(lane & (WARP - 1)) as usize][0]
}
pub fn up(x: u32, d: u32) -> u32 {
    let me = block().lane % WARP;
    let all = across("shfl.up", [x, 0, 0, 0, 0, 0]);
    all[if me >= d { me - d } else { me } as usize][0]
}
pub fn first(x: u32) -> u32 {
    across("shfl.idx", [x, 0, 0, 0, 0, 0])[0][0]
}
pub fn ballot(bit: u32) -> u32 {
    let all = across("vote", [bit, 0, 0, 0, 0, 0]);
    (0..32).fold(0, |m, i| m | u32::from(all[i][0] != 0) << i)
}
pub fn peers(digit: u32) -> u32 {
    let all = across("match", [digit, 0, 0, 0, 0, 0]);
    (0..32).fold(0, |m, i| m | u32::from(all[i][0] == digit) << i)
}
pub fn to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, a) = (b >> 16 & 0x8000, x.abs());
    if x.is_nan() {
        return sign as u16 | 0x7e00;
    }
    if a >= 65520.0 {
        return sign as u16 | 0x7c00;
    }
    if a < 2f32.powi(-14) {
        return sign as u16 | (a * 2f32.powi(24)).round_ties_even() as u16;
    }
    let (e, m) = ((b >> 23 & 255) - 112, b & 0x7f_ffff);
    let (r, tail) = (e << 10 | m >> 13, m & 0x1fff);
    (sign | (r + u32::from(tail > 0x1000 || tail == 0x1000 && r & 1 == 1))) as u16
}
pub fn from_half(h: u16) -> f32 {
    let h = u32::from(h);
    let (sign, e, m) = ((h >> 15 & 1) << 31, h >> 10 & 31, h & 1023);
    let magnitude = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 => f32::from_bits(0x7f80_0000 | m << 13),
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    f32::from_bits(magnitude.to_bits() | sign)
}
/// A vector load, which needs its whole size as alignment.
#[repr(align(16))]
pub struct Four(pub [u32; 4]);
pub fn dot4(x: u32, y: u32) -> i32 {
    let (x, y) = (x.to_le_bytes(), y.to_le_bytes());
    (0..4).map(|i| x[i] as i8 as i32 * y[i] as i8 as i32).sum()
}
/// The register layout that all m16n8 forms share. Lane 4g+t holds rows g and
/// g+8 of A and column g of B, for the t-th quarter of both halves of K.
pub fn mma<T: Copy + std::ops::Add<Output = T>>(
    a: [u32; 4],
    b: [u32; 2],
    dot: impl Fn(u32, u32) -> T,
) -> [T; 4] {
    let (g, t) = (
        (block().lane % WARP / 4) as usize,
        (block().lane % 4) as usize,
    );
    let all = across("mma", [a[0], a[1], a[2], a[3], b[0], b[1]]);
    let at = |high: usize, col: usize| {
        let part = |p: usize| {
            let (x, y) = (&all[g * 4 + p], &all[col * 4 + p]);
            dot(x[high], y[4]) + dot(x[high + 2], y[5])
        };
        part(0) + part(1) + part(2) + part(3)
    };
    [
        at(0, 2 * t),
        at(0, 2 * t + 1),
        at(1, 2 * t),
        at(1, 2 * t + 1),
    ]
}
fn e2m1(v: u32) -> f32 {
    let x = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(v & 7) as usize];
    if v & 8 != 0 {
        -x
    } else {
        x
    }
}
/// Values only: the lane's scales stand in for the instruction's scale table.
pub fn nibbles(x: u32, y: u32) -> f32 {
    (0..8)
        .map(|i| e2m1(x >> (4 * i)) * e2m1(y >> (4 * i)))
        .sum()
}
pub fn halves(x: u32, y: u32) -> f32 {
    from_half(x as u16) * from_half(y as u16)
        + from_half((x >> 16) as u16) * from_half((y >> 16) as u16)
}
pub fn tf32(x: u32, y: u32) -> f32 {
    f32::from_bits(x & !0x1fff) * f32::from_bits(y & !0x1fff)
}
pub fn to_e2m1(x: f32) -> u32 {
    let a = x.abs();
    let near = (0..8).min_by(|&i, &j| (e2m1(i) - a).abs().total_cmp(&(e2m1(j) - a).abs()));
    near.unwrap() | u32::from(x.is_sign_negative()) << 3
}
pub fn prmt(a: u32, b: u32, select: u32) -> u32 {
    let bytes = (u64::from(b) << 32 | u64::from(a)).to_le_bytes();
    let pick = |i: u32| {
        let s = select >> (4 * i);
        let v = bytes[(s & 7) as usize];
        u32::from(if s & 8 != 0 {
            ((v as i8) >> 7) as u8
        } else {
            v
        }) << (8 * i)
    };
    pick(0) | pick(1) | pick(2) | pick(3)
}

macro_rules! mma_f32 {
    ($dot:expr, [$($c:ident)*], $a:expr, $b:expr) => {{
        let sums = crate::asm::mma($a, $b, $dot);
        let mut i = 0;
        $( $c += sums[i]; i += 1; )*
        let _ = i;
    }};
}
macro_rules! asm {
    ("mov.u32 {}, %tid.x;", out($r:ident) $x:ident $($o:tt)*) => { $x = crate::lanes::block().lane };
    ("mov.u32 {}, %ctaid.x;", out($r:ident) $x:ident $($o:tt)*) => { $x = crate::lanes::block().group };
    ("mov.u32 {}, %ntid.x;", out($r:ident) $x:ident $($o:tt)*) => { $x = crate::lanes::block().threads };
    ("st.shared.f32 [{0}], {1};", in($r:ident) $i:expr, in($q:ident) $x:expr) => { crate::lanes::share($i, f32::to_bits($x)) };
    ("ld.shared.f32 {0}, [{1}];", out($r:ident) $x:ident, in($q:ident) $i:expr) => { $x = f32::from_bits(crate::lanes::shared($i)) };
    ("ld.shared.u32 {0}, [{1}];", out($r:ident) $x:ident, in($q:ident) $i:expr) => { $x = crate::lanes::shared($i) };
    ("red.shared.add.u32 [{0}], {1};", in($r:ident) $i:expr, in($q:ident) $x:expr $(,)?) => {
        crate::lanes::share($i, crate::lanes::shared($i) + $x) };
    ("st.shared.u32 [{0}], {1};", in($r:ident) $i:expr, in($q:ident) $x:expr) => { crate::lanes::share($i, $x) };
    ("atom.shared.add.u32 {0}, [{1}], {2};", out($r:ident) $z:ident, in($p:ident) $i:expr, in($q:ident) $x:expr) => {
        $z = crate::lanes::shared($i); crate::lanes::share($i, $z + $x) };
    ("shfl.sync.idx.b32 {0}, {1}, 0, 31, 0xffffffff;", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => {
        $z = crate::asm::first($x) };
    ("bar.sync 0;") => { crate::lanes::barrier() };
    ("shfl.sync.idx.b32 {0}, {1}, {2}, 31, 0xffffffff;", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $lane:expr, $($o:tt)*) => {
        $z = crate::asm::idx($x, $lane) };
    ("shfl.sync.bfly.b32 {0}, {1}, {2}, 31, 0xffffffff;", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $d:expr) => {
        $z = f32::from_bits(crate::asm::xor(f32::to_bits($x), $d)) };
    ("shfl.sync.up.b32 {0}, {1}, {2}, 0, 0xffffffff;", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $d:expr, $($o:tt)*) => {
        $z = crate::asm::up($x, $d) };
    ("{{ .reg .pred p; setp.ne.u32 p, {1}, 0;", "vote.sync.ballot.b32 {0}, p, 0xffffffff; }}", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => {
        $z = crate::asm::ballot($x) };
    ("match.any.sync.b32 {0}, {1}, 0xffffffff;", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => {
        $z = crate::asm::peers($x) };
    ("cvt.rn.f16.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = crate::asm::to_half($x) };
    ("cvt.f32.f16 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = crate::asm::from_half($x) };
    ("fma.rn.f32 {}, {}, {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $y:expr, in($s:ident) $w:expr, $($o:tt)*) => {
        $z = f32::mul_add($x, $y, $w) };
    ("rcp.approx.ftz.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = 1.0 / $x };
    ("ex2.approx.ftz.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = f32::exp2($x) };
    ("rsqrt.approx.ftz.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = 1.0 / f32::sqrt($x) };
    ("sqrt.rn.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = f32::sqrt($x) };
    ("tanh.approx.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = f32::tanh($x) };
    ("lg2.approx.ftz.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = f32::log2($x) };
    ("cvt.rni.s32.f32 {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, $($o:tt)*) => { $z = f32::round_ties_even($x) as i32 as _ };
    ("dp4a.s32.s32 {}, {}, {}, 0;", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $y:expr, $($o:tt)*) => { $z = crate::asm::dot4($x, $y) };
    ("dp4a.s32.s32 {}, {}, {}, {};", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $y:expr, in($s:ident) $w:expr, $($o:tt)*) => {
        $z = crate::asm::dot4($x, $y) + $w };
    ("ld.global.v4.u32 {{{}, {}, {}, {}}}, [{}];", out($r0:ident) $a:ident, out($r1:ident) $b:ident, out($r2:ident) $c:ident, out($r3:ident) $d:ident, in($r4:ident) $p:expr, $($o:tt)*) => {
        let crate::asm::Four([x0, x1, x2, x3]) = $p.cast::<crate::asm::Four>().read();
        ($a, $b, $c, $d) = (x0, x1, x2, x3) };
    ("{{ .reg .b8 f; cvt.rn.satfinite.e2m1x2.f32 f, {1}, {2};", "mov.b32 {0}, {{f,f,f,f}}; }}", out($r:ident) $z:ident, in($p:ident) $x:expr, in($q:ident) $y:expr, $($o:tt)*) => {
        $z = crate::asm::to_e2m1($x) << 4 | crate::asm::to_e2m1($y) };
    ("prmt.b32 {0}, {2}, {3}, {4};", "prmt.b32 {1}, {2}, {3}, {5};", out($r0:ident) $p:ident, out($r1:ident) $n:ident,
     in($r2:ident) $a:expr, in($r3:ident) $b:expr, in($r4:ident) $s:expr, in($r5:ident) $t:expr, $($o:tt)*) => {
        $p = crate::asm::prmt($a, $b, $s); $n = crate::asm::prmt($a, $b, $t) };
    ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", $t1:literal, $t2:literal,
     out($r0:ident) $c0:ident, out($r1:ident) $c1:ident, out($r2:ident) $c2:ident, out($r3:ident) $c3:ident,
     in($r4:ident) $a0:expr, in($r5:ident) $a1:expr, in($r6:ident) $a2:expr, in($r7:ident) $a3:expr,
     in($r8:ident) $b0:expr, in($r9:ident) $b1:expr, in($ra:ident) 0u32, $($o:tt)*) => {
        [$c0, $c1, $c2, $c3] = crate::asm::mma([$a0, $a1, $a2, $a3], [$b0, $b1], crate::asm::dot4) };
    ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32", $t1:literal, $t2:literal,
     inout($r0:ident) $c0:ident, inout($r1:ident) $c1:ident, inout($r2:ident) $c2:ident, inout($r3:ident) $c3:ident,
     in($r4:ident) $a0:expr, in($r5:ident) $a1:expr, in($r6:ident) $a2:expr, in($r7:ident) $a3:expr,
     in($r8:ident) $b0:expr, in($r9:ident) $b1:expr, $($o:tt)*) => {
        mma_f32!(crate::asm::tf32, [$c0 $c1 $c2 $c3], [$a0, $a1, $a2, $a3], [$b0, $b1]) };
    ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{ {0},{1},{2},{3} }}, {{ {4},{5},{6},{7} }}, {{ {8},{9} }}, {{ {0},{1},{2},{3} }};",
     inout($r0:ident) $c0:ident, inout($r1:ident) $c1:ident, inout($r2:ident) $c2:ident, inout($r3:ident) $c3:ident,
     in($r4:ident) $a0:expr, in($r5:ident) $a1:expr, in($r6:ident) $a2:expr, in($r7:ident) $a3:expr,
     in($r8:ident) $b0:expr, in($r9:ident) $b1:expr, $($o:tt)*) => {
        mma_f32!(crate::asm::halves, [$c0 $c1 $c2 $c3], [$a0, $a1, $a2, $a3], [$b0, $b1]) };
    ("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0", $t1:literal, $t2:literal,
     inout($r0:ident) $c0:ident, inout($r1:ident) $c1:ident, inout($r2:ident) $c2:ident, inout($r3:ident) $c3:ident,
     in($r4:ident) $a0:expr, in($r5:ident) $a1:expr, in($r6:ident) $a2:expr, in($r7:ident) $a3:expr,
     in($r8:ident) $b0:expr, in($r9:ident) $b1:expr, in($ra:ident) $sa:expr, in($rb:ident) $sb:expr, $($o:tt)*) => {{
        let _ = ($sa, $sb);
        mma_f32!(crate::asm::nibbles, [$c0 $c1 $c2 $c3], [$a0, $a1, $a2, $a3], [$b0, $b1]) }};
}
pub(crate) use asm;
pub(crate) use mma_f32;
