//! Device-only Rust. Included in the generated nvptx64 no_std crate.
//! The host bounds every arena and weight offset before submitting a graph.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(
    unused_assignments,
    unused_parens,
    improper_ctypes_definitions,
    dead_code
)]
use core::arch::asm;
extern "C" {
    fn native_expf(x: f32) -> f32;
    fn native_log1pf(x: f32) -> f32;
    fn native_tanhf(x: f32) -> f32;
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Args([u32; 32]);
struct Thread {
    arena: *mut u32,
    weights: *const u32,
    args: Args,
}

impl Thread {
    #[inline(always)]
    fn id(&self) -> u32 {
        unsafe {
            let x: u32;
            asm!("mov.u32 {}, %tid.x;",out(reg32)x,options(pure,nomem,nostack));
            x
        }
    }
    #[inline(always)]
    fn group(&self) -> u32 {
        unsafe {
            let x: u32;
            asm!("mov.u32 {}, %ctaid.x;",out(reg32)x,options(pure,nomem,nostack));
            x
        }
    }
    #[inline(always)]
    fn threads(&self) -> u32 {
        unsafe {
            let x: u32;
            asm!("mov.u32 {}, %ntid.x;",out(reg32)x,options(pure,nomem,nostack));
            x
        }
    }
    #[inline(always)]
    fn param(&self, i: u32) -> u32 {
        unsafe { *self.args.0.get_unchecked(i as usize) }
    }
    #[inline(always)]
    fn bits(&self, i: u32) -> u32 {
        unsafe { *self.arena.add(i as usize) }
    }
    #[inline(always)]
    fn weight(&self, i: u32) -> u32 {
        unsafe { *self.weights.add(i as usize) }
    }
    #[inline(always)]
    fn store(&self, i: u32, x: u32) {
        unsafe { *self.arena.add(i as usize) = x }
    }
    #[inline(always)]
    fn get(&self, i: u32) -> f32 {
        f32::from_bits(self.bits(i))
    }
    #[inline(always)]
    fn put(&self, i: u32, x: f32) {
        self.store(i, x.to_bits())
    }
    // One half of a packed cache. index counts halves from word base.
    #[inline(always)]
    fn load_half(&self, base: u32, index: u32) -> f32 {
        let x = unsafe { *self.arena.add(base as usize).cast::<u16>().add(index as usize) };
        self.float(x as u32)
    }
    #[inline(always)]
    fn store_byte(&self, base: u32, index: u32, x: u32) {
        unsafe { *self.arena.add(base as usize).cast::<u8>().add(index as usize) = x as u8 }
    }
    #[inline(always)]
    fn as_u(&self, x: f32) -> u32 {
        x.to_bits()
    }
    #[inline(always)]
    fn as_f(&self, x: u32) -> f32 {
        f32::from_bits(x)
    }
    #[inline(always)]
    fn share(&self, i: u32, x: f32) {
        unsafe { asm!("st.shared.f32 [{0}], {1};",in(reg32)(4*i),in(reg32)x) }
    }
    #[inline(always)]
    fn shared(&self, i: u32) -> f32 {
        unsafe {
            let x: f32;
            asm!("ld.shared.f32 {0}, [{1}];",out(reg32)x,in(reg32)(4*i));
            x
        }
    }
    #[inline(always)]
    fn barrier(&self) {
        unsafe { asm!("bar.sync 0;") }
    }
    #[inline(always)]
    fn xor(&self, x: f32, d: u32) -> f32 {
        unsafe {
            let z: f32;
            asm!("shfl.sync.bfly.b32 {0}, {1}, {2}, 31, 0xffffffff;",out(reg32) z,in(reg32)x,in(reg32)d);
            z
        }
    }
    #[inline(always)]
    fn sum(&self, mut x: f32) -> f32 {
        for j in 0..5 {
            x += self.xor(x, 1 << j);
        }
        x
    }
    #[inline(always)]
    fn half(&self, x: f32) -> u32 {
        unsafe {
            let z: u16;
            asm!("cvt.rn.f16.f32 {}, {};",out(reg16) z,in(reg32)x,options(pure,nomem,nostack));
            z as u32
        }
    }
    #[inline(always)]
    fn float(&self, x: u32) -> f32 {
        unsafe {
            let z: f32;
            asm!("cvt.f32.f16 {}, {};",out(reg32) z,in(reg16)x as u16,options(pure,nomem,nostack));
            z
        }
    }
    #[inline(always)]
    fn maxf(&self, x: f32, y: f32) -> f32 {
        x.max(y)
    }
    #[inline(always)]
    fn minf(&self, x: f32, y: f32) -> f32 {
        x.min(y)
    }
    #[inline(always)]
    fn absf(&self, x: f32) -> f32 {
        x.abs()
    }
    #[inline(always)]
    fn fma(&self, x: f32, y: f32, z: f32) -> f32 {
        unsafe {
            let r: f32;
            asm!("fma.rn.f32 {}, {}, {}, {};",out(reg32) r,in(reg32)x,in(reg32)y,in(reg32)z,options(pure,nomem,nostack));
            r
        }
    }
    #[inline(always)]
    fn ggml_profile(&self)->u32 { self.param(31) }
    #[inline(always)]
    fn fast_div(&self, x: f32, d: f32) -> f32 {
        unsafe {
            let z: f32;
            asm!("rcp.approx.ftz.f32 {}, {};",out(reg32) z,in(reg32)d,options(pure,nomem,nostack));
            x * z
        }
    }
    #[inline(always)]
    fn fast_exp(&self, x: f32) -> f32 {
        unsafe {
            let z: f32;
            asm!("ex2.approx.ftz.f32 {}, {};",out(reg32) z,in(reg32)(x*core::f32::consts::LOG2_E),options(pure,nomem,nostack));
            z
        }
    }
    #[inline(always)]
    fn fast_sqrt_inv(&self, x: f32) -> f32 {
        unsafe {
            let z: f32;
            asm!("rsqrt.approx.ftz.f32 {}, {};",out(reg32) z,in(reg32)x,options(pure,nomem,nostack));
            z
        }
    }
    #[inline(always)]
    fn sqrt(&self, x: f32) -> f32 {
        unsafe {
            let z: f32;
            asm!("sqrt.rn.f32 {}, {};",out(reg32) z,in(reg32)x,options(pure,nomem,nostack));
            z
        }
    }
    #[inline(always)]
    fn exp(&self, x: f32) -> f32 {
        unsafe { native_expf(x) }
    }
    #[inline(always)]
    fn log1p(&self, x: f32) -> f32 {
        unsafe { native_log1pf(x) }
    }
    #[inline(always)]
    fn act(&self, x: f32) -> f32 {
        let v = unsafe { 16.0 * native_tanhf(x * 0.0625) }.max(0.0);
        v * v
    }
    #[inline(always)]
    fn round8(&self, x: f32) -> u32 {
        unsafe {
            let z: u32;
            asm!("cvt.rni.s32.f32 {}, {};",out(reg32) z,in(reg32)x,options(pure,nomem,nostack));
            z & 255
        }
    }
    #[inline(always)]
    fn dot4(&self, x: u32, y: u32) -> f32 {
        unsafe {
            let z: i32;
            asm!("dp4a.s32.s32 {}, {}, {}, 0;",out(reg32) z,in(reg32)x,in(reg32)y,options(pure,nomem,nostack));
            z as f32
        }
    }
}
