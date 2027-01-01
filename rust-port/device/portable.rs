//! Lower the same checked-in Rust device functions to AMD/Intel OpenCL C
//! and Apple Metal. No C++ header, host compiler or CPU evaluator is used.
//! Reject syntax outside the device subset rather than translating raw
//! Rust tokens or implicitly contracting floating-point expressions.

use quote::ToTokens;
use std::collections::BTreeMap;
use std::fmt::Write;
use syn::{Block, Expr, FnArg, Item, ItemFn, Lit, Pat, ReturnType, Stmt, Type};

// These runtime helpers name vendor intrinsics, not model operations.
// A logical warp is always 32 consecutive work items. Intel's SIMD16
// instructions exchange values locally until the final cross-SIMD step.
const INTEL: &str = r#"
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
typedef struct { uint words[32]; } mn_parameters;
#define MN_PARAM_SPACE __private
#define MN_ENTRY __kernel __attribute__((intel_reqd_sub_group_size(16)))
#define MN_LANE (16u * (uint)get_sub_group_id() + (uint)get_sub_group_local_id())
#define MN_WIDTH ((uint)get_local_size(0))
#define MN_LOCAL_WORDS 2048
static inline float mn_xor(float x, uint mask, uint lane, __local float *s) {
    if (mask < 16u) return intel_sub_group_shuffle(x, (lane & 15u) ^ mask);
    // Separate from the mathematical scratch [0,1024). Both barriers are
    // collective. A later exchange must not overwrite a partner's value.
    s[1024u + lane] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
    float y = s[1024u + (lane ^ mask)];
    barrier(CLK_LOCAL_MEM_FENCE);
    return y;
}
static inline float mn_dot(uint a, uint b) {
    return (float)dot_4x8packed_ss_int(a, b);
}
"#;

const AMD: &str = r#"
typedef struct { uint words[32]; } mn_parameters;
#define MN_PARAM_SPACE __private
#define MN_ENTRY __kernel
#define MN_LANE ((uint)get_local_id(0))
// OpenCL get_local_size requires implicit arguments. HIP supplies the
// actual workgroup width in the last word of its by-value dispatch record.
#define MN_WIDTH (p[31])
#define MN_LOCAL_WORDS 1024
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define MN_WAVE_MASK 31u
#elif defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)
#define MN_WAVE_MASK 31u
#define MN_AMD_RDNA_DOT
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define MN_WAVE_MASK 63u
#else
#error Unsupported AMD architecture
#endif
static inline float mn_xor(float x, uint mask, uint lane, __local float *s) {
    uint src = ((lane & MN_WAVE_MASK) ^ mask) * 4u;
    return as_float(__builtin_amdgcn_ds_bpermute(src, as_int(x)));
}
static inline float mn_dot(uint a, uint b) {
#if MN_WAVE_MASK == 31u && !defined(MN_AMD_RDNA_DOT)
    return (float)__builtin_amdgcn_sudot4(true, as_int(a), true, as_int(b), 0, false);
#else
    return (float)__builtin_amdgcn_sdot4(as_int(a), as_int(b), 0, false);
#endif
}
"#;

const OPENCL: &str = r#"
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MN_SHARED __local
#define MN_CONTEXT __global uint *a, __global const uint *w, MN_PARAM_SPACE const uint *p, __local float *s, uint tid, uint gid, uint dim
#define MN_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define MN_EXP exp
#define MN_EXP2 exp2
#define MN_SQRT sqrt
#define MN_AS_F as_float
#define MN_AS_U as_uint
#define MN_LOG1P log1p
static inline uint mn_narrow(float x) {
    return (uint)as_ushort(convert_half_rte(x));
}
static inline float mn_widen(uint x) {
    return convert_float(as_half((ushort)x));
}
"#;

const METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define MN_SHARED threadgroup
#define MN_CONTEXT device uint *a, device const uint *w, constant const uint *p, threadgroup float *s, uint tid, uint gid, uint dim
#define MN_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define MN_EXP precise::exp
#define MN_EXP2 precise::exp2
#define MN_SQRT precise::sqrt
#define MN_AS_F as_type<float>
#define MN_AS_U as_type<uint>
#define MN_LOG1P mn_log1p
static inline float mn_xor(float x, uint mask, uint lane, threadgroup float *s) {
    return simd_shuffle_xor(x, ushort(mask));
}
// These four signed-byte products and every partial integer sum are
// exactly representable in binary32. Use Metal's native SIMD vector dot.
static inline float mn_dot(uint a, uint b) {
    return dot(float4(as_type<char4>(a)), float4(as_type<char4>(b)));
}
// Metal has no log1p. Recover the rounding error in the addition for
// the positive input to recurrent softplus, including small positive x.
static inline float mn_log1p(float x) {
    float u = 1.0f + x;
    return u == 1.0f ? x : precise::log(u) * (x / (u - 1.0f));
}
// Keep tiny cache entries when the device would flush binary16 denormals.
static inline uint mn_narrow(float x) {
    if (fabs(x) < 0x1p-14f) {
        return ((as_type<uint>(x) >> 16u) & 32768u) | uint(rint(fabs(x) * 0x1p24f));
    }
    return uint(as_type<ushort>(half(x)));
}
static inline float mn_widen(uint x) {
    if ((x & 31744u) == 0u) {
        float small = float(x & 1023u) * 0x1p-24f;
        return as_type<float>(as_type<uint>(small) | ((x & 32768u) << 16u));
    }
    return float(as_type<half>(ushort(x)));
}
"#;

// Arithmetic used by all three backends. The coefficients and thresholds
// are the CUDA-profile activation used by the independent expert operators.
// Differences in the vendor exp2 and reciprocal still need device checks.
const COMMON: &str = r#"
static inline float mn_sum(float x, uint tid, MN_SHARED float *s) {
    x += mn_xor(x, 1u, tid, s);
    x += mn_xor(x, 2u, tid, s);
    x += mn_xor(x, 4u, tid, s);
    x += mn_xor(x, 8u, tid, s);
    return x + mn_xor(x, 16u, tid, s);
}
// The scale of one int8 block. See proj_scale for the kinds.
static inline float mn_scale(uint kind, uint x) {
    return kind >= 40u ? MN_AS_F(x << 16u) : mn_widen(x);
}
static inline uint mn_round8(float x) {
    return (uint)((int)rint(clamp(x, -127.0f, 127.0f))) & 255u;
}
static inline float mn_act(float v) {
    float x = fmax(v, 0.0f) * 0.0625f;
    float z;
    if (x < 0.6f) {
        float b = x*x;
        float y = fma(b, MN_AS_F(0x3c80f082u), MN_AS_F(0xbd563caeu));
        y = fma(y, b, MN_AS_F(0x3e085941u));
        y = fma(y, b, MN_AS_F(0xbeaaa9edu));
        z = fma(y*b, x, x);
    } else if (x >= MN_AS_F(0x41102cb4u)) {
        z = 1.0f;
    } else {
        float y = MN_EXP2(x * MN_AS_F(0x4038aa3bu));
        z = fma(1.0f / (y + 1.0f), -2.0f, 1.0f);
    }
    z *= 16.0f;
    return z*z;
}
"#;

fn scalar(ty: &Type) -> &'static str {
    match ty.to_token_stream().to_string().as_str() {
        "u32" => "uint",
        "f32" => "float",
        "bool" => "bool",
        _ => panic!("Unsupported GPU type {}", ty.to_token_stream()),
    }
}

fn local(p: &Pat) -> String {
    let Pat::Ident(v) = p else {
        panic!("Expected local variable")
    };
    assert!(v.by_ref.is_none() && v.subpat.is_none());
    format!("v_{}", v.ident)
}

fn kernel(f: &ItemFn) -> bool {
    f.sig.inputs.is_empty() && matches!(f.sig.output, ReturnType::Default)
}

fn declaration(f: &ItemFn) -> String {
    let ReturnType::Type(_, result) = &f.sig.output else {
        panic!("GPU helper requires an explicit result")
    };
    let mut decl = format!(
        "static inline {} {}(MN_CONTEXT",
        scalar(result),
        f.sig.ident
    );
    for arg in &f.sig.inputs {
        let FnArg::Typed(arg) = arg else {
            panic!("Expected a GPU scalar")
        };
        write!(decl, ", {} {}", scalar(&arg.ty), local(&arg.pat)).unwrap();
    }
    decl.push(')');
    decl
}

struct Emitter {
    helpers: BTreeMap<String, usize>,
}

impl Emitter {
    fn call(&self, name: &str, args: &[String]) -> String {
        let args_str = args.join(", ");
        if let Some(&n) = self.helpers.get(name) {
            assert_eq!(args.len(), n, "Wrong arity for GPU helper {name}");
            let sep = if n == 0 { "" } else { ", " };
            return format!("{name}(a,w,p,s,tid,gid,dim{sep}{args_str})");
        }
        match (name, args) {
            ("id", []) => "tid".into(),
            ("group", []) => "gid".into(),
            ("threads", []) => "dim".into(),
            ("barrier", []) => "MN_BARRIER()".into(),
            ("param", [i]) => format!("p[{i}]"),
            ("get", [i]) => format!("MN_AS_F(a[{i}])"),
            ("put", [i, v]) => format!("a[{i}] = MN_AS_U({v})"),
            ("bits", [i]) => format!("a[{i}]"),
            ("store", [i, v]) => format!("a[{i}] = {v}"),
            ("weight", [i]) => format!("w[{i}]"),
            ("shared", [i]) => format!("s[{i}]"),
            ("share", [i, v]) => format!("s[{i}] = {v}"),
            ("sum", [x]) => format!("mn_sum({x},tid,s)"),
            ("xor", [x, d]) => format!("mn_xor({x},{d},tid,s)"),
            ("fma", [_, _, _]) => format!("fma({args_str})"),
            ("minf", [_, _]) => format!("fmin({args_str})"),
            ("maxf", [_, _]) => format!("fmax({args_str})"),
            ("absf", [x]) => format!("fabs({x})"),
            ("fast_tanh", [x]) => format!("tanh({x})"),
            // CUDA's graph profile is never enabled here. HIP passes its
            // physical block width in the last argument word.
            ("ggml_profile", []) => "0u".into(),
            ("fast_exp", [x]) => format!("MN_EXP({x})"),
            ("fast_div", [x, d]) => format!("(({x})/({d}))"),
            ("fast_sqrt_inv", [x]) => format!("(1.0f/MN_SQRT({x}))"),
            ("exp", [x]) => format!("MN_EXP({x})"),
            ("sqrt", [x]) => format!("MN_SQRT({x})"),
            ("log1p", [x]) => format!("MN_LOG1P({x})"),
            ("half", [x]) => format!("mn_narrow({x})"),
            ("float", [x]) => format!("mn_widen({x})"),
            ("as_u", [x]) => format!("MN_AS_U({x})"),
            ("as_f", [x]) => format!("MN_AS_F({x})"),
            ("dot4", [_, _]) => format!("mn_dot({args_str})"),
            ("act", [x]) => format!("mn_act({x})"),
            ("round8", [x]) => format!("mn_round8({x})"),
            _ => panic!("Unknown GPU expression {name}({args_str})"),
        }
    }

    fn expr(&self, e: &Expr) -> String {
        match e {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(v) => {
                    assert!(matches!(v.suffix(), "" | "u32"));
                    format!(
                        "{}u",
                        v.base10_parse::<u32>().expect("GPU integer out of range")
                    )
                }
                Lit::Float(v) => {
                    assert!(matches!(v.suffix(), "" | "f32"));
                    let x = v.base10_parse::<f32>().expect("Invalid GPU float");
                    assert!(x.is_finite());
                    format!("{x:?}f")
                }
                Lit::Bool(v) => v.value.to_string(),
                _ => panic!("Expected scalar literal"),
            },
            Expr::Path(p) => format!("v_{}", p.path.get_ident().expect("GPU locals only")),
            Expr::Group(x) => self.expr(&x.expr),
            Expr::Paren(x) => format!("({})", self.expr(&x.expr)),
            Expr::Binary(x) => format!(
                "({} {} {})",
                self.expr(&x.left),
                x.op.to_token_stream(),
                self.expr(&x.right)
            ),
            Expr::Assign(x) => format!("{} = {}", self.expr(&x.left), self.expr(&x.right)),
            Expr::Unary(x) if matches!(x.op, syn::UnOp::Neg(_)) => {
                format!("(-{})", self.expr(&x.expr))
            }
            Expr::Cast(x) => format!("(({})({}))", scalar(&x.ty), self.expr(&x.expr)),
            Expr::Call(x) => {
                let Expr::Path(p) = &*x.func else {
                    panic!("GPU functions only")
                };
                self.call(
                    &p.path.get_ident().expect("GPU function").to_string(),
                    &x.args.iter().map(|a| self.expr(a)).collect::<Vec<_>>(),
                )
            }
            _ => panic!("Unsupported GPU expression {}", e.to_token_stream()),
        }
    }
    fn condition(&self, e: &Expr) -> String {
        match e {
            Expr::Paren(p) => self.condition(&p.expr),
            Expr::Binary(_) => self.expr(e),
            _ => format!("({})", self.expr(e)),
        }
    }

    fn statement(&self, e: &Expr, out: &mut String) {
        match e {
            Expr::If(x) => {
                write!(out, "if {} ", self.condition(&x.cond)).unwrap();
                self.block(&x.then_branch, out);
                if let Some((_, e)) = &x.else_branch {
                    out.push_str("else ");
                    self.statement(e, out);
                }
            }
            Expr::While(x) => {
                assert!(x.label.is_none());
                write!(out, "while {} ", self.condition(&x.cond)).unwrap();
                self.block(&x.body, out);
            }
            Expr::Block(x) => self.block(&x.block, out),
            Expr::Break(x) if x.label.is_none() && x.expr.is_none() => out.push_str("break;\n"),
            Expr::Continue(x) if x.label.is_none() => out.push_str("continue;\n"),
            Expr::Return(x) => {
                out.push_str("return");
                if let Some(v) = &x.expr {
                    write!(out, " {}", self.expr(v)).unwrap();
                }
                out.push_str(";\n");
            }
            _ => writeln!(out, "{};", self.expr(e)).unwrap(),
        }
    }
    fn statements(&self, b: &Block, out: &mut String) {
        for stmt in &b.stmts {
            match stmt {
                Stmt::Local(x) => {
                    let Pat::Type(ty) = &x.pat else {
                        panic!("Explicit GPU type required")
                    };
                    let init = x.init.as_ref().expect("GPU locals require initializers");
                    assert!(init.diverge.is_none());
                    writeln!(
                        out,
                        "{} {} = {};",
                        scalar(&ty.ty),
                        local(&ty.pat),
                        self.expr(&init.expr)
                    )
                    .unwrap();
                }
                Stmt::Expr(e, _) => self.statement(e, out),
                _ => panic!("Unsupported GPU statement {}", stmt.to_token_stream()),
            }
        }
    }
    fn block(&self, b: &Block, out: &mut String) {
        out.push_str("{\n");
        self.statements(b, out);
        out.push_str("}\n");
    }
    fn function(&self, f: &ItemFn, backend: &str, out: &mut String) {
        if !kernel(f) {
            out.push_str(&declaration(f));
            self.block(&f.block, out);
            return;
        }
        if backend == "metal" {
            write!(out, "kernel void {}", f.sig.ident).unwrap();
            out.push_str(
                r#"(device uint *a [[buffer(0)]],
    device const uint *w [[buffer(1)]], constant const uint *p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint3 grids [[threadgroup_position_in_grid]],
    uint3 dims [[threads_per_threadgroup]]) {
    uint gid = grids.x, dim = dims.x;
    threadgroup float s[1024];
"#,
            );
        } else {
            write!(
                out,
                "MN_ENTRY void {}(__global uint *a, __global const uint *w, ",
                f.sig.ident
            )
            .unwrap();
            // Both native runtimes snapshot the record in the launch.
            out.push_str("mn_parameters params) {\n    __private const uint *p = params.words;\n");
            out.push_str(
                r#"    uint tid = MN_LANE, gid = (uint)get_group_id(0), dim = MN_WIDTH;
    __local float s[MN_LOCAL_WORDS];
"#,
            );
        }
        self.statements(&f.block, out);
        out.push_str("}\n");
    }
}

pub fn generate(backend: &str, files: &[syn::File]) -> String {
    let mut out = String::new();
    match backend {
        "hip" | "intel" => {
            out.push_str(OPENCL);
            out.push_str(if backend == "hip" { AMD } else { INTEL });
        }
        "metal" => out.push_str(METAL),
        _ => panic!("Unsupported portable kernel target {backend}"),
    }
    out.push_str(COMMON);
    let mut functions = Vec::new();
    let mut names = std::collections::BTreeSet::new();
    let mut emitter = Emitter {
        helpers: BTreeMap::new(),
    };
    for item in files.iter().flat_map(|f| &f.items) {
        let Item::Fn(f) = item else {
            panic!("Expected GPU function")
        };
        let name = f.sig.ident.to_string();
        assert!(names.insert(name.clone()), "Duplicate GPU function {name}");
        if !kernel(f) {
            emitter.helpers.insert(name, f.sig.inputs.len());
            writeln!(&mut out, "{};", declaration(f)).unwrap();
        }
        functions.push(f);
    }
    for f in functions {
        // Older AMD targets spill scalar registers in this kernel. Only
        // gfx1201 uses it.
        let guard = backend == "hip" && f.sig.ident == "resid_turn";
        if guard {
            out.push_str("#if defined(__gfx1201__)\n");
        }
        emitter.function(f, backend, &mut out);
        if guard {
            out.push_str("#endif\n");
        }
    }
    out
}
