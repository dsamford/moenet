//! The Rust source of a CUDA image, for the nvptx64 build and for the CPU
//! build of the same kernels in `bounds`.
use quote::quote;
use syn::{visit_mut::VisitMut, Expr, Item};

pub const FILES: [&str; 12] = [
    "attention",
    "recurrent",
    "residual",
    "projection",
    "ggml_project",
    "group",
    "draft_kernels",
    "rough_kernels",
    "dflash_ops",
    "dflash_mix",
    "dflash_project",
    "dflash_selector",
];

/// Kernels that only the CUDA image has.
pub const CUDA_FILES: [&str; 3] = ["attention_wide", "recurrent_wide", "packing_wide"];

struct Calls;
impl VisitMut for Calls {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        syn::visit_mut::visit_expr_mut(self, e);
        if let Expr::Call(c) = e {
            let ident = &c.func;
            let args = &c.args;
            *e = syn::parse_quote!(self.#ident(#args));
        }
    }
}

/// `matrix` adds the SM80 kernels, `mx` those of SM120a only.
pub fn assemble(files: &[syn::File], matrix: bool, mx: bool) -> String {
    let mut src = String::from(include_str!("nvidia.rs"));
    for file in files {
        for item in &file.items {
            let Item::Fn(f) = item else {
                panic!("device functions only")
            };
            let name = &f.sig.ident;
            let params = &f.sig.inputs;
            let ret = &f.sig.output;
            let mut body = f.block.clone();
            Calls.visit_block_mut(&mut body);
            src.push_str(
                &quote! {impl Thread { #[inline(always)] fn #name(&self, #params) #ret #body }}
                    .to_string(),
            );
            if params.is_empty() && matches!(ret, syn::ReturnType::Default) {
                src.push_str(&quote!{#[no_mangle] pub unsafe extern "ptx-kernel" fn #name(arena:*mut u32, weights:*const u32, args:Args) {
                Thread{arena,weights,args}.#name();
            }}.to_string());
            }
            src.push('\n');
        }
    }
    src.push_str(include_str!("float_cuda.rs"));
    if !matrix {
        src.push_str("impl Thread { #[inline(always)] fn fast_tanh(&self,x:f32)->f32 {unsafe { native_tanhf(x) }} }");
        src.push_str(include_str!("attention_find.rs"));
        src.push_str(include_str!("dot_cuda.rs"));
    }
    if matrix {
        src.push_str(include_str!("matrix.rs"));
        src.push_str(include_str!("attention_near.rs"));
        src.push_str(include_str!("attention_find.rs"));
        src.push_str(include_str!("attention_cuda.rs"));
        src.push_str(include_str!("recurrent_cuda.rs"));
        src.push_str(include_str!("ggml_attention.rs"));
        src.push_str(include_str!("ggml_gate.rs"));
        if mx {
            src.push_str(include_str!("ggml_mx120.rs"));
        }
        src.push_str(include_str!("bundle.rs"));
        src.push_str(include_str!("matrix_wide.rs"));
    }
    src
}
