//! Turns the CUDA kernel source into ordinary Rust. Device pointers become
//! checked pointers, and `asm!` is the macro of the same name in src/asm.rs,
//! which does not compile for an instruction it does not know.
#[path = "../cuda_source.rs"]
mod cuda_source;
use quote::{quote, ToTokens};
use std::{env, fs, path::PathBuf};
use syn::{parse_quote, visit_mut::VisitMut, Expr, Item, Type};

struct Host;
impl VisitMut for Host {
    fn visit_type_mut(&mut self, t: &mut Type) {
        syn::visit_mut::visit_type_mut(self, t);
        if let Type::Ptr(p) = t {
            let of = &p.elem;
            *t = parse_quote!(P<#of>);
        }
    }
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if let Expr::Cast(c) = e {
            if let Type::Ptr(p) = &*c.ty {
                let (of, mut from) = (p.elem.clone(), c.expr.clone());
                self.visit_expr_mut(&mut from);
                *e = parse_quote!(P::<#of>::at(#from));
                return;
            }
        }
        syn::visit_mut::visit_expr_mut(self, e);
    }
}

fn main() {
    println!("cargo:rerun-if-changed=..");
    let files = [&cuda_source::FILES[..], &cuda_source::CUDA_FILES]
        .concat()
        .into_iter()
        .map(|name| fs::read_to_string(format!("../src/{name}.rs")).unwrap())
        .map(|source| syn::parse_file(&source).unwrap())
        .collect::<Vec<_>>();
    // The image for GPUs before sm_80, with MOENET_BOUNDS_SM=61 at run time.
    println!("cargo:rerun-if-env-changed=MOENET_BOUNDS_DIRECT");
    let matrix = env::var("MOENET_BOUNDS_DIRECT").as_deref() != Ok("1");
    let mut file = syn::parse_file(&cuda_source::assemble(&files, matrix, matrix)).unwrap();
    file.attrs.clear();
    file.items
        .retain(|i| !matches!(i, Item::Use(u) if u.to_token_stream().to_string().contains("asm")));
    let (mut names, mut arms) = (vec![], vec![]);
    for item in &mut file.items {
        if let Item::Fn(f) = item {
            if f.sig.abi.take().is_some() {
                let (name, label) = (f.sig.ident.clone(), f.sig.ident.to_string());
                arms.push(quote!(#label => #name));
                names.push(label);
                f.attrs.clear();
            }
        }
        Host.visit_item_mut(item);
    }
    let run = quote! {
        pub type Entry = unsafe fn(P<u32>, P<u32>, Args);
        pub const NAMES: &[&str] = &[#(#names),*];
        pub fn find(name: &str) -> Option<Entry> { Some(match name { #(#arms,)* _ => return None }) }
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(
        out.join("kernels.rs"),
        format!("{}\n{run}", file.to_token_stream()),
    )
    .unwrap();
}
