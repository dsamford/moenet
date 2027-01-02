#[cfg(feature = "hip")]
mod amd;
mod convergence;
mod cuda_source;
mod nvvm;
mod portable;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

// Keep both PTX variants for forward compatibility and older devices.
// Only the build operator's SDK may supply the assembler. Do not run a
// host tool or load external kernel images during worker startup.
fn cuda_images(toolkit: &Path, out: &Path) {
    let assembler = toolkit
        .join("bin")
        .join(format!("ptxas{}", env::consts::EXE_SUFFIX));
    let enabled = match env::var("MOENET_CUDA_AOT") {
        Ok(value) if value == "0" => false,
        Ok(value) if value == "1" => true,
        Err(env::VarError::NotPresent) => assembler.is_file(),
        _ => panic!("MOENET_CUDA_AOT must be 0 or 1"),
    };
    let mut entries = String::from("&[\n");
    if enabled {
        println!("cargo:rerun-if-changed={}", assembler.display());
        // CUDA 13 no longer assembles Pascal, CUDA 12.9 does. Without an older
        // ptxas the driver compiles the direct PTX when a worker starts.
        let older = env::var_os("MOENET_PTXAS_SM61").map(PathBuf::from);
        if let Some(older) = &older {
            println!("cargo:rerun-if-changed={}", older.display());
        }
        for sm in [61, 75, 80, 86, 89, 90, 120] {
            let assembler = match (sm, &older) {
                (61, None) => continue,
                (61, Some(older)) => older,
                _ => &assembler,
            };
            let ptx = match sm {
                120 => "matrix120a.ptx",
                61 | 75 => "segment.ptx",
                _ => "matrix.ptx",
            };
            let arch = if sm == 120 {
                "sm_120a".to_string()
            } else {
                format!("sm_{sm}")
            };
            let name = format!("sm_{sm}.cubin");
            let output = Command::new(assembler)
                .arg(format!("--gpu-name={arch}"))
                .arg(out.join(ptx))
                .arg("-o")
                .arg(out.join(&name))
                .output()
                .expect("ptxas");
            assert!(
                output.status.success(),
                "ptxas {arch}: {} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            entries.push_str(&format!(
                "(({},{}),include_bytes!(\"{name}\")),\n",
                sm / 10,
                sm % 10
            ));
        }
    }
    entries.push_str("]\n");
    fs::write(out.join("cuda_images.rs"), entries).unwrap();
}

fn cuda(files: &[syn::File], out: &Path) {
    let toolkit = PathBuf::from(env::var_os("CUDA_PATH").expect("CUDA 13.2 SDK required"));
    let math = nvvm::math(&toolkit);
    fs::write(out.join("math.ptx"), &math).unwrap();
    for (matrix, mx) in [(false, false), (true, false), (true, true)] {
        let (package, arch, target, image_name) = if mx {
            ("moenet_matrix120a", "sm_120a", "sm_120a", "matrix120a.ptx")
        } else if matrix {
            ("moenet_matrix", "sm_80", "sm_80", "matrix.ptx")
        } else {
            ("moenet_kernels", "sm_75", "sm_61", "segment.ptx")
        };
        let dir = out.join(package);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("Cargo.toml"),format!("[package]\nname=\"{package}\"\nversion=\"0.0.1\"\nedition=\"2021\"\n[lib]\npath=\"lib.rs\"\n[workspace]\n")).unwrap();
        let src = cuda_source::assemble(files, matrix, mx);
        fs::write(dir.join("lib.rs"), src).unwrap();
        let cache = env::var_os("MOENET_PTX_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| out.join("nvptx"));
        let ptx = out.join(format!("{package}.ptx"));
        let ptx_version = if mx { "88" } else { "80" };
        let mut compiler = Command::new("rustup");
        compiler.args(["run", "nightly-2026-08-12", "cargo", "rustc"]);
        // Permit fetching the pinned nightly's build-std crates only when
        // bootstrapping a fresh builder. Normal builds remain offline.
        if env::var("MOENET_FETCH_CORE").as_deref() != Ok("1") {
            compiler.arg("--offline");
        }
        let result = compiler
            .args([
                "--release",
                "--target",
                "nvptx64-nvidia-cuda",
                "-Zbuild-std=core",
                "--manifest-path",
            ])
            .arg(dir.join("Cargo.toml"))
            .args(["--target-dir"])
            .arg(cache)
            .arg("--")
            .arg(format!("--emit=asm={}", ptx.display()))
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env_remove("RUSTC")
            .env_remove("RUSTDOC")
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .env_remove("RUSTC_WRAPPER")
            .env_remove("RUST_SRC_PATH")
            .env_remove("RUSTUP_TOOLCHAIN")
            .env_remove("CLIPPY_ARGS")
            .env(
                "RUSTFLAGS",
                format!("-Ctarget-cpu={arch} -Ctarget-feature=+ptx{ptx_version} -Cpanic=abort"),
            )
            .output()
            .unwrap();
        if !result.status.success() {
            panic!(
                "Rust PTX compiler: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        let rust = fs::read_to_string(&ptx).unwrap();
        let version = if mx { "8.8" } else { "8.0" };
        let mut image = format!(".version {version}\n.target {target}\n.address_size 64\n");
        // Only these three single-precision libdevice functions may be linked.
        // Emit definitions before callers and discard the matching prototypes.
        image.push_str(&math[math.find(".visible .func").unwrap()..]);
        image.push('\n');
        let mut decl = false;
        for l in rust.lines() {
            if let Some(sig) = l.strip_prefix(".extern .func ") {
                if sig.ends_with("panic_const_div_by_zero")
                    || sig.ends_with("panic_const_rem_by_zero")
                {
                    // A zero denominator is an invalid launch. Trap on the GPU
                    // instead of depending on a host Rust panic runtime.
                    image.push_str(&format!(
                        ".func {sig}(.param .b64 location) .noreturn {{ trap; }}\n"
                    ));
                } else {
                    assert!(
                        ["native_expf", "native_tanhf", "native_log1pf"]
                            .iter()
                            .any(|name| sig.ends_with(name)),
                        "unrecognized symbol {sig}"
                    );
                }
                decl = true;
            }
            if decl {
                if l.contains(';') {
                    decl = false;
                }
                continue;
            }
            if !l.starts_with(".target")
                && !l.starts_with(".version")
                && !l.starts_with(".address_size")
            {
                image.push_str(l);
                image.push('\n');
            }
        }
        assert!(
            !decl && image.contains(".entry attn_cache(") && !image.contains(".shared .align"),
            "unresolved PTX or static shared allocation"
        );
        assert_eq!(image.contains("mma.sync.aligned.m16n8k32"), matrix);
        if !matrix {
            // Before Volta the engine runs only these, see convergence.rs.
            let (mut proven, mut open) = (vec![], vec![]);
            for (name, verdict) in convergence::entries(&image, convergence::facts) {
                match verdict {
                    Ok(()) => proven.push(format!("({name:?}, &{:?})", convergence::facts(&name))),
                    Err(reason) => open.push(format!("{name}: {reason}")),
                }
            }
            assert!(proven.len() > 70, "no proof for sm_61: {open:#?}");
            fs::write(out.join("sm61.rs"), format!("&[{}]", proven.join(", "))).unwrap();
            fs::write(out.join("sm61-open.txt"), open.join("\n")).unwrap();
        }
        fs::write(out.join(image_name), image).unwrap();
    }
    cuda_images(&toolkit, out);
}
fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let files = cuda_source::FILES.map(|name| {
        let file = format!("src/{name}.rs");
        println!("cargo:rerun-if-changed={file}");
        syn::parse_file(&fs::read_to_string(file).unwrap()).unwrap()
    });
    for f in [
        "build.rs",
        "convergence.rs",
        "cuda_source.rs",
        "nvvm.rs",
        "nvidia.rs",
        "float_cuda.rs",
        "matrix.rs",
        "attention_near.rs",
        "attention_cuda.rs",
        "attention_find.rs",
        "recurrent_cuda.rs",
        "ggml_attention.rs",
        "ggml_gate.rs",
        "ggml_mx120.rs",
        "bundle.rs",
        "matrix_wide.rs",
        "dot_cuda.rs",
        "portable.rs",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    for var in [
        "CUDA_PATH",
        "MOENET_CUDA_AOT",
        "MOENET_PTXAS_SM61",
        "MOENET_PTX_CACHE",
        "MOENET_FETCH_CORE",
        "ROCM_PATH",
        "MOENET_HIP_TARGET",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    for (target, shader, enabled) in [
        ("intel", "intel_matrix.cl", cfg!(feature = "intel")),
        ("metal", "apple_matrix.metal", cfg!(feature = "metal")),
        ("hip", "amd_matrix.cl", cfg!(feature = "hip")),
    ] {
        println!("cargo:rerun-if-changed={shader}");
        let filename = if target == "metal" {
            "segment.metal".into()
        } else {
            format!("{target}.cl")
        };
        let mut source = portable::generate(target, &files);
        if enabled {
            source.push('\n');
            source.push_str(&fs::read_to_string(shader).expect("native matrix shader"));
            if target == "metal" {
                for kernel in ["apple_packed.metal", "apple_tensor.metal"] {
                    println!("cargo:rerun-if-changed={kernel}");
                    source.push_str(&fs::read_to_string(kernel).expect("Apple shader"));
                }
            }
            if target == "intel" {
                for kernel in ["intel_packed.cl", "intel_mixer.cl"] {
                    println!("cargo:rerun-if-changed={kernel}");
                    source.push_str(&fs::read_to_string(kernel).expect("Intel shader"));
                }
            }
            if target == "hip" {
                for kernel in [
                    "amd_pack.cl",
                    "amd_dot.cl",
                    "amd_dense.cl",
                    "amd_wide.cl",
                    "amd_attention.cl",
                    "amd_online.cl",
                    "amd_index.cl",
                    "amd_near.cl",
                    "amd_recurrent.cl",
                    "amd_expert.cl",
                    "amd_router.cl",
                    "amd_gate.cl",
                    "amd_verify.cl",
                    "amd_halves.cl",
                    "amd_fold.cl",
                ] {
                    println!("cargo:rerun-if-changed={kernel}");
                    source.push('\n');
                    source.push_str(&fs::read_to_string(kernel).expect("native AMD shader"));
                }
            }
        }
        fs::write(out.join(filename), source).unwrap();
    }
    // Kernels for CUDA alone. They call the shared helpers above.
    let wide = cuda_source::CUDA_FILES.map(|name| {
        let file = format!("src/{name}.rs");
        println!("cargo:rerun-if-changed={file}");
        syn::parse_file(&fs::read_to_string(file).unwrap()).unwrap()
    });
    if cfg!(feature = "cuda") {
        cuda(&[&files[..], &wide[..]].concat(), &out);
    }
    #[cfg(feature = "hip")]
    {
        println!("cargo:rerun-if-changed=amd.rs");
        let targets =
            env::var("MOENET_HIP_TARGET").expect("select one or more comma-separated gfx targets");
        let mut seen = std::collections::BTreeSet::new();
        let mut images = String::from("&[\n");
        for arch in targets.split(',').map(str::trim) {
            assert!(
                arch.starts_with("gfx")
                    && arch.bytes().all(|b| b.is_ascii_alphanumeric())
                    && seen.insert(arch),
                "invalid or repeated AMD target"
            );
            let name = format!("hip-{arch}.hsaco");
            amd::compile(&out.join("hip.cl"), &out.join(&name), arch);
            images.push_str(&format!("include_bytes!(\"{name}\"),\n"));
        }
        images.push_str("]\n");
        fs::write(out.join("hip_images.rs"), images).unwrap();
    }
}
