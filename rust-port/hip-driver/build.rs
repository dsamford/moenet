//! Build only AMD device code. A host-only build can validate the fixture ABI
//! without ROCm, but cannot dispatch kernels or silently use a CPU substitute.
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/experts.hip");
    for name in ["MOENET_HIP_TARGET", "HIPCC", "ROCM_PATH"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let image = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("experts.hsaco");
    let Some(target) = env::var_os("MOENET_HIP_TARGET") else {
        println!("cargo:rustc-env=MOENET_HIP_ARCH=none");
        fs::write(image, []).unwrap();
        return;
    };
    let arch = target.to_str().expect("invalid target");
    assert!(
        matches!(arch, "gfx1201" | "gfx950"),
        "set MOENET_HIP_TARGET to gfx1201 or gfx950"
    );
    let compiler = env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into());
    let mut cc = Command::new(&compiler);
    if PathBuf::from(&compiler)
        .file_stem()
        .and_then(|f| f.to_str())
        .is_some_and(|s| s.starts_with("clang"))
    {
        cc.args(["--no-default-config", "-x", "hip", "--offload-device-only"]);
        if let Ok(root) = env::var("ROCM_PATH") {
            cc.arg(format!("--rocm-path={root}"));
        }
    } else {
        cc.arg("--genco");
    }
    let status = cc
        .arg(format!("--offload-arch={arch}"))
        .args([
            "--no-gpu-bundle-output",
            "-O3",
            "-std=c++17",
            "-fhip-fp32-correctly-rounded-divide-sqrt",
            "-fno-gpu-flush-denormals-to-zero",
            "-ffp-contract=off",
            "src/experts.hip",
            "-o",
        ])
        .arg(&image)
        .status()
        .expect("HIPCC must name hipcc or ROCm clang++");
    assert!(status.success(), "HIP device compilation failed");
    assert!(
        fs::read(image).unwrap().starts_with(b"\x7fELF"),
        "expected a native AMDGPU code object"
    );
    println!("cargo:rustc-env=MOENET_HIP_ARCH={arch}");
}
