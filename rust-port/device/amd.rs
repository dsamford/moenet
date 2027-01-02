//! Compile the generated OpenCL C directly to a HIP-loadable AMDGPU ELF.
//! No HIP C++ compiler, OpenCL ICD or Moenet backend is used for this target.
#[path = "../amd_targets.rs"]
mod targets;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};
use targets::{Isa, TARGETS};

pub fn compile(input: &Path, output: &Path, target: &str) {
    println!("cargo:rerun-if-changed=../amd_targets.rs");
    let arch = TARGETS
        .iter()
        .find(|t| t.name == target)
        .unwrap_or_else(|| panic!("unsupported AMD GPU target {target}"));
    let (machine, wave) = (arch.machine, arch.wave());
    let root = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let root = root
        .canonicalize()
        .expect("set ROCM_PATH to a ROCm SDK root");
    let clang = ["lib/llvm/bin/clang", "llvm/bin/clang"]
        .map(|path| root.join(path))
        .into_iter()
        .find(|file| file.is_file())
        .expect("ROCm clang not found");
    println!("cargo:rerun-if-changed={}", clang.display());
    let objdump = clang.with_file_name("llvm-objdump");
    println!("cargo:rerun-if-changed={}", objdump.display());
    let mut compiler = Command::new(clang);
    compiler
        .args(["--no-default-config", "-target", "amdgcn-amd-amdhsa"])
        .arg(format!("-mcpu={target}"))
        .arg(format!("--rocm-path={}", root.display()))
        .args([
            "-x",
            "cl",
            "-cl-std=CL2.0",
            "-cl-uniform-work-group-size",
            "-cl-fp32-correctly-rounded-divide-sqrt",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Xclang",
            "-fdenormal-fp-math-f32=ieee",
            "-O3",
            "-mcode-object-version=5",
        ]);
    if wave == 32 {
        compiler.arg("-mno-wavefrontsize64");
    }
    let status = compiler
        .arg(input)
        .arg("-o")
        .arg(output)
        .status()
        .expect("cannot run ROCm clang");
    assert!(status.success(), "ROCm OpenCL C build failed for {target}");
    let image = fs::read(output).expect("read AMDGPU code object");
    let src = fs::read_to_string(input).expect("read generated OpenCL source");
    let count = src
        .lines()
        .filter(|line| line.trim_start().starts_with("MN_ENTRY void "))
        // Count only entries that survive the architecture guards.
        .filter(|line| {
            let name = line.trim_start().trim_start_matches("MN_ENTRY void ");
            let only_gfx1201 = ["amd_", "resid_turn(", "half_write_read(", "half_norm_pack("];
            target == "gfx1201" || !only_gfx1201.iter().any(|n| name.starts_with(n))
        })
        .filter(|line| {
            let missing = if arch.has_matrix() {
                "MN_ENTRY void dot_"
            } else {
                "MN_ENTRY void matrix_project("
            };
            !line.trim_start().starts_with(missing)
        })
        .count();
    assert!(
        count > 0
            && image.len() >= 64
            && &image[..9] == b"\x7fELF\x02\x01\x01\x40\x03"
            && image[16..20] == [3, 0, 0xe0, 0]
            && image[48] == machine,
        "bad {target} image"
    );
    // Pinned ROCm v5 MessagePack layout. Exactly two 64-bit device pointers
    // and one by-value 128-byte record at offset 16. Reject extra implicit
    // OpenCL arguments, a stale three-pointer ABI and private stack copies.
    let args = b".args\x93\x85\xae.address_space\xa6global\xa7.offset\x00\xa5.size\x08\
        \xaa.type_name\xa5uint*\xab.value_kind\xadglobal_buffer\
        \x86\xae.address_space\xa6global\xa9.is_const\xc3\xa7.offset\x08\xa5.size\x08\
        \xaa.type_name\xa5uint*\xab.value_kind\xadglobal_buffer\
        \x84\xa7.offset\x10\xa5.size\xcc\x80\xaa.type_name\xadmn_parameters\
        \xab.value_kind\xa8by_value";
    assert_eq!(
        image.windows(args.len()).filter(|v| v == args).count(),
        count,
        "wrong HSA argument layout for {target}"
    );
    for (key, value) in [
        (b".kernarg_segment_size".as_slice(), b"\xcc\x90".as_slice()),
        (b".kernarg_segment_align", &[8]),
        (b".wavefront_size", &[wave]),
        (b".private_segment_fixed_size", &[0]),
        (b".sgpr_spill_count", &[0]),
        (b".vgpr_spill_count", &[0]),
    ] {
        let records = image
            .windows(key.len() + value.len())
            .filter(|v| v.starts_with(key));
        assert_eq!(
            records.clone().count(),
            count,
            "missing AMD kernel metadata"
        );
        assert!(
            records.into_iter().all(|v| &v[key.len()..] == value),
            "incorrect AMD kernel ABI/wave size or register spill for {target}: {}",
            String::from_utf8_lossy(key)
        );
    }
    // Check each entry in isolation. Finding a dot or matrix instruction in
    // some other kernel in the bundle is insufficient.
    let symbols = if !arch.has_matrix() {
        "--disassemble-symbols=quant_project,dot_dense,dot_expert"
    } else if target == "gfx1201" {
        "--disassemble-symbols=quant_project,matrix_project,amd_dense,amd_dense_joined,amd_dense_wide,amd_joined_wide,amd_vocab_short,amd_dense_ahead,amd_joined_ahead,amd_expert_ahead,amd_expert_pack,amd_expert_many,amd_dense_fold,amd_expert_fold"
    } else {
        "--disassemble-symbols=quant_project,matrix_project"
    };
    let disassembly = Command::new(objdump)
        .args([symbols, "--no-show-raw-insn"])
        .arg(output)
        .output()
        .expect("ROCm llvm-objdump is required for native ISA validation");
    assert!(disassembly.status.success(), "cannot inspect {target} code");
    let asm = String::from_utf8(disassembly.stdout).expect("AMD disassembly");
    let body = |name: &str| {
        let marker = format!("<{name}>:");
        let (_, entry) = asm
            .split_once(&marker)
            .unwrap_or_else(|| panic!("missing {target} {name}"));
        entry.split("\n\n").next().unwrap()
    };
    let signed = |line: &str| line.replace(' ', "").contains("neg_lo:[1,1,0]");
    // The packed kernels hold 15 rows of 64 products in their variants.
    let packed = [("dot_dense", 960), ("dot_expert", 960)];
    let entries = if arch.has_matrix() { &[][..] } else { &packed };
    for &(name, minimum) in [("quant_project", 1)].iter().chain(entries) {
        let mut dots = body(name)
            .lines()
            .map(str::trim_start)
            .filter(|l| l.starts_with("v_dot4"));
        assert!(
            dots.clone().count() >= minimum
                && dots.all(|l| l.starts_with("v_dot4_i32_i8 ")
                    || l.starts_with("v_dot4c_i32_i8 ")
                    || l.starts_with("v_dot4c_i32_i8_e32 ")
                    || (l.starts_with("v_dot4_i32_iu8 ") && signed(l))),
            "missing native signed packed dot instructions in {target} {name}"
        );
    }
    let (opcode, minimum) = match arch.isa {
        Isa::Dot32 | Isa::Dot64 => return,
        Isa::Mfma16 => ("v_mfma_i32_16x16x16i8", 2),
        Isa::Mfma32 => ("v_mfma_i32_16x16x32_i8", 1),
        Isa::Wmma3 | Isa::Wmma4 => ("v_wmma_i32_16x16x16_iu8", 2),
    };
    if target == "gfx1201" {
        for name in ["amd_expert_pack", "amd_expert_many"] {
            let mut pack = body(name)
                .lines()
                .map(str::trim_start)
                .filter(|l| l.starts_with(opcode));
            assert!(
                pack.clone().count() >= minimum && pack.all(signed),
                "missing signed WMMA pair in {name}"
            );
        }
        for name in [
            "amd_dense",
            "amd_dense_joined",
            "amd_dense_wide",
            "amd_joined_wide",
            "amd_vocab_short",
            "amd_dense_ahead",
            "amd_joined_ahead",
            "amd_expert_ahead",
            "amd_dense_fold",
            "amd_expert_fold",
        ] {
            let mut dense = body(name)
                .lines()
                .map(str::trim_start)
                .filter(|l| l.starts_with(opcode));
            assert!(
                dense.clone().count() >= 4 && dense.all(signed),
                "missing paired signed WMMA operations in {target} {name}"
            );
        }
    }
    let mut ops = body("matrix_project")
        .lines()
        .map(str::trim_start)
        .filter(|l| l.starts_with(opcode));
    assert!(
        ops.clone().count() >= minimum && (wave != 32 || ops.all(signed)),
        "missing native signed matrix instructions in {target} matrix_project"
    );
}
