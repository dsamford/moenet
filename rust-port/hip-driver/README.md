# Native AMD expert fixture operator

This standalone Rust executable owns device selection, memory, expert grouping, module launches and result checking. [experts.hip](src/experts.hip) compiles into one embedded AMDGPU code object. The executable links no fork library and runs no software kernel. A host-only build can run fixture tests and refuses inference.

## Native paths

| Target | Quantized projections | Reduction |
| --- | --- | --- |
| Radeon AI PRO R9700, `gfx1201` | `matrix` issues two signed 16×16×16 WMMA operations per 32-value block. `dot` uses signed vector dot products. | Wave32, eight ordered K shares for matrix and 16 for dot |
| Instinct MI350 series, `gfx950` | `dot` uses native signed four-byte dot products. Explicit `matrix` is rejected. | Wave64, 16 ordered K shares |

The supported devices follow [AMD’s architecture table](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html). [HIP module loading](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/hip_runtime_api/modules/module_management.html) uses the selected device and the code object compiled for that target. The first launch verifies target and wave width. The executable rejects `HSA_OVERRIDE_GFX_VERSION`.

The arithmetic reference is Moenet `69345d1`, especially `runtime/backend/hip/kernels.h` and the weight loader in `moenet_hip.hip`. MXFP4 and Q8_0 use GPU retiling, grouped latent reuse, a 32-value activation scale and clamped squared activation. The MXFP4 loader normalizes negative zero and rejects subnormal scales with nonzero codes as in the fork. FP16 uses widened weights and four FP32 FMA chains per eighth of K. Its diagnostic path is `fp16-fma` regardless of the accepted selector. Different reduction orders and device math make **matching HIP hardware, compiler, mode and format** essential for bit comparisons.

On Linux the worker re-execs once before HIP initialization to set both `HSA_USE_SVM=0` and `HSA_USERPTR_FOR_PAGED_MEM=0` together, as in Moenet `3e7f9c8`. If either key is present, including an empty value, both settings remain untouched. This affects only the worker process.

## Build and test

Build one executable per architecture with ROCm 7.1.1 on Linux x86-64. Use an unused cache directory. Rust loads `libamdhip64.so.7` dynamically. The ELF build below uses ROCm Clang directly. The build script also accepts `HIPCC=hipcc`.

```bash
export MOENET_HIP_TARGET=gfx1201  # or gfx950
export ROCM_PATH=/opt/rocm
export HIPCC="$ROCM_PATH/llvm/bin/clang++"
# Extracted ROCm packages can place LLVM under lib/llvm.
if [ ! -x "$HIPCC" ]; then HIPCC="$ROCM_PATH/lib/llvm/bin/clang++"; fi
export PATH="$(dirname "$HIPCC"):$PATH"
export CARGO_TARGET_DIR="$PWD/.cache/hip-$MOENET_HIP_TARGET-$RANDOM"
manifest=rust-port/hip-driver/Cargo.toml
cargo +1.97.1 test --locked --release -j1 --manifest-path "$manifest"
cargo +1.97.1 build --locked --release -j1 --manifest-path "$manifest"
```

Generate inputs using the existing [fixture writer](../examples/cuda_experts.rs). Check GPU availability first. Keep fixture files, diagnostics and outputs under `results/local/`. A fresh output file is required.

```text
moenet-hip-experts nano|flash matrix|dot ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [DEVICE [mxfp4|q8_0|f16]]
```

Rows are 1–16, fan-out 1–10, experts fan-out through 512, warm runs 1–100000, device ordinal defaults to 0 and format to MXFP4. Input order is up and down raw GGUF matrices for each expert, then little-endian latent floats and expert IDs in row-major order. Output is the unweighted little-endian FP32 product per job in original order. The worker rejects duplicate experts within one row, nonfinite inputs or outputs and any warm bit change. It reserves 2 GiB of free VRAM. `load_ns` includes streaming, validating and staging the matrices. `first_ns` and `warm_ns` include latent and group upload, both projections, synchronization and readback. Compare transfer boundaries before comparing timings.

## Evidence and limits

Windows x64 host tests and Linux x64 release builds used Rust 1.97.1 at `b29265ec` plus this local port. Six host tests passed in each configuration. Under WSL, AMD Clang 20 from ROCm 7.1.1 emitted seven wave64 kernels on gfx950 and nine wave32 kernels on gfx1201. All take a single 72-byte argument. Offline disassembly showed `v_dot4c_i32_i8` on gfx950 and `v_dot4_i32_iu8` plus `v_wmma_i32_16x16x16_iu8` on gfx1201. This checks compilation and kernel argument layout.

No AMD GPU was contacted in those checks. HIP driver loading, hardware differentials, performance and Windows HIP execution remain unqualified. Run both families on each real target with one-row, repeated, partial and full groups, compare every output bit to the untouched HIP path and record driver, architecture, CPU load and contention. The executable covers resident operators only. Checkpoint paging, model decode and distributed worker integration remain separate work.
