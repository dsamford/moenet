# Intel Arc Pro XMX and SIMD16 expert pairs

Standalone Rust host for a resident bank of Nano or Flash MXFP4, Q8_0 and FP16 experts on x86-64 Linux and Windows. [The kernels](src/expert.cl) run through the installed Intel OpenCL compiler. In both `matrix` and `direct` modes, MXFP4 and Q8_0 use native signed DPAS while FP16 weights use native SIMD16 binary32 FMA and subgroup shuffles. There is no CPU, scalar or DP4A path, no dependency on SYCL or the C++ worker and no automatic device substitution.

**Status.** The Windows release host builds. Seven host tests pass. Rust 1.97.1 also checked the Linux host. There was no Intel kernel compiler or physical Arc Pro qualification in this environment. The kernel source, generated machine code, native results, byte parity and timings all require external validation. This is one routed operator with predetermined IDs. Router decisions, aggregation, worker transport, model quality and full-checkpoint performance remain outside its scope.

## Hardware and arithmetic

The zero-based device index counts Intel OpenCL GPUs reporting vendor `8086` and a supported PCI device ID. Intel lists Arc Pro B50 as `E212`, B60 as `E211` and B70 as `E223`, all Xe2 Battlemage. [Intel GPU support matrix](https://dgpu-docs.intel.com/overview/support-matrix.html). This order can differ from SYCL or launcher ordinals. Confirm the printed model, selected PCI ID and driver before comparing.

[The host](src/api.rs) checks each kernel's [compiled subgroup size](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_required_subgroup_size.html) of 16. The signed paths additionally require [Intel DPAS](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_device_attribute_query.html) and a minimum supported size of 16. FP16 requires Intel subgroup shuffles. It also requires native binary32 denormals, Inf/NaN, round-to-nearest, FMA and correctly rounded division. OpenCL C 3.0 compilation uses `-cl-fp32-correctly-rounded-divide-sqrt` and disables implicit contraction. The driver loads only the system OpenCL library on Windows. Linux requires a trusted library search path and ICD installation.

1. Rust validates the [CUDA fixture](../tests/native/CUDA.md), groups job slots by expert, then partitions the bank into whole pairs below the smaller of the device allocation limit and 2 GiB. For coded weights the GPU uses one staging pair and reorders GGUF blocks into 16-column tiles with separate code and scale planes. FP16 pairs go directly to their final bank offsets in original row-major order. Total device memory is checked before allocation. Available VRAM must still be verified independently.
2. For `path=DPAS-S8-N16-K32`, each GPU subgroup quantizes 32 values. Each lane contributes two adjacent signed bytes per activation row as a `short`. For each weight column, it supplies 32 signed bytes in eight 32-bit words. The [Intel matrix extension](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) defines `intel_sub_group_i8_i8_matrix_mad_k32` with these precise operand types for SIMD16. Every lane participates. Each block uses a fresh integer accumulator, followed by a rounded scale product and one binary32 FMA in block order.
3. For `path=SIMD16-F16-F32-FMA-XOR`, one subgroup computes one output feature for M jobs. Work item `l` holds the two independent binary32 accumulators corresponding to CUDA lanes `l` and `l+16`. Weights are widened exactly, including binary16 subnormals. Both chains read binary32 activations with stride 32 and accumulate explicit binary32 FMA in column order. Each half uses [Intel XOR shuffles](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroups.html) at offsets 1, 2, 4 and 8. Lane zero adds its two halves to reproduce the offset-16 step in the [CUDA reference](../tests/native/CUDA.md). No activation packing or FP16 matrix operations occur on this path.
4. `direct` uses M=1. `matrix` selects M=1, 2, 4 or 8 from the busiest expert, reusing weights across jobs. Partial tiles repeat a valid source and suppress padded stores. Each projection returns to original slot order. The up projection applies the CUDA-style clamped squared tanh. The small-input polynomial follows the Rust CUDA reference. Larger values use Intel `exp2` and division, whose results may differ from NVIDIA approximate instructions. Strict byte checks remain necessary.
5. A single in-order queue orders all stages. The host checks finite products, unwritten output slots, 64-byte output guards, command errors and every warm replay against the first result.

The fork review used `69345d18391bcd6898f3f4522d4e97df56bccff1`. Inspect `git show 69345d1:runtime/backend/sycl/matrix.hpp` for the Xe2 signed 32-input XMX products and `git show 69345d1:docs/native-sycl.md` for allocation splitting and device history. The implementation here adds shared expert weights across up to eight routed jobs. The historical SYCL measurements apply to the fork only.

## Physical qualification

Use a trusted Intel GPU OpenCL ICD and current Intel graphics compiler on the target. Require low CPU and GPU utilization and sufficient dedicated memory. Leave active workers running undisturbed. Keep all artifacts private under `results/local/`. On Linux, from the repository root with Rust 1.97.1 installed, run the following.

```sh
set -eu
id="intel-$(date +%Y%m%d-%H%M%S)-$$"
export CARGO_TARGET_DIR="$PWD/.cache/$id"
logs="$PWD/results/local/$id"
mkdir -p "$logs"
manifest=rust-port/intel-driver/Cargo.toml
git rev-parse HEAD > "$logs/revision.txt"
git status --short -- rust-port/intel-driver runtime/backend >> "$logs/revision.txt"
sha256sum rust-port/intel-driver/src/*.rs rust-port/intel-driver/src/*.cl >> "$logs/revision.txt"
rustc +1.97.1 -vV > "$logs/platform.txt"
clinfo > "$logs/clinfo.txt"
cargo +1.97.1 test --locked -j 1 --manifest-path "$manifest"
cargo +1.97.1 build --locked -j 1 --release --manifest-path "$manifest"
exe="$CARGO_TARGET_DIR/release/moenet-intel-experts"
"$exe" --help
```

```text
moenet-intel-experts nano|flash matrix|direct ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [DEVICE [mxfp4|q8_0|f16]]
```

The defaults are device 0 and MXFP4. Use 1–16 rows, 1–10 jobs per row, `USED` through 512 experts and 1–100000 warm calls. The expected output is little-endian binary32 in `[ROWS, USED, latent]` order. Use fresh output paths each time.

Generate a matched input and oracle output on the CUDA comparison host. Here `$rust` is the [Rust fixture generator](../examples/cuda_experts.rs) built with the `cuda` feature and `$fork` is the [unchanged CUDA oracle adapter](../tests/native/CUDA.md). Use the same bytes on the Intel target.

```powershell
& $rust fixture flash 8 10 12 "$logs/flash.bin" q8_0
& $fork flash matrix 8 10 12 20 "$logs/flash.bin" "$logs/expected.f32" 0 q8_0
Get-FileHash "$logs/flash.bin", "$logs/expected.f32"
```

After verifying the copied files' hashes on the target, run an isolated test for each path and compare every byte.

```sh
sha256sum "$logs/flash.bin" "$logs/expected.f32"
for mode in direct matrix; do
    "$exe" flash "$mode" 8 10 12 20 "$logs/flash.bin" "$logs/$mode.f32" 0 q8_0 \
        > "$logs/$mode.csv" 2> "$logs/$mode.log"
done
cmp "$logs/direct.f32" "$logs/matrix.f32"
cmp "$logs/expected.f32" "$logs/matrix.f32"
```

Repeat independently for both families, all three formats and all three cards, including 1, 2, 3, 4, 5, 8, 15 and 16 rows, no reuse, rotated IDs, partial groups and multiple allocations where memory permits. To test FP16, use `f16` for fixture generation, CUDA and both Intel commands with fresh file names. Verify `path=SIMD16-F16-F32-FMA-XOR` in the log. Check `project_f16` assembly for binary32 FMA chains and ordered shuffles, and `project` for signed DPAS. Capture a separate [Intel graphics compiler shader dump](https://github.com/intel/intel-graphics-compiler/blob/master/documentation/shader_dumps_instruction.md). Record the compiler and driver versions, device, shape, hashes, CPU and GPU load and thermal state. A matching replay alone cannot establish the generated instruction path or CUDA equivalence.

Alternate process order and compare like-for-like wall time on one card with dumps disabled. `load_ns` includes opening the ICD, planning, compilation, allocation, reading the bank and tiling coded weights. The fixture tail is checked before loading. `first_ns` and `warm_ns` include input transfer, both projections, packing where applicable, output readback and guard checks. Replay comparison and output files are excluded. The CUDA oracle groups each call and excludes file reads from load. Its absolute timings have different measurement boundaries.
