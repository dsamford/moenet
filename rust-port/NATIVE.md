# Native hardware handoff

**For the independent Rust segment worker, start with [DEVICE.md](DEVICE.md).** This older handoff describes the separate operators, the C++ ABI comparator, and the steps for building pinned reference binaries. Its release paths and feature matrix apply to those artifacts.

The latest reviewed mainline is `5301a24514d253768b85091cf24d1364d3e3e22e`. [PR #65](MAINLINE.md) changed phase calibration after the GPU measurements. The backend tree and C++ worker inputs are identical to the native library pin below. The transfer builds include the planner correction. Treat the GPU measurements as evidence for the builds identified here.

## What runs

Start with a separate checkout at `b29265ecdd7b9a0e8cfca670478910af71622c87` and the local `rust-port/` tree. The Git object `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88` must also be available for the mainline build. Extract the handoff only in a clean checkout that has no existing port or `bin` directory. Verify `SHA256SUMS` from its root. The Windows and Linux x86-64 executables are for local tests. Rebuild from the locked sources for other systems. Supply the trusted GPU runtimes, model files and freshly built native reference yourself. No registration, listener, deployment or service restart is needed.

There are two distinct tests.

1. **Independent operators.** Rust owns allocation, dispatch, grouping, validation and result ordering. PTX, HIP, OpenCL C and Metal shaders run the projection pair. An unsupported request fails. The [CUDA decoder](CUDA.md) also uses these GPU experts in local and split Nano and Flash inference. Other independent backends currently exercise resident operators only. The cross-device suite covers MXFP4, Q8_0 (INT8) and FP16 weights. FP16 retains the wider activation and accumulation contract.
2. **Mainline segment integration.** [moenet-native](native-worker/src/main.rs) is a Rust file worker for real checkpoints, contiguous GPU stages, persistent state, explicitly assigned expert helpers and exact replay. Its native device implementation is the reviewed Moenet C++ GPU library loaded through the [versioned ABI](native-worker/src/abi.rs). That dependency preserves the mainline attention, recurrence, router and resident execution paths during migration. Both sides of the segment differential share it. It cannot independently validate that library's math. CPU embedding lookup runs when the first block is zero. An explicit `logits` request uses the Rust CPU readout. There is no CPU substitution for a GPU stage.

The current result is a partial migration. Keep existing deployments available. [Mainline changes](MAINLINE.md), [earlier hardware audit](HARDWARE-PARITY.md), [grouped measurements](GROUPED.md) and [release gates](QUALIFICATION.md) record separate scopes.

## Device selection

The independent operator and mainline path names are separate. Match the physical device, compiler target and actual dispatch. Require an explicit path. Never use a CPU OpenCL device, software Vulkan, architecture override or a renamed fallback to qualify a board.

| Hardware | Independent operator | Mainline library target and path | Current evidence |
| --- | --- | --- | --- |
| GeForce RTX 5090, 5080 and RTX PRO 6000 Blackwell | CUDA `matrix` signed integer MMA or `direct` DP4A | `cuda 120a`, `matrix` | 5090 ran on Windows. Other boards pending |
| RTX 4090 and RTX 6000 Ada | Same | `cuda 89`, `matrix` | Device run pending |
| RTX 3090 and RTX A6000 | Same | `cuda 86`, `matrix` | Device run pending |
| Quadro RTX 6000 and Tesla P40 | CUDA `direct`, SM75 and SM61 | Outside this mainline segment path | Both offline assembled and disassembled, JIT and devices pending |
| Radeon AI PRO R9700 | HIP `matrix` WMMA or `dot`, wave32 | `hip gfx1201`, `matrix` or advertised dot | Linux code object and disassembly only |
| Instinct MI350X / MI355X | HIP `dot`, wave64 | `hip gfx950`, advertised `dot` or `dot-wave` | Linux code object and disassembly only |
| Arc Pro B50, B60, B70 | Intel OpenCL `matrix` DPAS or SIMD16 FMA for FP16 | `sycl intel_gpu_bmg_g21` or `intel_gpu_bmg_g31` as appropriate, `matrix` | Rust hosts built. Device compilation and tests pending |
| Apple M4 laptops | Metal `direct` or grouped `matrix` SIMD | `metal arm64`, `simd` | Host checks only |
| Apple M5 Max | Same independent Metal SIMD variants | `metal arm64`, `matrix` only when the library proves availability and reports a matrix unit, also test `simd` | Host checks only |

* The name RTX 6000 spans several generations. Check [NVIDIA compute capability](https://developer.nvidia.com/cuda/gpus) and [legacy devices](https://developer.nvidia.com/cuda/gpus/legacy). Use [the CUDA 12.9 legacy checks](cuda-driver/LEGACY.md) for Pascal. Test every ordinal separately. This worker excludes the separate experimental Blackwell FP4 math mode from exact qualification.
* [AMD GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) distinguish gfx1201 and gfx950. Evidence for the older MI50 gfx906 cannot validate MI350. The [HIP operator](hip-driver/README.md) checks its compiled target and wave size. The MI350 implementation has no MFMA performance claim.
* The B-series labels correspond to **Intel Arc Pro** Xe2 devices. Check E212, E211 and E223 respectively in [Intel's device table](https://dgpu-docs.intel.com/overview/support-matrix.html). Inspect the [OpenCL dispatch](intel-driver/README.md) and confirm DPAS in generated ISA. SYCL and OpenCL indices can differ.
* [Apple's feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) distinguish Apple9 and Apple10. The [standalone operator](metal-driver/README.md) follows the measured SIMD reuse approach, including tails. Its `matrix` mode groups jobs and uses SIMD broadcasts. Only the mainline library can use the newer [Metal tensor operations](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf). Recheck the GPU working set, shader compilation, opening self-test and thermal state per laptop.

## Build

Use Node 22+, Rust 1.97.1 and a fresh `CARGO_TARGET_DIR` under `.cache/`. Leave system compiler settings and all existing workers alone. For Windows follow the [repository build guide](../docs/windows-build.md). For example in PowerShell set `$env:CARGO_TARGET_DIR = Join-Path (Get-Location) ".cache/rust-$([guid]::NewGuid())"`. In Bash use `export CARGO_TARGET_DIR="$PWD/.cache/rust-$(uuidgen)"`. Prefer default CPU code generation for transferable executables.

```text
cargo +1.97.1 build --locked --release --manifest-path rust-port/Cargo.toml --all-features --example cuda_experts --example cuda_trace --bin moenet-reference
cargo +1.97.1 build --locked --release --manifest-path rust-port/native-worker/Cargo.toml
cargo +1.97.1 test --locked --release --manifest-path rust-port/native-worker/Cargo.toml
```

The fixture writer is `release/examples/cuda_experts`. Its `fixture` subcommand does not open a GPU. Build the other operators with the platform commands linked above. The HIP package has a different executable for each target. On macOS build the Metal operator and file worker locally. Use the same verified fixtures or build the fixture generator with `--features cuda --example cuda_experts`. The packaged Linux x86-64 binaries were built for GNU/Linux and require glibc 2.34 or later. If extraction drops execute bits, run `chmod +x bin/linux-x86_64/moenet-* bin/linux-x86_64/cuda_* bin/linux-x86_64/gfx*/moenet-hip-experts`.

For the reference and integration path use the [isolated builder](tests/native/build-pinned.mjs) from the repository root. Substitute one target from the table and a unique run ID.

```text
node rust-port/tests/native/build-pinned.mjs gpu-a cuda 120a
```

This uses `git archive` for the pinned backend and WAN sources and builds the library, segment worker and checker together under `.cache/gpu-a/cuda/`. Inspect `results/local/gpu-a/native-build.log` and `native.json`. The Windows CUDA build uses VS and a process-local `CUDA_PATH` pointing to CUDA 13.2. Linux CUDA needs the pinned toolkit container available to Docker. Linux HIP requires ROCm, SYCL requires the oneAPI environment and ocloc, and Metal requires an arm64 macOS terminal and Command Line Tools. The Windows SYCL build is experimental. Keep all artifacts from the same build together.

## Run in order

Record the actual Git revision, local patches, binary hashes, driver, compiler, GPU, PCI mapping, power state, CPU load and available memory before running. Confirm that no other user or resident worker needs the card. Automatic checks for NVIDIA are additional guards. On other vendors check the device with the vendor tools. Keep raw data in `results/local/`, review it before sharing, and use a new output ID for every run.

1. **Operator.** Select a native runner and compatible path. For example on CUDA use the same executable for both arguments. Change the runner to `moenet-hip-experts`, `moenet-intel-experts` or the Metal executable for other GPUs. The default sweep has 18 cases. For the first smoke run append `--family nano --dtype mxfp4 --rows 8`.

```text
node rust-port/tests/native/operator-check.mjs --id op-a --generator bin/windows-x86_64/cuda_experts.exe --runner bin/windows-x86_64/cuda_experts.exe --backend cuda --path matrix --device 0 --repeats 20
```

The [pinned vectors](tests/native/vectors.json) are input and output SHA-256 values from a real 5090 differential against the original checkout. A cross-vendor mismatch stops the sweep and keeps the fixture. Compare the first differing value against the unchanged native implementation on that same device before diagnosing it. Never regenerate the expected values to make a failure pass. Different reductions, subnormal handling and transcendental functions can affect bits.

2. **Native control.** Run the just-built `moenet-native-check --backend cuda --small --path matrix --threads 4` or the corresponding native backend/path. Run `moenet-native probe cuda ABSOLUTE_LIBRARY_PATH LIBRARY_SHA256`. Check the emitted JSON against the actual allocation and hardware. For the following examples create a local device JSON file with exact values from the probe and build. Use an absolute path and a trusted digest.

```json
{
  "backend": "cuda",
  "library": "D:/path/to/moenet_cuda.dll",
  "sha256": "replace-with-64-hex-digits",
  "index": 0,
  "arch": "sm_120",
  "product": "NVIDIA GeForce RTX 5090",
  "path": "matrix",
  "budget_mib": 10240
}
```

Include `pci` in domain:bus:device.function form if more than one card is visible or planned. Binding requires the backend location API. Verify at least 2 GiB of free headroom above budget, or 2,560 MiB for the NVIDIA comparison. If reported free memory is unknown, check headroom externally. On unified memory systems stay below the observed working-set limit. Preflight estimates and reported allocations are both checked.

3. **Segment.** Use the pinned full Nano or three ordered [Flash files](../docs/mistral-5-flash.md), and pass the reference executable from the same directory as the device library. Each command below takes actual paths in place of the capitalized arguments. For Flash, also supply `flash-layer-01.gguf` from the verified `0ae3ff0` split. The [offline splitter](../tools/flash-split.mjs) can prepare the full split in a new directory if the site has only the originals. The test checks the 6,232,566,400-byte layer and pins its SHA-256 to `ab78ebd21d957dd7ecdc90a72f006e97524d3db17baf4c76ea9b95ce7f970ce8`.

```text
node rust-port/tests/native/segment-diff.mjs nano-a RUST_WORKER DEVICE.json NANO_GGUF FORK_WORKER
node rust-port/tests/native/segment-diff.mjs flash-a RUST_WORKER DEVICE.json FLASH_1 FORK_WORKER FLASH_2 FLASH_3 FLASH_LAYER_01
```

The [differential](tests/native/segment-diff.mjs) checks pinned files, 33 deterministic input rows, two 16-row tiles plus a tail, reset, and rollback of up to seven rows per tile. Nano uses blocks 3 and 4 with RDG3. Flash uses block 3 with RDG4 and the per-layer switch. The split joins 30 tensors across the source files. Rust checks all three original shards. The control receives exactly the original residual frames. Compare every output bit. Rerun with `MNB_EXPERT_TIMING=0` for recorder counts where supported, then `MOENET_EXPERT_OVERLAP=1` on CUDA and HIP for measured branch overlap against the serial control. After a failed control, `--control-from PRIOR_RUN` explicitly reuses an earlier successful Rust output after matching the plan, input, program digest and both replay hashes. Record that as a retained sample. A fresh run is required for timing.

4. **Local chains and helpers.** Inspect the generated `plan.json`. Use `moenet-native run PLAN.json NEW_OUTPUT.f32` with locally trusted plans, library dependencies and immutable checkpoints only. Extend `stages` with contiguous half-open ranges up to 40 for Nano or 52 for Flash. Use a distinct physical device per owner or helper. For a nonzero first block, supply `input` with an absolute `file` and `sha256` covering exactly one little-endian binary32 residual per row, feature and stream. Remove `input` at block zero. Supply 1–4096 valid `tokens`, `tile` from 1–16, and optional `logits: true` only at the final block. For a helper add `"helpers":[{"device":{...},"blocks":{"3":[511,3,1]}}]` to the owning stage. Each ID must belong to a single helper per block. Use devices exporting the corresponding pool and placement APIs. Check nonzero `helper_jobs` and compare against the same run without helpers. The [callback implementation](native-worker/src/pool.rs) preserves logical slots and submits all participating helpers before waiting. The owning segment is destroyed before its callback state. Failures invalidate the run. Discard partial files after any nonzero exit.

5. **Acceptance.** Repeat with changed routes, low reuse, mixed devices, PCI reorder and a missing helper. Test forced logits, greedy IDs, perplexity and a known-answer probe using the [quality procedure](GROUPED.md). Repeat Flash through at least 256 positions before claiming the longer trace. Separate upload, process cold, disk cold and steady-state trials. Alternate order and keep the quiet gates. Validate LAN and WAN independently, including loss, cancellation, retries and resumption. The file worker does not implement a live network server.

## Evidence from this checkout

The on-device host was Windows x64, Ryzen 9 9950X3D with 32 logical CPUs, RTX 5090 device 0, driver 610.88, Rust 1.97.1, MSVC 14.44.35207 and nvcc 13.2.51 with SM120a. The original deployment was untouched. The separate native checker passed 146/146 small matrix checks on mainline `69345d1`. On that build both serial and overlap Nano runs matched. Rebuilding at `e6b5e0e` and repeating overlap matched the serial control on **304,128 binary32 residuals**, SHA-256 `4edc8d4be65c387f73c63f648166acdb793ddc7504cb2f6f6dfe904d087ca72a`. The recorder checked 66 distinct block-position route lists and 18 timed windows. No helper participated. CPU usage during the latter Rust run was 99.7%. These are correctness observations.

**Flash block 3** matched all **557,568 binary32 residuals** against the `e6b5e0e` serial CUDA matrix control, SHA-256 `2d44359f8b2b1cd7a992dde92b2f12fb9d90dc4a14b16d2a06fa17f0bd701f15`. The portable Rust worker checked all three source files, 33 route lists and nine timed windows with overlap enabled, no helpers and 99.9% CPU load. The first control attempt supplied only source shard 1 and failed to find `blk.3.attn_norm.weight`. The corrected control used the authenticated layer split and the retained Rust output, checking both replay digests. The layer's device allocations agreed at 6,213,381,252 bytes of weights, 5,242,880 bytes of state and 34,414,852 bytes of scratch. This is a segment test using deterministic synthetic residuals. See [quality results and the incomplete Flash trace](GROUPED.md) for model-level coverage.

The portable Windows build repeated the Nano differential, and all 18 standalone CUDA operator cases matched the frozen outputs. The final transfer builds remap development paths. On those binaries Nano repeated the exact segment digest and the Flash MXFP4 case (8 rows, 8 jobs per row, 15 experts) reproduced the golden operator output with 256 jobs reported through grouped IMMA over four calls. The full Flash segment run preceded path remapping. The Linux fixture writer reproduced the Nano MXFP4 input (8, 8, 15) byte for byte. Linux x86-64 and Windows x86-64 hosts passed all four worker tests. No Linux GPU result is implied.

The Windows all-feature Rust library passed 175 tests after the #65 update. Six gated tests were skipped in that pass. All six, including the checkpoint and device checks, passed in a separate run before the final planner changes. Verus reported **133 verified, zero errors** with `--no-cheating`. These are host invariants. FFI, shader math, I/O and device scheduling require differential tests. The independent host checks passed for HIP (6), Intel (7), Metal (5) and the file worker (4). The HIP Linux release images contain native dot instructions on gfx950 and WMMA and dot on gfx1201. Neither AMD hardware nor Intel or Apple shader execution was available. The Node harness checks passed 16 tests, including rejection of inconsistent device and dispatch reports. The first repository run with Node 22.23.2 passed 755 tests, skipped one platform fixture and failed one retry-timing case under saturated CPU load. The affected file passed in isolation. A second `npm.cmd test` run passed 745 with zero failures and 12 skips. Eleven of those were missing a compiler on PATH. A process-local Visual Studio rerun of those files plus the timing file passed 58 tests with no skips. The Linux-specific fixture remained skipped on Windows. Local records are in `results/local/rust-pt9/`, `results/local/rust-pt10/` and `results/local/pt10-*/`.
