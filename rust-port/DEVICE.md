# Independent Nano and Flash GPU worker

See [matrix execution and whole-model comparisons](MATRIX.md) for the current hardware handoff. The optional `moenet-compare` binary is the only one of the two new executables that opens a pinned reference GPU library.

Use **`moenet-gpu`** for the Rust segment port. The entry point is [device/src/main.rs](device/src/main.rs). This is a local file worker for qualification. The pinned engine, service configuration and deployment stay separate. [moenet-native](native-worker/src/main.rs) remains available to reproduce historical comparisons through the fork ABI. The independent worker does not link or load that ABI, invoke a C++ executable, or accept a shared-library or shader filename in a plan.

## What runs where

[The graph](device/src/graph.rs) keeps each block's hyper-connections, recurrent convolutions, rank-one updates, attention caches, sparse index selection, routing, expert projections and weighted reduction on the selected GPUs. The same Rust functions describe both model geometries. The attention cache holds binary16 keys and values. The sparse path starts after 2,048 keys, including inside a tile. The router uses probability bias for Nano, logit bias for Flash and stable expert IDs for ties. Neither the shift to sparse attention nor the suffix replay may change preceding rows.

[The loader](device/src/stage.rs) admits contiguous ranges, counts scratch and persistent arrays and the actual assigned weight bytes on each device, and splits large tensors at whole expert boundaries. It validates SHA-256 on all input files for every run. Keep the files immutable for the entire process. The read-only Windows mapping avoids a second full tensor in host RAM. Other systems can need a full encoded tensor in host memory. The GPU graph uses resident weights. The CPU pager is a separate implementation.

* With one device per stage, only the residual arrays cross stage boundaries after load. At block zero, token embedding lookup is Rust on the host. An explicit `logits: true` at the last block invokes the Rust CPU readout. Leave it off to compare GPU residuals.
* [Split expert execution](device/src/split.rs) loads only the assigned up/down matrices on each helper. The owner holds the complement. A single logical expert has exactly one destination. The host reads IDs, copies latent bytes to active helpers and scatters product bytes to the owner. It submits active helpers before waiting for their products. The owner performs the numerical reduction in the original ten-slot order. Transfers currently use host memory. No peer-to-peer bandwidth or multi-card speedup is assumed.
* A failed device operation ends the run. There is no CPU execution path for a failed GPU block. Treat a file without both matching pass digests, a final `verified_replay` record and zero exit status as incomplete.

## Native code and its limits

[Build logic](device/build.rs) reads one set of typed Rust device functions. CUDA uses [Rust NVPTX](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html), device assembly intrinsics and three [NVIDIA libdevice](https://docs.nvidia.com/cuda/libdevice-users-guide/index.html) math functions linked at build time through NVVM. [The portable generator](device/portable.rs) translates the supported Rust subset into device shaders with explicit vendor primitives. These backends still require vendor compilers and drivers. The generated shader languages are OpenCL C and Metal Shading Language. A host C++ compiler and the Moenet C++ GPU libraries are unnecessary for this worker.

| Hardware | Segment path | Evidence for this port |
| --- | --- | --- |
| Tesla P40, Quadro RTX 6000 | `cuda direct`, signed packed dot | SM61 and SM75 assembled, no matrix instructions |
| RTX 3090, RTX A6000, RTX 4090, RTX 6000 Ada | `cuda direct` or `cuda matrix` | SM86 and SM89 assembled |
| RTX 5080, RTX 5090, RTX PRO 6000 Blackwell | Same | SM120 assembled, RTX 5090 physically tested |
| AMD MI50, RDNA with packed dot, CDNA, RDNA3 and RDNA4 | `hip` with architecture-specific dot, WMMA or MFMA | [Linux code object coverage](NATIVE-PREFILL.md) |
| Intel DG2, PVC, Battlemage and Lunar Lake | `intel` with native signed DP4A and qualified XMX | [Offline PCI ID and subgroup checks](NATIVE-PREFILL.md) |
| Apple M4 and M5 Max | `metal direct` or `metal matrix` using SIMD-group matrices or Metal 4 TensorOps | Rust cross-target checks and host simulation. Shader compilation, linking and dispatch need macOS |

A device without `path` uses `auto`: the matrix kernels where the card has them, otherwise the portable `direct` kernels. Until January 2027 a missing `path` meant `direct`, also on cards with matrix units. Name `direct` to compare with it. The GGML draft profile keeps `direct`. Every start logs the result as `device_path,BACKEND,INDEX,matrix` or `direct`. See [automatic selection](NATIVE-PREFILL.md). On CUDA, `matrix` requires SM80 or later. [Grouped integer MMA](device/matrix.rs) reuses activation groups of up to eight, preserves individual job slots and restarts the integer accumulator at every 32-weight boundary. Quantized projections accumulate scaled dot products by increasing K. FP16 weights retain ordered FP32 arithmetic in both modes. Do not substitute FP16 accumulation, approximate FP4 or fast math when measuring bit equality.

AMD uses [HIP modules](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/module_management.html) compiled by ROCm Clang. Intel compiles OpenCL C on the selected GPU. Apple uses Metal with [safe math settings](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode). Vendor transcendental functions, subnormals and rounding can change results. Require a hardware differential before qualifying any device. No part of the 5090 result certifies other hardware, Vulkan, multi-host execution or throughput.

## Build or use the handoff

Start from `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local `rust-port/` tree. Extract the handoff at the root of a fresh checkout without an existing port or `bin` directory. Check `sha256sum -c SHA256SUMS` before executing the binaries. The handoff contains Windows x86-64 `bin/windows-x86_64/moenet-gpu.exe` for CUDA and Intel, and Linux x86-64 `bin/linux-x86_64/moenet-gpu` with an embedded set of AMD targets and the Intel shader. Both platforms include `cuda_experts` as the fixture generator only. Rebuild locally on other targets. No model, compiler, proprietary driver, login or service registration is bundled.

Use Rust 1.97.1, Node 22+ and a new build directory. CUDA needs the full CUDA 13.2 toolkit including NVVM and libdevice at build time and a trusted driver at execution. Use the workspace's Windows developer shell from [the Windows guide](../docs/windows-build.md) with process-local settings. For a clean builder install the pinned Rust toolchains with the operator's permission.

```powershell
rustup toolchain install nightly-2026-08-12 --profile minimal --component rust-src
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) ('.cache/gpu-' + [guid]::NewGuid())
$env:MOENET_PTX_CACHE = Join-Path $env:CARGO_TARGET_DIR 'nvptx'
$env:CUDA_PATH = (Resolve-Path .cache/cuda-13.2.0).Path
$env:MOENET_FETCH_CORE = '1'
cargo +1.97.1 build --locked --release --features cuda,intel --manifest-path rust-port/device/Cargo.toml
$env:MOENET_FETCH_CORE = $null
cargo +1.97.1 test --locked --offline --release --features cuda,intel --manifest-path rust-port/device/Cargo.toml
$gpu = Join-Path $env:CARGO_TARGET_DIR 'release/moenet-gpu.exe'
& $gpu probe cuda 0
```

`MOENET_FETCH_CORE` enables the first nested nightly build to obtain Rust's core dependencies. Omit it on provisioned offline hosts. Use absolute target/cache paths. The portable builds require no nightly or NVIDIA toolkit. See [the HIP, Intel and Metal build commands](accelerator/README.md). Include exact AMD targets in the same executable using a comma-separated list. The same CUDA build command works with the corresponding environment variables set in a Linux shell, subject to independent Linux qualification.

## Qualification sequence

Record the checkout, source patch, binary hashes, target, compiler, GPU name, ordinal, PCI identity, driver, free memory, CPU load and clock state. Confirm the device is available before probing. Keep raw output under `results/local/`. Never evict a resident worker or override a device architecture to make a test pass.

1. Run `moenet-gpu probe BACKEND ORDINAL`. Use exactly the product string it prints. Only physical device backends `cuda`, `hip`, `intel` and `metal` are accepted when compiled in.
2. Run the 18 pinned operators. Supply an absolute executable path for both the fixture writer and the worker. The fixture writer's `fixture` command does not initialize a GPU. To build it locally, use `cargo +1.97.1 build --release --locked --manifest-path rust-port/Cargo.toml --features cuda --example cuda_experts` with an isolated target directory.
3. Run differential segments against a separately built fork in the same checkout. [The reference builder and device JSON](NATIVE.md) describe its pin and mandatory library hash. The test removes reference-library fields from the Rust plan. The driver maps the fork's `sycl` backend name to `intel`. Confirm both APIs enumerate the same device. A mismatch fails rather than silently selecting another card.
4. Test direct first. Repeat on eligible cards with `--path matrix` for the operator tests and `--rust-gpu matrix` for the segment tests. The `probe` output must list a matrix path. Repeat short and long contexts. Record first divergence, cold admission, warm tiles and CPU/GPU contention separately. A checksum from a different binary is not an admission decision.

```text
node rust-port/tests/native/operator-check.mjs --rust-gpu --id OP_RUN --generator GENERATOR --runner WORKER --backend cuda --device 0 --path direct --repeats 3
node rust-port/tests/native/segment-diff.mjs NANO_RUN WORKER PINNED_DEVICE.json NANO_GGUF FORK_EXE --rust-gpu direct --rows 4096
node rust-port/tests/native/segment-diff.mjs FLASH_RUN WORKER PINNED_DEVICE.json PART1 FORK_EXE PART2 PART3 FLASH_LAYER_01 --rust-gpu direct --rows 33
```

Each run ID must be new. The differential generates deterministic input, checks the entire returned binary32 stream and verifies a reset and replay of up to seven rows per tile. The independent path hashes all three original Flash shards. The reference uses the pinned layer split. Default length is 33. A long run needs enough disk and host RAM for the complete streams.

### Test without installing the reference engine

Use the stored RTX 5090 controls on machines without a matching reference binary. In place of the fork executable, pass `--pinned`. Supply a Rust card JSON containing `backend`, `index`, `product` and `budget_mib` and optionally `pci`. Omit the library and Flash layer split. The SHA-256 controls cover exactly the deterministic residuals and shapes in [the results](DEVICE-RESULTS.md). A stored comparison checks cross-device reproducibility. A live same-device comparison is still needed to distinguish differences in a vendor's math from differences in the port.

```text
node rust-port/tests/native/segment-diff.mjs NANO_RUN WORKER CARD.json NANO_GGUF --pinned --rust-gpu direct --rows 4096
node rust-port/tests/native/segment-diff.mjs FLASH_RUN WORKER CARD.json PART1 --pinned PART2 PART3 --rust-gpu direct --rows 33
```

### Standalone execution

Use `moenet-gpu run PLAN.json NEW_OUTPUT.f32`. A plan has `family`, `shards`, `tokens`, `tile`, `stages` and optional `input` and `logits`. Every artifact has an absolute `file` and a trusted `sha256`. Supply one Nano file or all three ordered Flash files. Provide one token ID per position even when supplying residuals. For a nonzero first block, `input` must be little-endian binary32 residuals of length `tokens.length × 3 × width`. Width is 3,072 for Nano and 5,632 for Flash. Tile size and context length are both 1–4,096 in the independent GPU runner, subject to device memory. Use 16 for the reference ABI. See [wide prompt validation](NATIVE-PREFILL.md). Stage intervals are contiguous with exclusive `end`. The file worker can span the full trunk when the selected devices have enough memory. For an executable example, inspect the `plan.json` generated by the differential.

A single split stage looks like this after filling in local device identities. Every card in a multi-device plan needs a distinct verified PCI address. Choose realistic budgets that include scratch, state and resident weights, leaving at least 2 GiB free on cards reporting free memory. The test runner also checks NVIDIA utilization.

```json
{
  "first": 3, "end": 5,
  "device": {"backend":"cuda","index":0,"product":"OWNER_NAME","pci":"0000:01:00.0","path":"direct","budget_mib":6144},
  "helpers": [{
    "device":{"backend":"cuda","index":1,"product":"HELPER_NAME","pci":"0000:02:00.0","path":"direct","budget_mib":2048},
    "blocks":{"3":[511,0,27],"4":[44,100]}
  }]
}
```

## Evidence and remaining work

The [earlier qualification record](DEVICE-RESULTS.md) describes the first direct implementation. Use [the matrix results](MATRIX-RESULTS.md) for the subsequent changes. Physical testing on additional devices, cross-device splits, quiet-host performance and local, LAN and WAN service tests remain release gates.
