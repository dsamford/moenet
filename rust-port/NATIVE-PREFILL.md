# Native GPU selection and wide prompts

This is the independent Rust `moenet-gpu` worker at `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the accompanying local source patch. The Linux x86-64 build includes HIP and Intel. The Windows x86-64 build includes CUDA and Intel. The separate `moenet-compare` binary needs the pinned reference library. The legacy GPU adapters and deployed fork keep their previous contracts.

## Selecting a card

Set the Rust plan's device or helper `path` to `auto`, or leave it out, to select the qualified integer matrix path when available. The log line `device_path` names the result. Explicit `matrix` rejects an unavailable pipeline. There is no CPU fallback for a failed GPU launch. `probe BACKEND ORDINAL` reports the architecture, base matrix layout and automatic policy. A probe describes capabilities. Check the actual kernel and launch counts on a real input before crediting a matrix result.

| GPU or ISA | Native path for MXFP4 and Q8_0 | Driver and build evidence |
| --- | --- | --- |
| MI50 / gfx906 | Wave64 signed packed dot | Exact code object, no matrix entry |
| gfx1011, 1012, 1030, 1031, 1032, 1034 | Wave32 signed packed dot | Exact code object per variant |
| MI100 / gfx908 and MI200 / gfx90a | Two signed K16 MFMA instructions per K32 block | Wave64, 256 threads |
| gfx942 and gfx950 | Signed K32 MFMA | Wave64, 256 threads |
| gfx1100–1103 and gfx1150–1153 | RDNA3 WMMA with replicated operands and interleaved result rows | Wave32, 128 threads |
| gfx1200 and gfx1201 including R9700 | RDNA4 WMMA with a distinct lane layout | Wave32, 128 threads |
| Intel DG2, 56a0–56a6 | SIMD16 DP4A, optional SIMD8 XMX | Minimum subgroup width 8 for the matrix ABI |
| Intel PVC, 0bd4–0bdb | SIMD16 DP4A, optional SIMD16 XMX | Only direct compiled on 0bd4 with the tested offline compiler |
| Intel Battlemage e20b/e20c/e211/e212/e222/e223 and Lunar Lake 6420/64a0 | SIMD16 DP4A, optional SIMD16 XMX | Includes Arc Pro B50, B60, B65 and B70 |
| RTX 3090, 4090, 5090 | SM86, SM89, SM120 signed IMMA and DP4A | Exact-target CUDA binaries and occupancy queries |
| Tesla P40 and Quadro RTX 6000 | Direct signed dot | Keep the existing SM61 PTX and SM75 paths |

AMD's [architecture table](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html) and [LLVM machine identifiers](https://llvm.org/docs/AMDGPUUsage.html) underlie [the shared target list](amd_targets.rs). The loader requires an exact image, validates the runtime wave size and rejects architecture overrides. HIP uses the versioned R0600 properties ABI. Linux can open HIP 7 or HIP 6. MI50 entered maintenance with ROCm 6.0. Confirm a working driver and runtime separately on each older card. [AMD release notes](https://rocm.docs.amd.com/en/docs-6.0.0/release.html)

[Intel's device table](https://dgpu-docs.intel.com/overview/support-matrix.html), [OpenCL capabilities](https://raw.githubusercontent.com/KhronosGroup/OpenCL-Headers/main/CL/cl_ext.h) and [matrix extension](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) inform the Intel gates. The direct kernel requires hardware-accelerated signed packed dots and strict FP32 capabilities. XMX additionally requires the feature bit, the expected subgroup geometry and successful compilation. The [matrix K loop](device/intel_matrix.cl) specializes for one, two, four or eight live rows. Inspect the driver log for an XMX compiler refusal before interpreting a direct run.

CUDA uses [compute capability](https://developer.nvidia.com/cuda/gpus) and the [occupancy API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html). The automatic mode asks the loaded projection kernel how many 64, 128 and 256-thread blocks fit on each SM. The base tile is 64 columns. If the grid has fewer blocks than SMs, try 32 columns. If it has at least eight blocks per SM and the width is divisible by 128, try 128 columns. Both changes require at least as many resident warps as the base. These are scheduling heuristics. Read `cuda_tiles` as launch counts for 32, 64 and 128 columns. Fixed `matrix` and fused dense bundles keep their original 64 columns.

HIP and Intel pass the 128-byte parameter record by value. This removes a transfer from every dispatch. New weight banks skip an initial clear, remain unavailable for reads and launches during upload, and become visible only after the last successful contiguous write. Other buffers keep their initialization. FP16 always uses the original widened FP32 projection, even under a matrix policy.

## Local prompt execution

The standalone plan accepts an explicit `tile` between 1 and 4,096 positions. Start at 512 after qualifying 16. Each stage checks its device budget and the 32-bit arena limit. A large requested tile can exceed a card's maximum allocation even when the weights fit. Shorten the tile or split the layer range if required. This work leaves the external protocol and its 16-row fork framing alone.

* **Routing** uses the existing single launch for at most 160 jobs. Wider matrix batches count occurrences in independent 128-job chunks, form an exclusive prefix per expert, and scatter to compact groups of eight. All three passes run on the GPU. At 4,096 rows the upper bound is 5,568 records instead of 40,960. Invalid padding never participates. Up and down projections reuse the same records, with output products addressed by original logical slot.
* **Attention** writes the complete prompt to the FP16 KV cache and uses windows of at most 256 queries for scores, selected keys and partial values. Absolute position still limits every row. The 2,048-key boundary can occur inside a window. Four adjacent heads share each selected key and each widened value on wide prompts. The per-head lane order, softmax tree, 64-value chunks and final gather stay fixed. At 4,096 positions this reduces the four scratch arrays to 1/16 of their full-query sizes.
* **Recurrent blocks** normalize the query and three update vectors once per head and prompt row. The 64 value channels reuse those FP32 operands. State updates remain ordered across tokens, including the rollback suffix. The short path avoids an extra dispatch.
* **Local execution** runs all assigned blocks before returning residuals. Host-side logits remain chunked at 16 rows. The existing helper split preserves raw products in slot order. It still reads routing IDs and transfers helper results through the host. Peer DMA, multi-stream speculation, pipelined transport, fully native draft and boundary models, and 16K end-to-end sessions remain separate work.

### Design references and adoption criteria

The supplied kernel reuse review evaluated Radiance 2.12.0. The supplied dual-R9700 measurements used a modified 2.13.0 build. Those numbers are context for prioritization only. No external implementation, binary, converted checkpoint or activation format was imported. Our sources remain [attention.rs](device/src/attention.rs), [recurrent.rs](device/src/recurrent.rs), [group.rs](device/src/group.rs) and [graph.rs](device/src/graph.rs).

| Reference | Decision for the exact path |
| --- | --- |
| [Radiance AMD source mirror](https://github.com/Pearcenator/RadianceTP4-Lab/tree/9de96b5faed138c869a36611e8f269d229454c4c/libr4d) | Use a dedicated wide prompt schedule, shared compact expert groups and multi-query KV reuse. Preserve FP16 cache entries, original calibrated files, FP32 state and signed activation codes. |
| [Basalt Mistral 5](https://github.com/jesdga95/basalt/tree/62b401a698cad13926da18d614aa24db0d895c0d/src/models/mistral5) and [ordered peer reduction](https://github.com/jesdga95/basalt/pull/5504) | Keep grouping independent of hardware, retain packed CUDA weights, and reduce original slot products in order. Arrival-order atomic accumulation would change rounding. |
| [TensorRT-LLM attention](https://nvidia.github.io/TensorRT-LLM/features/attention.html) | Bound scratch by the active queries and reuse KV across heads. Reordered online softmax and low-precision state scans need independent accuracy policies. |

Keep the new wide path opt-in. Compare candidates at identical row counts with fresh and warm runs, fixed input bits, identical card bindings, and measured CPU and GPU contention. The team's proposed acceptance thresholds are 20% faster per candidate kernel and 1.5× in a full session for batching. A two-block improvement alone cannot pass either gate. Preserve score selection, state, rewind, output digests and token quality separately.

## Build and qualify

Use a fresh build cache. The existing [Windows build notes](DEVICE.md) apply. Enable `MOENET_CUDA_AOT=1` with CUDA 13.2 and the pinned nightly for exact-target binaries. Linux example with a provisioned ROCm 7.1.1 compiler follows.

```sh
export ROCM_PATH=/opt/rocm
export CARGO_TARGET_DIR="$PWD/.cache/native-prompt"
export MOENET_HIP_TARGET=gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1100,gfx1200,gfx1201,gfx1011,gfx1012,gfx1030,gfx1031,gfx1032,gfx1034,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1152,gfx1153
cargo +1.97.1 build --release --locked --manifest-path rust-port/device/Cargo.toml --features hip,intel,qualification --bins
```

Validate the transfer manifest. Confirm GPU availability first. The Linux examples assume an extracted handoff. Change the backend and ordinal to match the host. Use a new ID per invocation. Generate the card JSON from the probe product, index and an explicit budget leaving 2 GiB headroom. Run direct and matrix separately before automatic selection. Explicit matrix is expected to fail on a direct-only card.

```sh
bin=bin/linux-x86_64
"$bin/moenet-gpu" probe hip 0
node rust-port/tests/native/operator-check.mjs --rust-gpu --backend hip --path auto --id hip-512 --runner "$bin/moenet-gpu" --generator "$bin/cuda_experts" --batch-rows 512 --repeats 3
node rust-port/tests/native/segment-diff.mjs nano512 "$bin/moenet-gpu" CARD.json NANO_GGUF --pinned --rust-gpu auto --rows 4096 --tile 512
node rust-port/tests/native/segment-diff.mjs flash512 "$bin/moenet-gpu" CARD.json FLASH_1 --pinned FLASH_2 FLASH_3 --rust-gpu auto --rows 512 --tile 512
MOENET_TEST_BACKEND=hip MOENET_TEST_DEVICE=0 cargo +1.97.1 test --release --locked --manifest-path rust-port/device/Cargo.toml --features hip,intel --bin moenet-gpu native_projection_tails -- --ignored --nocapture
```

The fixture generator is CPU-only in fixture mode. `--batch-rows` repeats complete pinned fixtures, checks every product and padding byte against the first copy, and verifies that copy against the untouched fork digest. It exercises repeated routes. The checkpoint segment test exercises changing routes and verifies replay after rollback. To compare an unpinned width against the live fork, follow [the segment guide](DEVICE.md) and add `--tile 512`. Sweep 16, 64, 256, 512, 1,024 and 2,048 rows and include highly skewed routes. Inspect individual hardware counters before enabling a path by default.

See [the run record](NATIVE-PREFILL-RESULTS.md) for coverage and known limitations.
