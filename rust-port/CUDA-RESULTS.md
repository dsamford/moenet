# RTX 5090 CUDA profiling and qualification

For the subsequent loader changes and the latest build, see [CUDA cold loading and expert uploads](LOADING.md). The numbers here belong to the previous build.

The [original hardware record](MATRIX-RESULTS.md) contains earlier measurements on a busy machine. This record concerns the Windows CUDA path of the Rust port. The final Rust build had lower first and warm latency on both 27-position workloads. Keep matrix mode opt-in while cold loading, single-token generation and sustained serving remain unqualified.

## Build and workload

* Windows x86-64, Ryzen 9 9950X3D, GeForce RTX 5090 ordinal 0, SM120, driver 610.88. Rust 1.97.1, Rust device code on nightly-2026-08-12, CUDA toolkit 13.2, MSVC x64, Node 22.23.2. The release build uses `cuda,intel,qualification`. No fast math or native FP4 approximations.
* Moenet `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local `rust-port/` files recorded in the archive's `SHA256SUMS`. The local `cuda-vs-matrix.patch` is relative to the previous `moenet-matrix.zip` (SHA-256 `a8074dc704bb4e3a37cf73816393252e34a7bfeac0c418a5c2acc2e8ce34bd8f`). The pinned native matrix backend comes from the untouched `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88` export.
* The archive includes the port, the Windows binaries, the license and the four unchanged runtime modules that supply checkpoint metadata and split checks for the Node tools. Extract into a new directory. The standalone GPU worker and the test comparator build the same Rust execution graph. The comparator is the only one of the pair linked at runtime to the oracle. No weights or fork library are included in the Windows archive.

| File | SHA-256 |
| --- | --- |
| Windows `moenet-compare.exe` | `44e3346d004608dec32eb0062e2c19e3fb6f5eb7fb1efee1baffa47fb6bce0ed` |
| Windows `moenet-gpu.exe` | `a9abd702cd8d5ecae2b87be15ab50c2d5ca742f95ed49b31f25e9a5735c35a38` |
| Fork `moenet_cuda.dll` | `e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5` |

Both engines use the same physical GPU and the [same 27-position prompt](tests/native/full-case.mjs), 16 + 11 rows per block, 8,192 MiB per engine. The test authenticates all four original MXFP4 files, then streams one paired block at a time. It compares every finite binary32 residual and logit bit, checks four resets, and tests suffix rollback and replay on each tile in the last repeat. Each engine has a separate residual stream. Rust tokenization, embeddings and the CPU vocabulary projection are shared. [The independent verification tool](tests/native/verify-full.mjs) also checks the full raw logits, predictions, loss, and each boundary digest against [the earlier 5090 controls](tests/native/full-vectors.json).

Interpret these as paired trunk timings. Each time includes host transfers at every block boundary. The first pass starts with that block already uploaded. Warm entries use the median of four sums over the entire trunk. Engine order alternates by block and round. Reset, suffix replay, model loading and CPU readout are excluded. The heads and tokenizer do not have independent fork implementations in this test. These numbers cannot establish cold-start generation speed, sustained resident serving speed or quality on a broader corpus.

## Low-contention results

Each row is one paired comparison on the final Windows build. All times in the first table are milliseconds for 27 prompt positions. The percentage is the reduction in median warm latency relative to the fork.

| Model | First Rust | First fork | Warm Rust | Warm fork | Warm reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 53.73690 | 82.22230 | 46.74460 | 50.02995 | 6.57% |
| Flash | 115.27000 | 163.41500 | 106.97560 | 119.39300 | 10.40% |

| Model | Four warm rounds in order, Rust / fork (ms) |
| --- | --- |
| Nano | 47.7409 / 50.8310 · 46.8031 / 49.8175 · 46.6536 / 50.2424 · 46.6861 / 49.4860 |
| Flash | 107.5172 / 121.9938 · 106.6524 / 119.2635 · 107.2988 / 119.5225 · 106.3494 / 119.1201 |

| Model | CPU before (%) | CPU during / peak (%) | CPU after (%) | Valid intervals | Min available RAM (MiB) | GPU before / after (%) | Free VRAM before / after (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 6.84, 8.88, 3.93 | 9.61 / 27.76 | 4.13 | 70/70 | 99,988 | 0 / 0 | 27,929 / 27,929 |
| Flash | 2.64, 2.20, 3.73 | 5.57 / 42.22 | 2.03 | 540/540 | 90,463 | 0 / 0 | 27,929 / 27,929 |

The CPU figure during each run includes checkpoint verification and both engines. All timing checks passed on the runs shown. The guard thresholds were unchanged. The previous Flash run before the mapping fix is excluded because available memory fell below the gate.

### Loading and initialization

These are cumulative load times in seconds. Each engine loads half the blocks first. Loading first can incur most of the storage cost. Totals include device setup, driver compilation, uploads and packing. The weights and operating system cache are shared. Each process starts with a separate empty, writable driver cache. Without a writable cache, repeated driver compilation can significantly inflate Rust load time on Windows.

| Model | First loads per engine | Rust first / second | Fork first / second | Rust total | Fork total | Shared preflight | Entire paired validation |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Nano | 20 | 10.986 / 4.166 | 10.500 / 4.237 | 15.151 | 14.737 | 24.412 | 71.055 |
| Flash | 26 | 132.186 / 12.706 | 155.194 / 10.947 | 144.892 | 166.141 | 189.754 | 544.886 |

The paired decode result does not resolve cold-start latency. In particular, the first Nano block took 756 ms for Rust and 144 ms for the fork with Rust first. The total loading difference on Nano was 415 ms. Independent process starts with controlled page-cache state and alternating first touch are needed before changing the default deployment policy.

### Accuracy

| Model | Blocks | Binary32 residuals per pass | Rust dispatches including replays | Logits | Next-token hits | Mean loss (nats) | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 40 | 9,953,280 | 11,184 | 7,077,888 | 20/26 | 1.418654 | 4.13156 |
| Flash | 52 | 23,721,984 | 14,400 | 7,077,888 | 20/26 | 1.502839 | 4.49443 |

Every boundary and logit matched bit for bit. Both final predictions were token 22484 (` Madrid`). Logit SHA-256 over little-endian binary32 values in position order matched the stored controls.

* Nano `634b91b7eb0160eb0b68c619eeeed89a0dc7fc7553676abd0bf8964d3f9a20a8`
* Flash `2db4cba4dcd8e627e294c26302d4e9ca5739d8788cbb6c15b30e128fe76df4ba`

### Where the time went

[The rechecker](tests/native/bench-report.mjs) groups blocks by recorded Rust device allocation and keeps each block's original loading order. The classes below are identified from the IDs in [the model definition](src/model.rs). Each pair is Rust / fork. The load columns give the mean per block for that order. The decode column gives the median of the four warm sums in that class. Class medians need not sum to the whole-model median.

| Model | Class | Device bytes | Loaded first (count) | Mean when first (ms) | Mean when second (ms) | Warm class (ms) |
| --- | --- | ---: | --- | --- | --- | --- |
| Nano | No FFN | 93,331,652 | 4 / 4 | 98.6 / 116.4 | 94.0 / 106.2 | 5.718 / 5.955 |
| Nano | Dense | 173,560,168 | 2 / 2 | 445.2 / 149.2 | 90.6 / 137.6 | 4.098 / 4.970 |
| Nano | Routed attention | 1,804,591,300 | 4 / 4 | 676.3 / 708.5 | 241.8 / 245.7 | 10.118 / 11.114 |
| Nano | Routed recurrent | 1,842,681,284 | 10 / 10 | 699.6 / 690.2 | 264.1 / 255.4 | 26.889 / 27.990 |
| Flash | No FFN | 250,592,836 | 7 / 5 | 194.3 / 361.5 | 98.9 / 112.1 | 13.944 / 15.734 |
| Flash | Dense | 520,230,632 | 2 / 2 | 700.6 / 467.4 | 123.3 / 143.6 | 6.728 / 8.826 |
| Flash | Routed attention | 6,255,101,380 | 5 / 7 | 7611.5 / 7777.3 | 622.8 / 576.5 | 27.474 / 32.085 |
| Flash | Routed recurrent | 6,355,816,260 | 12 / 12 | 7613.9 / 8167.6 | 633.8 / 582.8 | 58.597 / 63.059 |

Flash put Rust first on 17 routed blocks and the fork first on 19. This shifts storage costs toward the fork. The second-load numbers reflect shared file cache, GPU setup, packing and transfers. They cannot isolate PCIe bandwidth. The largest warm savings were in the routed blocks. On Flash, Rust loaded second about 46 ms slower per routed attention block and 51 ms slower per routed recurrent block. That remaining gap warrants separating host copies, GPU repacking and context setup in the next loading profile. All 40 Nano blocks and all 52 Flash blocks reported two pinned upload slots.

## Why the CUDA path changed

Nsight Systems 2025.1.3 on the two-block Nano 33-position control (blocks 3 and 4, 16 + 16 + 1 rows, reset and replay) recorded 216 matrix projections. The original CUDA code spent 22.661 ms there out of 24.818 ms of cumulative compute kernels. In the first packing prototype those 216 projections took 8.099 ms and total compute kernel time was 10.175 ms. A further 4.171 ms was spent once in GPU weight packing. The final standalone worker on the identical input spent 4.859 ms in 126 matrix projections and 0.783 ms in 18 bundled projections. Cumulative compute kernel time was 7.111 ms, down 71.3% from the initial profile. One-time packing was another 4.211 ms. All three traces regenerated the known 304,128-value digest. Intermediate whole-model timings missed the background spread test and were used for profiling only.

A separate paired Nano trace identified narrow, underfilled projections and repeated launch costs. Flash block 3 was profiled on a 33-position input with the original shards. All 557,568 residual values matched the stored digest. The trace also identified projection work as dominant. These instrumented traces cover reset and replay. They include development builds and a final standalone Nano trace. These profiles are for attribution only. The separate, uninstrumented paired comparisons above measured timing and host contention.

1. [GPU weight packing](device/matrix.rs) happens once on upload. MXFP4 and Q8_0 use vector-aligned fragments for native signed integer MMA. PRMT expands signed MX selectors. Each lane requests up to four independent K blocks before accumulating them in the original order. Narrow outputs such as recurrent alpha and beta use compact eight-row tiles. Each format keeps its original storage byte count.
2. [Dense mixer dispatch](device/bundle.rs) combines four attention or six recurrent Q8 projections in one grid using the same activation codes. Each workgroup owns one piece. The host fills device pointers from its own live allocations. Other layouts keep the [general projection graph](device/src/graph.rs). [The FP32 router](device/float_cuda.rs) reuses each weight across four rows with unchanged ascending K and XOR reduction order. CUDA residual launches use all 1,024 logical threads.
3. [Bounded upload staging](device/src/pinned.rs) uses two 8 MiB host slots per active CUDA context. Each slot is reused only after its event completes. A failed submission prevents reuse. If host pinning is unavailable because of memory pressure, the worker reports ordinary CUDA uploads. The final download writes directly into binary32 storage. Input and output finiteness checks use an integer maximum. The synchronous download completes the prior default-stream work.
4. Flash's eight-row MXFP4 operator test exposed a collision between the upload scratch range and inactive product slots. The [arena layout](device/src/stage.rs) now places the product buffers after the scratch prefix. Tests cover all 1–16 row layouts for both families. The padding check remains active.
5. The first full Flash test with these kernels matched the reference but ran out of host memory headroom. Windows retained touched pages from previously uploaded blocks. [The comparator](device/validation.rs) now drops both devices for the completed pair, then [renews the mapping](checkpoint-map/src/lib.rs) using the original read-only handle. This bounds the amount of active mapped data without releasing write/delete protection. A [live tensor](src/gguf.rs) prevents renewal. Neither engine gets a private file cache or a mid-pair remap.

[CUDA driver memory management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html) and [event management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html) describe the driver contracts. [The DMA proofs](dma_bounds.rs) check the actual byte-range and slot calculations used in transfers. [The CUDA proofs](cuda_matrix_bounds.rs) cover integer layout, compact tails, selector transformation, mixer and router coordinates, lane order and finite-bit classification. They do not certify compiled GPU instructions, CUDA lifetime and synchronization behavior or floating-point equivalence.

## Qualification beyond the paired run

* [Verus harness](check.rs) with `--no-cheating --compile` verified 206 items with zero errors, up from 159. The compiled checks passed, including 8,647,424 mixer coordinates, 8,192 MMA operand selections, 65,536 selector pairs, compact eight-row tiles and the two-slot transfer schedule. The [device](device/src/cuda.rs) uses the checked range functions at runtime. The mixer grid also calls the checked grid function. Other device calculations have matching models and fixture tests.
* Offline assembly and disassembly checked SM61, 75, 80, 86, 89 and 120. SM61 used CUDA 12.9 and the others used 13.2. The direct images for 61 and 75 contain signed packed integer dot products. The 80 and later matrix images contain integer matrix instructions. The SM120 assembler reported 62 registers for `matrix_project`, 43 for `matrix_bundle` and 40 for `router_project` with no spills for those three. These are offline compiler checks. Only the RTX 5090 was physically tested in this round.
* The host suites passed 14 comparison tests and 11 worker tests. The normal suites skip the same opt-in CUDA helper case in each binary. The CPU reference library passed 174 tests with six opt-in tests excluded. A separate invocation passed the two-model tokenizer check and all three optional CUDA reference checks. The opt-in external CPU reference and private graph dump checks were not rerun. The port's Node suite passed 32 tests. Release Clippy passed with warnings denied for the combined Windows build and the separate CUDA and Intel checks.
* [Standalone operator checks](tests/native/operator-check.mjs) passed all 18 cases on each of CUDA direct and matrix with three repeats. The first two sweeps stopped on GPU availability before completion. The successful sweeps used `--wait 30`, checking the same minimum 4,096 MiB and maximum 20% GPU activity immediately before each launch. Both sweeps passed every first sample. CPU use during the cases ranged from 4.0–39.7% for matrix and 4.0–11.3% for direct. This operator guard checks availability only. Both families covered MXFP4, Q8_0 (INT8) and FP16 for 8 and 16 rows. The matrix policy retains the FP32 accumulation kernel for FP16. Only MXFP4 had a full checkpoint comparison. The helper test ran two contexts on one GPU. Cross-GPU transfers, remote workers, non-NVIDIA devices and WAN performance remain unmeasured here.
* A standalone Nano [4,096-position run](tests/native/segment-diff.mjs) on blocks 3–4 matched all 37,748,736 binary32 residuals by the pinned fork digest `46d460229a0d601132a8f1b9e5ff7c623bc633d1332cec9579bd90c25de84f94` with reset and suffix replay. The CPU was 17.73% busy before and 12.24% during the run. This exercises longer state on two blocks only.

The final Windows `npm.cmd test` run passed 756 tests with zero failures. It skipped one Linux-only source check. The first suite run saw a Windows rename error in the lost-connection test. The isolated retry and the subsequent full suite both passed without editing that test.

## Reproduction

Use [the CUDA setup](DEVICE.md#build-or-use-the-handoff) with a fresh, private build directory. Use [the matrix comparison commands](MATRIX.md#whole-model) with an unmodified GPU library from the pinned fork and the original one- and three-file checkpoints. Keep secrets, plans, raw results, profiler traces and caches local. The normal worker needs the GPU driver. The build needs the CUDA toolkit. The offline commands assume the locked Cargo dependencies are cached. Do not run a concurrent GPU worker while qualifying timing.

```powershell
cargo +1.97.1 build --release --offline --locked --manifest-path rust-port/device/Cargo.toml --features cuda,intel,qualification --bins
cargo +1.97.1 test --release --offline --locked --manifest-path rust-port/device/Cargo.toml --features cuda,intel,qualification
node --test rust-port/tests/*.test.mjs
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory .cache/NEW_ID -ErrorAction Stop).FullName
node rust-port/tests/native/compare-full.mjs NEW_ID COMPARATOR CASE.json --wait 300
node rust-port/tests/native/verify-full.mjs CASE.json results/local/NEW_ID/trace.jsonl results/local/NEW_ID/logits.f32
node rust-port/tests/native/bench-report.mjs results/local/NEW_ID CASE.json COMPARATOR
```

Keep the current checkout or the four included `runtime/wan` modules alongside `rust-port` for the Node commands. Use different run IDs and fresh writable [CUDA compilation caches](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-cache-path) with identical binaries for both model families. Set the environment variable in a disposable build shell only. [The report checker](tests/native/bench-report.mjs) validates the binary, library, plan, CPU and GPU gate, trace, stored vectors and logits. The benchmark guard requires three valid CPU samples at most 35% busy with a spread of at most ten points. Background load after the run must remain within the same limits. The per-interval CPU limit during the run is 75% including the application. At least 2 GiB of available host memory and valid CPU accounting are required. GPU activity must be at most 20% at each boundary with at least the combined budgets and 2,560 MiB of headroom free. The guard samples GPU state at the boundaries and cannot rule out every transient workload.

For a separate profile, use a stored segment plan from [the pinned segment check](DEVICE.md#qualification-sequence). The Node summary reader needs a Node 22 build with `node:sqlite`, such as 22.23.2. For a trace like the one used here, run the following commands with Nsight Systems 2025.1.3.

```text
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite --output=TRACE WORKER run PLAN.json NEW_OUTPUT.f32
node rust-port/tests/native/cuda-profile.mjs TRACE.sqlite
```

[The summary tool](tests/native/cuda-profile.mjs) aggregates CUDA kernel records by name and grid, separating one-time weight packing. Its sums include replay and exclude memory transfers and CPU latency. Do not use a traced run to qualify elapsed time.
