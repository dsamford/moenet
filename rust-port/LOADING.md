# Cold loading on the RTX 5090

## Decision

**Keep the CUDA changes opt-in pending a quiet full-checkpoint pair.** Both models reproduced the reference bits, but background activity invalidated the performance comparison. The previous [qualified decode times](CUDA-RESULTS.md) apply only to the earlier build. No default deployment change follows from these data.

The first Nano run waited 248 one-second samples to start. The first Flash run waited 13. Both passed the GPU checks and failed the CPU and background spread checks. The reversed-order Nano attempt ended without launch after 300 more checks. Of the 120 most recent retained observations, 113 were valid and even the lowest of those showed 82.42% CPU activity. The reversed-order Flash attempt stopped at the same gate after 60 checks. The Windows suite ran during part of the unsuccessful Nano wait and was finished before the Flash retry. Neither retry launched the comparator. No worker or operating system workload was interrupted.

The Flash run recorded 253.3 s of CPU staging against 2.75 s waiting for pinned-slot events. The largest fluctuations came from staging, including Windows mapped reads and scheduling. This is evidence for where to focus under contention. It does not establish a speedup. For a deployment decision repeat both loading orders on a reserved host and check the relatively warm second-touch costs as well as first-touch totals.

## Build

Windows x86-64 release from `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87` with the local Rust source recorded in the archive manifest. The accompanying patch `load-vs-cuda.patch` is relative to the [previous Rust package](CUDA-RESULTS.md), SHA-256 `bd02d99b6158e7a73134b158a8844c9db83c107bcc326f7df83c8c7ef4f14a23`. The native comparison uses the unchanged CUDA matrix library exported from `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88`. No launcher or installation change.

* Ryzen 9 9950X3D and GeForce RTX 5090, SM120, 32 GiB, driver 610.88. Rust 1.97.1, device Rust nightly-2026-08-12, CUDA 13.2.51, MSVC x64, Node 22.23.2. The release enables `cuda,intel,qualification` and `MOENET_CUDA_AOT=1`.
* Windows standalone `moenet-gpu.exe` SHA-256 `507afd07263bf7b1587a3c143c0e20db60683c5f97f96b24425106a47395b504`
* Windows `moenet-compare.exe` SHA-256 `a3e9af989b114630038c8fd32387b804432958bf9fb187b8729498fce5e992d9`
* Reference `moenet_cuda.dll` SHA-256 `e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5`

## What changed

1. [Compile device images at build time](device/build.rs) using the same Rust-generated PTX. [The driver adapter](device/src/cuda.rs) selects an exact match for SM75, 80, 86, 89, 90 or 120. It keeps the portable PTX route for other devices, including SM61, and for rejected images with driver errors 200 or 209. Resource or context failures propagate. See [CUDA module loading](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html).
2. [Authentication](artifact.rs) overlaps reading large files with hashing through two 4 MiB buffers. A single SHA-256 state consumes every byte in file order. Cancellation and read failures stop validation. Small files and systems unable to start the helper use the serial path. Both sides share authentication time in the paired test.
3. [Host staging](device/src/pinned.rs) fills disjoint regions of the existing 8 MiB slots in parallel for chunks at least 4 MiB. One pool per process uses up to half the available logical CPUs, capped at 16 readers. With fewer than four readers or if creation fails, staging remains serial. CUDA calls stay on the context owner thread. A slot is writable only after [its event completes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html), and all CPU copies join before DMA submission. No extra pinned capacity or expanded weights.
4. [Bank upload](device/src/stage.rs) removes the full-allocation clear for CUDA weights. Since [the driver provides uncleared memory](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html), every write must start at the prior end, stay inside the bank and cover it completely before the graph can use it. Scratch, history and padding retain zero initialization. The byte layout and the device packing and inference kernels are unchanged. The host reuses scratch only on complete K groups and checks tile IDs for each launch. All uploads and packing finish before a segment is returned.

### Choosing the staging width

A read-only host experiment copied separate 1 GiB Flash ranges into reused 8 MiB buffers, with two subsequent copies of each range. The first two single-reader observations took 1,356 and 1,314 ms. Two readers took 2,047 and 2,008 ms. In a follow-up sweep in both directions, 8 readers took 833 and 800 ms, 16 took 644 and 638 ms, and 32 took 652 and 651 ms. The next copies at 16 took 42–45 ms. These local measurements guided the cap. They used different file offsets, did not flush the system file cache or measure GPU transfers, and cannot establish model performance.

### Measurement contract

The paired protocol calls for two fresh processes per family. They alternate the order of GPU setup and loading for every block. The second process reverses that order, including the first block. All original shard hashes are checked on each run. The same two 8,192 MiB device budgets apply. The 27-position MXFP4 prompt runs in 16 + 11 rows, with all blocks on the GPU. Rust tokenization, embeddings and the CPU head are shared. The port compares every block and every finite binary32 logit, with four resets and a last-round suffix replay. The stored [5090 controls](tests/native/full-vectors.json) provide separate digests.

The primary comparison is the sum over all blocks when each engine loads first. The second-loader sum highlights setup, upload and packing with recently touched files. These are two complementary observations per block across processes. The first loader can still encounter cached pages because of authentication or earlier activity. No system cache was dropped. This protocol does not measure disk-cold time to first generated token. Report the shared authentication step separately from the engine totals. Decode times exclude setup, verification, resets, replay and readout.

[The quiet gate](tests/native/compare-full.mjs) requires three valid one-second CPU samples at or below 35% with at most ten percentage points of spread, a qualifying post-run sample, valid in-run intervals at or below 75% including the benchmark, at least 2 GiB of available host RAM and at most 20% GPU use at both boundaries with at least 18,944 MiB free. The [paired rechecker](tests/native/paired-load.mjs) requires both runs to pass, the same GPU and driver, identical inputs except the order field, confirmed dispatch order, verified trace hashes and pinned outputs. [Host timing](tests/native/load-profile.mjs) separates open, slot wait, CPU fill, enqueue and drain. Enqueue time is not device kernel duration.

## Full checkpoints

All runs below passed bitwise comparison, reset and replay. The symbol A denotes Rust loading first on even blocks, B first on odd blocks. The fresh compiler cache was private to each process. GPU logs confirmed the SM120 cubin on every block.

| Model | Order | Blocks | Residuals per pass | Logits | Next-token hits | Mean NLL (nats) | Perplexity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | A | 40 | 9,953,280 | 7,077,888 | 20/26 | 1.418654 | 4.13156 |
| Flash | A | 52 | 23,721,984 | 7,077,888 | 20/26 | 1.502839 | 4.49443 |

The raw logit hashes were independently recomputed against the previous controls. This single prompt checks regression on the measured output, with limited evidence about broader model quality.

* Nano `634b91b7eb0160eb0b68c619eeeed89a0dc7fc7553676abd0bf8964d3f9a20a8`
* Flash `2db4cba4dcd8e627e294c26302d4e9ca5739d8788cbb6c15b30e128fe76df4ba`

### Contention

| Model | Order | CPU mean / peak (%) | Valid CPU samples | Min free RAM (MiB) | GPU before / after (%) | Qualified |
| --- | --- | --- | --- | ---: | --- | --- |
| Nano | A | 57.43 / 99.57 | 80/80 | 69,314 | 1 / 1 | background-after, pass-load, background-spread |
| Flash | A | 73.06 / 100.00 | 917/918 | 48,653 | 1 / 10 | background-after, pass-load, background-spread |

### Diagnostic timings

Raw seconds for shared preflight, then engine load sums split by first or second position. Each value comes from the validated trace. The 40-block Nano has 14 routed blocks per engine in the first loading position. The 52-block Flash has 17 for Rust and 19 for the fork in order A, reversed in B. Individual sums combine different blocks and file-cache states. Do not use rejected trials for speed comparisons.

| Model | Order | Preflight | Rust first | Fork first | Rust second | Fork second | Rust total | Fork total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | A | 24.97 | 9.02 | 14.05 | 5.86 | 5.74 | 14.87 | 19.79 |
| Flash | A | 195.74 | 241.92 | 322.05 | 30.77 | 21.54 | 272.69 | 343.59 |

The next table uses the Rust counters across all blocks. GB is decimal. CPU fill includes mapped page faults, CPU scheduling and copies. Wait is time spent waiting for slot events. Other includes allocations and pack kernel launches. The device drain is the final synchronization. Overlap means these figures cannot isolate PCIe bandwidth or device pack kernel latency.

| Model | Order | Pinned GB | Parallel GB | Open (s) | CPU fill (s) | Wait (s) | Enqueue (s) | Drain (s) | Other (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | A | 51.65 | 40.91 | 4.787 | 8.492 | 0.629 | 0.347 | 0.006 | 0.613 |
| Flash | A | 230.18 | 206.31 | 10.147 | 253.318 | 2.746 | 3.300 | 0.014 | 3.170 |

### Live expert checks

The short cold expert control did not find a qualifying start in 60 samples. Of those, 59 had valid CPU readings, all at least 92% busy. Separate runs admitted for correctness compared the independent worker with the pinned live expert oracle (SHA-256 `30ff3c730189e88267abbb291620c4225f89d8b7bc9b63d618a4d60a8ba586c7`). All eight trials matched on both Rust paths, for 1,179,648 binary32 product comparisons. None qualified as a quiet timing. Each fresh process ran three additional warm replays.

| Family | Mode | Rows | Active / resident experts | MXFP4 rounds | INT8 (Q8_0) rounds | FP16 rounds |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Nano | Matrix and direct | 8 | 8 / 15 | 2 | 1 | 1 |
| Flash | Matrix and direct | 8 | 8 / 15 | 2 | 1 | 1 |

The matrix policy uses the floating-point projection for FP16. These fixtures exercise subset loading and the expert operators. Only MXFP4 ran end to end on the original checkpoints. No distributed, multi-card, longer-context, non-Windows or non-NVIDIA runtime benchmark was run in this round.

## Verification

[Verus](check.rs) 0.2026.08.30.b432e82 with `--no-cheating --compile` verified 214 items, zero errors, eight more than the last build. The [new proof module](upload_bounds.rs) supplies the runtime `pack_chunk` and `pack_tiles` functions. It bounds the byte ranges, tile indices and final partial launch and covers the locations of MXFP4 and Q8_0 payloads and scales in both row widths. Its induction shows that disjoint complete writes remove any dependence on prior contents, assuming successful ordered writes before any read. The executable checked 65,536 boundary cases, 1,618,860 scheduled chunks and all 1,224 bytes across the four layouts.

These proofs concern integer calculations and the abstract writes. The actual GPU writer, driver synchronization, CPU concurrency, the compiler, file system and numerical results are outside those proofs. Separate tests check byte equality, including unaligned tails and untouched guard bytes. Windows release tests passed 18 comparator and 15 worker cases. The helper normally skipped by both host suites passed in a separate invocation using two contexts on the 5090. It did not exercise a second physical GPU. Release Clippy with warnings denied passed the combined build, CUDA with PTX only, and Intel without CUDA. The Rust port's Node suite passed 37 tests. Only the RTX 5090 ran the new device code in this round. The Windows repository suite under Node 22.23.2 passed 756 tests, with one Linux-specific source check skipped.

## Reproduction

Use a new directory in `.cache/`, [the supported compilers and process-local setup](DEVICE.md#build-or-use-the-handoff) and the original model locations. The [comparison guide](MATRIX.md#whole-model) explains the pinned reference device file. Run with no active GPU worker. Use a new results prefix each time. The executable accepts a separate test plan and loads a trusted local library. Keep plans, cache directories, model files, private logs, trace files and logits local.

```powershell
$env:MOENET_CUDA_AOT = '1'
$env:CARGO_TARGET_DIR = (New-Item -ItemType Directory .cache/NEW_BUILD -ErrorAction Stop).FullName
cargo +1.97.1 build --locked --release --features cuda,intel,qualification --manifest-path rust-port/device/Cargo.toml --bins
$exe = Join-Path $env:CARGO_TARGET_DIR 'release/moenet-compare.exe'
node --test rust-port/tests/*.test.mjs
```

With `MOENET_CUDA_AOT` unset the build uses `ptxas` if present. Set it to `0` to test PTX-only dispatch. Keep the cache separate from the active deployment. Node 22.23.2 was used here.

For each family, use a fresh pair of plan paths and replace `PARTS` with the one original Nano file or all three Flash shards in order. Use separate absolute paths for each argument. Keep the four metadata modules under `runtime/wan` adjacent to `rust-port` as in the handoff.

```powershell
node rust-port/tests/native/full-case.mjs PLAN_A.json DEVICE.json matrix PARTS
node rust-port/tests/native/full-case.mjs PLAN_B.json DEVICE.json matrix PARTS --reverse-load
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory .cache/NEW_A -ErrorAction Stop).FullName
node rust-port/tests/native/compare-full.mjs NEW_A $exe PLAN_A.json --wait 300
if ($LASTEXITCODE) { throw 'Forward comparison did not qualify' }
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory .cache/NEW_B -ErrorAction Stop).FullName
node rust-port/tests/native/compare-full.mjs NEW_B $exe PLAN_B.json --wait 300
if ($LASTEXITCODE) { throw 'Reversed comparison did not qualify' }
node rust-port/tests/native/paired-load.mjs results/local/NEW_A PLAN_A.json results/local/NEW_B PLAN_B.json $exe
node rust-port/tests/native/load-profile.mjs results/local/NEW_A PLAN_A.json $exe
node rust-port/tests/native/load-profile.mjs results/local/NEW_B PLAN_B.json $exe
```

The [profile reader](tests/native/load-profile.mjs) requires pinned upload diagnostics. It deliberately rejects missing or inconsistent counters. Profiling independently of the comparison on Windows uses [the previous Nsight instructions](CUDA-RESULTS.md#reproduction). Never promote the timings from an instrumented run or a rejected pair.

### Independent expert load control

[The grouped runner](tests/grouped-bench.mjs) accepts the shipping worker separately from its fixture generator. Use the trusted expert oracle built from the unchanged fork in [the earlier qualification](GROUPED.md). Its SHA-256 is checked against [the pinned producer](tests/native/vectors.json). The command below runs two rounds per family with reversed ordering. The three processes per round use independent empty driver cache directories. An eight-row, eight-active-expert, fifteen-resident-expert fixture exercises interleaved up/down banks using the production subset uploader. Verified fixture hashes, input shape, product equality and actual kernel dispatch are required. Load times include device opening and resident weight setup after reading the fixture, excluding the first projection. Use the original GGUF comparison for whole-checkpoint results.

```powershell
node rust-port/tests/grouped-bench.mjs --worker WORKER --rust GENERATOR --oracle ORACLE --out results/local/NEW_EXPERT_RUN --dtype mxfp4 --rounds 2 --repeats 3 --wait 300
```

A new output directory is required per invocation. The optional `--allow-loaded` runs are useful for correctness testing when the host is busy. A missing or failed quiet gate makes the timing ineligible.
