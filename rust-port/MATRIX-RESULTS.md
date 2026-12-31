# Matrix qualification record

This is the original cross-vendor qualification. [The subsequent CUDA optimization and validation](CUDA-RESULTS.md) supersedes its 5090 measurements.

**Status** Keep matrix mode opt-in. [Reproduction and hardware requirements](MATRIX.md) cover the exact paths, proof boundaries and low-load check. GPU comparisons in this record apply to Windows CUDA on one RTX 5090.

## Revisions and tools

* Moenet `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87` with the local `rust-port/` sources. The archived `SHA256SUMS` records the actual source snapshot and transfer binaries. No edits to tracked fork files, deployment or system compiler settings.
* Untouched native CUDA fork from `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88`, matrix policy. Pinned `moenet_cuda.dll` SHA-256 `e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5`. The test loads this library in the comparator only.
* Windows x86-64, Ryzen 9 9950X3D, GeForce RTX 5090 ordinal 0, SM120, driver 610.88. Rust 1.97.1, nightly-2026-08-12 for CUDA kernels, CUDA toolkit 13.2, MSVC tools 14.44.35207, Node 22.23.2. Release targets in an isolated cache.
* The complete-model runs used a comparison build with SHA-256 `ee96d1600e60e2e9731a1f5707313c4cd3381f7cf069d672b5ebd0bd6b65a065`. This version already used the grouped dispatch. The transfer build subsequently switched to the checked grid calculation and added matrix launch diagnostics. Full-model results apply to the measured build. The new runner additionally checks these diagnostics for every block.
* Transfer Windows `moenet-compare.exe` SHA-256 `a02df59c17754f6d829c60d30b7d0bce921bf777cf25efa427f4a37ea49cd20f` and `moenet-gpu.exe` SHA-256 `2c08ec217d2d279992e720f019e65a0e9c536d932be9977c1532297299230dfd`.

## Whole-checkpoint comparison

All four original MXFP4 files were SHA-256 checked against the repository pins. Nano used one 53,382,640,032-byte file. Flash used three files totaling 233,344,687,200 bytes. The hardware gate recorded 25,902 MiB free and 3% GPU busy at Nano start and 26,038 MiB free and 1% busy at Flash start. Both engines selected CUDA matrix execution with an 8,192 MiB budget each.

The comparator streamed one pair of GPU blocks at a time. It ran all 27 positions in tiles of 16 and 11, with three residual streams per position. Each block had a first pass and four reset passes, with the last pass checking rollback and suffix replay on both tiles. The comparison uses finite binary32 bit patterns at each boundary. The same Rust tokenizer, embeddings and CPU vocabulary projection serve both paths. This exercises each GPU block against the fork and checks the full resulting logits. Shared components have no independent fork control here.

The prompt was “The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is Rome. The capital of Spain is”. The Node checker recomputed file digests, all 27 argmaxes and teacher-forced loss for the 26 known next tokens. This is one short quality check. It does not establish benchmark-suite quality, long-context accuracy for the full models, multi-node parity or serving throughput.

| Model | Verified blocks | Residual values per pass | GPU dispatches in Rust | Logits compared | Next-token hits | Mean loss in nats | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 40/40 | 9,953,280 | 15,600 | 7,077,888 | 20/26 | 1.418654 | 4.13156 |
| Flash | 52/52 | 23,721,984 | 20,064 | 7,077,888 | 20/26 | 1.502839 | 4.49443 |

All boundary and logit comparisons passed bit for bit. Both tokenizers decoded the final prediction, ID 22484, as ` Madrid`. The digests below cover all little-endian binary32 logits in position order.

* Nano SHA-256 `634b91b7eb0160eb0b68c619eeeed89a0dc7fc7553676abd0bf8964d3f9a20a8`
* Flash SHA-256 `2db4cba4dcd8e627e294c26302d4e9ca5739d8788cbb6c15b30e128fe76df4ba`

## Timing under load

**Both runs failed the quiet gate.** These are diagnostic timings with the same prompt and GPU. Times are summed block decode milliseconds for 27 positions including transfers at each boundary. Each warm value is the median of four whole-trunk sums. Neither first decode nor warm decode includes model authentication, weight uploads, reset, suffix replay or vocabulary projection. Order was reversed each round and alternated by block.

| Model | CPU busy | First Rust | First fork | Warm Rust | Warm fork |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 99.70% | 212.116 | 147.938 | 173.729 | 82.247 |
| Flash | 99.49% | 583.734 | 338.436 | 511.920 | 236.889 |

Rust was slower in all ten paired sums. The measured gap warrants profiling GPU kernel time and host launch stalls separately on a quiet machine. It cannot establish the relative speed under low contention. The Nano comparison took 226 s in total and Flash took 1,449 s including both engines and validation. Nano had 209 valid CPU intervals out of 236. Flash had 1,249 out of 1,414, with reported free host memory falling below 2 GiB. Invalid CPU readings are disqualifying. An auxiliary Flash read-ahead experiment was memory-gated and produced no logged prefetch. Neither run is an isolated cold-storage benchmark.

Two subsequent strict attempts per family, first 45 and then 60 one-second samples, stopped at the CPU gate before GPU launch. All 210 samples were valid. The minima were 81.15% then 96.82% for Nano and 97.34% then 74.63% for Flash, well above the 35% ceiling. No background workload was interrupted. There is no qualified low-contention result. Use [the monitored comparison](MATRIX.md#whole-model) on a reserved machine with the new comparator to test for a speedup.

## Transfer worker on the 5090

* The release worker probe reported `cuda-imma-s8`, 64 columns and 128 threads. Both the direct and matrix policies passed all 18 [pinned operator controls](tests/native/vectors.json) each. Each model used MXFP4, Q8_0 INT8 and FP16 at (rows, used slots, experts) of (8, 8, 15), (16, 10, 10) and (16, 1, 1). All 36 fixture and output digests matched. Each case used three warm repeats after a first pass. CPU busy ranged from 84.24% to 100% during matrix cases and 97.98% to 100% during direct cases. Only MXFP4 and Q8_0 used `matrix_project` under the matrix policy. No full INT8 or FP16 checkpoint is claimed.
* A 33-position Nano run of blocks 3 and 4 with matrix mode and tiles of 16, 16 and 1 matched 304,128 binary32 residuals against the pinned fork digest `4edc8d4be65c387f73c63f648166acdb793ddc7504cb2f6f6dfe904d087ca72a`. Replay matched, with 666 dispatches and 99.76% CPU busy during the trial.
* The separately invoked CUDA helper test passed with two contexts on this same GPU. It exercises host transfers, interleaved routes and 16 rows of synthetic FP32 projections with 32 input and output channels. No second physical device was involved.
* [Shared regression controls](tests/native/full-vectors.json) contain the 92 per-block and two whole-output digests from the earlier comparison build. The offline checker passed on both saved traces and binary logit files. The operator, checkpoint segment and cross-device checks have different scopes.

## Portable acceleration evidence

| Path | Evidence | Still required |
| --- | --- | --- |
| R9700 WMMA and MI350 MFMA | ROCm 7.1.1 Clang 20 and LLVM disassembly of the two HSA builds. 20 entries each. Verified signed instructions, wave width, 24-byte arguments and no private spills. Host layout simulations covered 432 geometries and 469,602 exact words per architecture. | Run on physical gfx1201 and gfx950 with the matching HIP binary. |
| Arc Pro B50/B60/B70 XMX | Offline compiler 26.40.1 and IGC 2.42.6 for E211, E212 and E223. Disassembly confirmed DPAS with zero integer seed and no spills. Matrix and direct programs had 20 and 19 entries. Host simulation checked 121,800 output and guard words across 36 cases. | Verify OpenCL exposure, subgroup width and execution on each card and driver. |
| Apple M4 and M5 Max | Rust macOS arm64 check and Clippy. Host simulations covered 120 cases and 132,192 outputs per M4, M5 eight-row and M5 padded sixteen-row layout. | Compile the actual Metal source with an Apple SDK, inspect instruction selection on the device, and run both model families. |

No physical AMD, Intel or Apple result is implied by a compiler or simulation. These matrix paths target MXFP4 and Q8_0. The FP16 control keeps ordered widened FP32 accumulation. Run the same operator checks, pinned checkpoint comparisons and full local comparator before promoting a path. Measured speedups on these devices remain unknown.

## Local checks

Verus `--no-cheating --compile` verified 159 items with zero errors. The executable checks passed, including 2,560 portable writer coordinates. [Grid bounds and ownership](matrix_bounds.rs) and [ordered expert partitioning](matrix_partition.rs) describe integer invariants. Vendor compilers, hardware behavior, FP32 operations and model quality remain outside the proofs.

Windows release Clippy with warnings denied passed for CUDA, Intel and qualification. Host tests passed for the comparator (11), standalone worker (8), accelerator (8), previous worker (4) and CPU reference (174 with six ignored). Both GPU binary targets skipped the same explicit hardware case by default. Linux HIP and Intel builds passed their host checks. All 27 port JavaScript tests passed.

`npm.cmd test` finished with 752 passes, four failures and one skip. The two expert-layer download checks and two run-report checks all passed together on an isolated serial retry. The full suite was not rerun after that retry. The Linux-specific skip remains untested on Windows. Raw plans, model locations, logs, timings and logits stay in `results/local/` and are excluded from the handoff.
