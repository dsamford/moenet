# Independent GPU qualification record

This record describes the first worker, before portable matrix dispatch. [The current results](MATRIX-RESULTS.md) cover the later version and the whole-model tests.

**Decision** Keep the independent worker opt-in. The tested RTX 5090 outputs matched every compared bit. The machine remained busy. No throughput, complete-model quality, remote execution or cross-vendor equivalence claim follows from these tests.

## Scope and provenance

The source was `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local `rust-port/` files in this handoff. The source and binary manifest travels with the archive. The comparison worker came from the isolated `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88` export used by the [previous hardware handoff](NATIVE.md). [Reviewed mainline](MAINLINE.md) through `5301a24514d253768b85091cf24d1364d3e3e22e` retained that backend. No change to the fork or deployed services was needed.

Windows x86-64, Ryzen 9 9950X3D, GeForce RTX 5090 ordinal 0, SM120, driver 610.88. Rust host 1.97.1, Rust kernels nightly-2026-08-12, CUDA 13.2 toolkit for NVVM and libdevice, MSVC tools 14.44.35207 and Node 22.23.2. The reference was native CUDA `matrix`. Its protocol's `Vulkan0` label is a logical slot. The log had to report the actual native backend.

| Binary | SHA-256 |
| --- | --- |
| Reference segment executable | `09e9c95f9a7c5354a38f5938f86e2ece37d4fd97f126f5dd044c817e00213bf2` |
| Reference GPU library | `e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5` |
| Windows CUDA and Intel worker in the handoff | `eebceb79e243f585e2368424cf01402ee6361fffe10ae3a90d6d60c61f2b32ca` |
| Linux gfx1201 and Intel | `f71ed4d4f0f04684a9e3631dce8196a00bddd03f80e206206a3fb8df63afc238` |
| Linux gfx950 and Intel | `6528b2d325749070ee6b004c6dd4ed1d934c3cd2e3b42221ef4115063a754c82` |

## Checkpoint comparisons

[The comparison driver](tests/native/segment-diff.mjs) uses 16-row tiles and deterministic residuals entering block 3. Each Rust run performed a full reset and repeated every tile, then rewound up to seven positions and recomputed the suffix. Both pass digests and the replay checks agreed. The long Nano comparisons also cover partial attention chunks, sparse selection and recurrent snapshots. Each value below is a binary32 residual after the listed blocks.

| Model, blocks | Rust path | Positions | Values matched | Reference | Output SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Nano 3–4 | direct and matrix | 33 | 304,128 each | Stored | `4edc8d4be65c387f73c63f648166acdb793ddc7504cb2f6f6dfe904d087ca72a` |
| Nano 3–4 | direct | 2,065 | 19,031,040 | Live | `8f60e9541cb2372d0117c623a473c56ce48957251d4a4670b1fe7abc3c71caf0` |
| Nano 3–4 | matrix | 4,096 | 37,748,736 | Live | `46d460229a0d601132a8f1b9e5ff7c623bc633d1332cec9579bd90c25de84f94` |
| Flash 3 | direct | 33 | 557,568 | Stored | `2d44359f8b2b1cd7a992dde92b2f12fb9d90dc4a14b16d2a06fa17f0bd701f15` |

The Windows handoff binary ran the live 4,096-position comparison and also matched the 33-position Nano digest in Rust-only pinned mode. The 2,065-position run used build `39ee6599dd2e526356b87e4f9f5c41fd8512b95ccda0c3016deb196753218b88`. The original short direct runs used `a559ecf2443a51a3085dd66bfe8ef77d1516e58919ec2473893c1ae109f55e43` and the short matrix run used `1070afcb526b2c8572f8d7be9452edcfb04a9a2b768139f439ac8f93c70975ab`. Those first short runs preceded the helper integration. Flash verified all three original source shards and used identical input bytes to the saved reference. It exercised one routed attention block. Flash recurrent checkpoint execution, a grouped Flash segment, a full 52-block run, and full Nano generation still need direct GPU qualification.

**Load and memory** The 2,065-position run used about 100% host CPU on both sides. The 4,096-position run measured 99.88% CPU for Rust and 100% for the reference. Rust reported 3,627,835,268 device bytes for the two Nano blocks, and 6,255,101,380 for the Flash block. Admission on the 4,096-position Nano run took 54.66 seconds including the checkpoint hash. The 256 warm 16-row tiles had an observed median near 4.88 ms. This excludes replay, hash and load. The observed Flash admission time was 694 seconds including reading the three shards. These are diagnostic measurements under contention, unsuitable for ranking kernels or estimating production throughput.

## Operator and transfer gates

* The Windows handoff binary passed **18 of 18 direct** and **18 of 18 matrix-policy** [pinned expert fixtures](tests/native/vectors.json). Each combined Nano or Flash geometry with MXFP4, Q8_0 or FP16 and the shapes (rows, selected, resident) of (8, 8, 15), (16, 10, 10) and (16, 1, 1). The harness checked the input digest, every returned product, two warm repeats, kernel selection and the device log. FP16 used the FP32 accumulation kernel in both modes. An earlier repeat stopped at the busy-GPU guard. The two complete reports used separate fresh runs.
* The ignored `cuda_helper_roundtrip` test passed using two independent contexts on **one 5090**. It compared 160 interleaved jobs across unsplit and split F32 banks with non-contiguous helper ownership. This tests transfer and scatter order. It does not qualify PCI routing or concurrency on physical peer devices.
* Verus `--no-cheating --compile` reported **146 verified, 0 errors**. [The additional proofs](device_bounds.rs) cover aligned arena reservations, ring and rollback history, bank limits, unaligned loads and the packed MXFP4 transform. [Executable checks](check.rs) compare the transform to the kernel expression and exercise 65,536 nibble quartets. Shader translation, the driver, file I/O, floating-point math and full graph correctness remain outside the proof boundary.
* Windows tests passed for the worker (8 regular plus the separate hardware test), legacy comparator (4), reference library (174 passed, 6 gated) and port JavaScript (20). Clippy passed for the new worker with warnings denied. The Windows binary import table and Cargo dependency tree showed no Moenet C++ backend. The Linux worker had 5 passing host tests and the accelerator crate had 6. Its dynamic dependencies were the system loader, libc and libgcc_s.
* Repository `npm.cmd test` had 755 passes, 1 failure and 1 skip. The bad-server case in `test/expert-layers.test.mjs` received an aborted operation instead of its expected checksum error. All 18 tests in that file passed on an isolated rerun. The skipped test was specific to copying Linux build sources. No baseline test was edited.

## Offline evidence

CUDA 12.9 assembled the SM61 image and CUDA 13.2 assembled SM75, 80, 86, 89 and 120. Disassembly showed two signed packed dot instructions in the direct kernel and integer matrix instructions only in the 20-entry SM80+ image. The direct-only image had 18 entries. ROCm 7.1.1 Clang 20 emitted the 18 kernels for both AMD architectures. Inspection found native packed dots, the expected wave sizes and three pointer arguments. Intel ocloc 26.40.1 and IGC 2.42.6 compiled all 18 kernels for each of B50, B60 and B70 with SIMD16 and native signed packed dot. Rust target checking succeeded for aarch64-apple-darwin. These are compilation checks. Linux CUDA, Intel, AMD and Apple device runs are pending.

For reproduction use [the hardware test guide](DEVICE.md). Preserve the binary digests, device bindings and load samples with each new result. The pinned control files and local run logs stay outside the source archive.
