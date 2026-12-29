# Native GPU backends: design

Goal: run moenet's routed layers with CUDA, HIP and SYCL kernels instead of llama.cpp's Vulkan kernels. The Vulkan
worker stays, unchanged, as the fallback for every other card.

Interface: [`runtime/backend/moenet_backend.h`](../runtime/backend/moenet_backend.h), version 1. It is frozen and only
grows. It contains the exact arithmetic, so it is also the specification for a new backend.

Three things changed after the freeze on 2026-12-29. They are part of version 1, because nothing had shipped with it:
- Input scales below 2^-126 count as zero. Before, their reciprocal could overflow and the codes were undefined.
- Repeated rollbacks share one window, and a target outside it is refused. Before, only the distance of a single rollback
  was limited, so a second one could have reached a state that was already overwritten. The text now also says that part
  of a batch can be rolled back, so a row's result may not depend on its batch.
- The step checks `MNB_CHECK_CODES` to `MNB_CHECK_UPDATE` were added.

Added later the same day: the optional function `mnb_device_location`.

## Parts

| Part | Contents |
|---|---|
| `moenet-segment-native` | Pipe protocol, GGUF reader, position checks, choice of backend. Loads neither Vulkan nor llama.cpp |
| `libmoenet_cpu` | Plain arithmetic. The reference for every device path |
| `libmoenet_hip`, `_cuda`, `_sycl` | One library per vendor, each with a baseline path and faster paths |
| `moenet-native-check` | Self-test for testers. Needs no model files |

The worker keeps the RDG3 ready frame, the 16-byte headers and the float32 residuals of today's worker, so the
JavaScript side, the network protocol and an unmodified peer do not change.

**The model's last blocks (`--tail`).** With `MOENET_RETURN_HEAD=1` and `MOENET_TAIL_GGUF`, blocks 38 and 39 join the
segment, and the worker returns the normalised row, 3,072 values instead of 9,216. The conditions are those of the Vulkan
worker: the slice ends with block 37 and the tail is a file of its own. The last step, `rms(X hc_head_read, output_norm)`,
runs on the host in binary64, so a backend needs nothing new for it. On the CPU reference, 96 rows agree with a separate
calculation to 3e-8.

**Choosing a backend.** The JavaScript side starts the worker with a device called `Vulkan<N>` and removes every
`MOENET_*` variable from its environment. The native worker therefore accepts that name and reads its own variables:

| Variable | Meaning |
|---|---|
| `MNB_BACKEND` | `hip`, `cuda`, `sycl`, `cpu` or `vulkan`. Default: the first native backend that supports the card, else Vulkan |
| `MNB_PATH` | `baseline` or another path name. An unusable path is an error, never a silent change |
| `MNB_DEVICE` | Native device index for each Vulkan number, for example `1,0`. Required when the backend sees more than one card |

Vulkan and native device numbers can differ, and the JavaScript side starts every worker with the same environment, so
`MNB_DEVICE` lists all cards. The mapping must be checked on each machine before live use. `moenet-segment-native
--devices` prints the usable devices of all native backends as JSON, with the PCI address where the backend provides
`mnb_device_location`, which is what tells two equal cards apart. The fallback starts the
untouched Vulkan worker before anything is read from the pipe. The CPU backend is never chosen automatically.

These defaults matter only when somebody starts the worker by hand. In a session, `--backend native` makes the JavaScript
side ([`gpu-native.mjs`](../runtime/wan/gpu-native.mjs)) read `--devices`, match every card by its PCI address, and set all
three variables itself. Inherited `MNB_*` variables are removed. The worker must confirm backend, device and path on its
`MOENET_GPU_DEVICE` line before the session starts, and nothing falls back. A backend without `mnb_device_location`
cannot be used in a session. Options, model files and commands are in the
[quickstart](gpu-quickstart.md#native-gpu-workers).

**Peers.** The network protocol still names cards `Vulkan<N>`, so the other side may run anything, alpha.11 included. A site
announces its workers (backend, path, expert format, file hashes) when it registers. An older server ignores the field, and
an older worker is reported as `unreported`.

**Memory in the planner.** Attention state is 1,280 bytes per position and block, as with Vulkan. A recurrent block takes
`786,432 * (rollback + 2) + 67,584 * (rollback + rows + 4)` bytes, which is 8,902,656 with 7 positions and 16 rows. The
formula is the HIP backend's allocation, and two R9700s in one session matched it to the byte. `MOENET_GPU_MEMORY` prints what
a worker's backend allocated. The GPU runtime needs more around it. On an R9700 with 16 routed layers the total was up to
656 MiB above the rest of the estimate, so the planner adds 768 MiB per native worker. The CUDA
library used about 450 MiB beyond its own buffers on an RTX 4090 under Linux (7 layers, path `matrix`). On Windows and on an
RTX 5090 this is unmeasured.

## Release files

`runtime/backend/build-linux.sh` builds the Linux worker, `libmoenet_hip.so`, the CPU reference and the self-test into
`.cache/linux-native`. It needs Docker and network access, but no GPU. The base image, Ubuntu's packages, AMD's signing key
and the ROCm version are fixed in [`linux.Dockerfile`](../runtime/backend/linux.Dockerfile). Two builds from different folders and
with different job counts gave identical files. The packager compares them with the SHA-256 values in
[`package-binaries.py`](../tools/package-binaries.py), so after a change of the sources, build again and update those values.

~~~bash
bash runtime/backend/build-linux.sh      # CPUS=8 limits the load
~~~

A source checkout looks for the worker next to its [Vulkan build](linux-vulkan.md). To use the native one there:

~~~bash
cp .cache/linux-native/{moenet-segment-native,libmoenet_hip.so} "$HOME/.cache/moenet-phase0-vulkan/build/bin/"
~~~

The Windows files come from `runtime/backend/cuda/build.ps1` with `-Out .cache\windows-native`. They are not pinned, like the
other Windows files built by the maintainer. The packager checks that worker and library are recent enough.

At run time the Linux files need glibc 2.34, libstdc++ and the ROCm 10.1 runtime. The library looks for it in `/opt/rocm/lib`
and `/opt/rocm/core-10.1/lib`, because the runtime package alone does not create the first. In a container with only
`amdrocm-runtime10.1`, without a GPU, the library loaded. The Windows library contains the CUDA runtime.

## Paths

Every backend starts with one **baseline** path that runs the whole model and uses only what all its targets have.
Faster paths sit on top, are offered only when the capability query finds the features, and can always be replaced by
the baseline with `MNB_PATH`. Tuning for a card waits until somebody can test on it, except RDNA4.

## Numbers and storage

- Weights are never rounded or requantized. A backend may repack a tensor if every value stays exact.
- Experts stay in their 4-bit codes on the card and are widened to int8 in registers. Single-expert products are limited
  by memory bandwidth, so 8-bit storage would cost speed. It also makes the matrices that do not fit one scale per row
  ordinary cases: the scale per 32 values is kept.
- Q8_0 layers keep one weight scale per 32 values, and every input gets one run-time scale per 32 values.
- FP8 and FP4 are optional capabilities. Neither the interface nor the storage needs them.
- Differences from llama.cpp: the input scale stays binary32 (llama.cpp's CPU code rounds it to binary16), and BF16
  weights multiply binary32 inputs (llama.cpp's CPU code rounds those inputs to BF16). Both are more exact.

## State and rollback

Attention keys, values and index keys are stored by position, so moving the end back is enough. A recurrent layer keeps
a snapshot of its state after each of the last `max_rollback + 1` rows, about 1 MB each, and rollback selects one.
Nothing is recomputed, so rollback is bit-identical by construction. With 7 positions this costs about 8 MB per
recurrent layer. Repeated rollbacks share one window: a target more than `max_rollback` below the largest end since the
last reset is refused. Part of a batch can be rolled back, so a row's result may not depend on the size of its batch.

## Small cards and testers

`mnb_segment_create` takes any number of consecutive blocks from one. One routed block needs about 1.8 GB of weights
plus its state (estimate from the file sizes), so it fits a card with 3 GB free. `moenet-native-check` builds a small
model from generated codes and scales, compares every operation and whole blocks with the CPU reference, tests rollback
and prints the card, the path, the result and a short speed figure. It prints no serial numbers, addresses, host names
or file paths. Without `--path` it runs every kernel path that the device offers, except the "fp4" paths, whose
arithmetic is different: those must be named. Before each compared weight product another input goes through the same
operation, so a kernel that writes nothing cannot pass on old buffer contents.

On a shared card: do not start above 62 C, and pause at 77 C.

## Pass limits

Set on 2026-12-29, before any device kernel existed. `err` is the L2 norm of the difference divided by the L2 norm of
the CPU reference, per row.

| Check, from the same input | Limit |
|---|---|
| LINEAR, every tensor type | err <= 1e-5 for every row |
| ROUTER | same experts, unless the scores at the cut differ by less than 1e-6; weights err <= 1e-5 |
| MIXER, FFN | err <= 1e-3 for every row |
| One whole block | err <= 1e-3 for 99% of rows. The others must be explained by a different expert or key at the cut |
| Rollback, repeated runs on one card and path | bit-identical |
| Whole segment, real inputs | median err <= 1e-2 (replaced, see the second correction), and cosine >= 0.99 for 99% of rows |
| Against llama.cpp's CPU output | median err not above 1.1 times that of today's Vulkan worker |

The second quantization inside FFN can turn a tiny difference into a different code, hence 1e-3 there. If a limit
fails, it is reported as failed.

**Correction, 2026-12-29: correct code failed the 1e-3 limits for MIXER, FFN and whole blocks.** A copy of the CPU
reference that computes in binary32 instead of binary64 failed them, by up to 4.1e-3, and so did the first CUDA and SYCL
kernels, whose single products agree to about 1e-7. The cause: a last-bit difference flips an 8-bit input code of a
later product, and one flip costs nearly 1e-3 of a row. Shown on blocks 20 to 28 with real inputs: the binary32 copy
differs by up to 7.2e-3 in single rows, and by at most 2.2e-7 once every product gets identical inputs.

The rule since then:

- Every step between the products is checked on its own from identical inputs (`MNB_CHECK_CODES` to `MNB_CHECK_UPDATE`)
  at 1e-5, input codes bit for bit.
- MIXER, FFN and whole blocks keep the 1e-3 limit. Above it they pass only with **proof by steps**: the self-test does
  the same operation step by step on the device, in the order that the header prescribes, each step fed with the result
  of the one before. Every step must agree with the reference on those inputs to 1e-5, and the last step must give the
  device's own result to 1e-5.
- Even with proof, never above 1e-2. **This cap was chosen after seeing the results above.**
- The proof is checked below 1e-3 too, because a small mistake in the wiring shows up only there.

The self-test was itself tested with 26 errors planted one at a time in copies of the CPU reference: wrong experts,
scales, ties, norms and stale states, and eight mistakes in the wiring of a block. It found all of them. Two of the
wiring mistakes change a block by less than 1e-2, and for those only the proof tells them from flipped codes. Errors of
kinds that nobody planted may still slip through. Five more, for whole segments, are listed below.

One such gap is known and closed: with 16 or 24 experts, a tie between two groups of 32 experts never occurred, and a CUDA
router with that error passed. The small model has 96 experts since then. Errors planted in the HIP kernels showed two
more: no expert was ever chosen by all 16 rows of a batch, and the recurrent keys were only 64 wide, so a lost 16th row
and an incomplete sum over 128 values passed. The small model now covers both.

**Second correction, 2026-12-29: the median limit of 1e-2 for whole segments was wrong as well.** Correct code failed
it: 1.4e-2 on blocks 20 to 28 and 3.4e-2 on blocks 12 to 19 (SYCL), with every block and step passing. How far a last-bit
difference grows depends on the blocks and their number, so no fixed figure fits. The rule since then:

- Every block of the segment must pass alone first, on real inputs: the reference's own output of the block before. A
  segment result without that counts for nothing.
- The reference then runs the same rows three more times, each time with every input value moved by one binary32 step
  up or down (fixed seeds). That spread is printed. The device's median and its 90% quantile must not exceed 1.5 times
  the reference's, or 1e-5 where the spread is smaller still. **The 1.5 was chosen after seeing the results above.**
- The cosine limit stays as it was.
- **Changed later the same day:** the device runs on the three changed inputs as well. Each of its four runs is compared
  with the reference on the same input, and the errors are pooled, as the reference's are. Before, a single device run
  was compared with the pooled spread of three. The factor 1.5, the 90% limit, the cosine limit and the step checks did
  not change.

That change followed a failure too. Two emulated 4-bit input formats failed the median limit in the small model on CUDA
(1.29e-2, limit 7.5e-3) with every product and every block passing. There a run agrees to about 2e-7 until its first input
code flips and is near 1e-2 afterwards, so the median of one run mostly says when that happened: over 24 runs of the
reference itself it ranged from 1.7e-7 to 1.6e-2. The old figure is still printed, but not judged. All 31 errors planted
in the reference are found with the changed rule. The 18 planted in the HIP kernels were found with the rule before it.

| Whole segment, 128 rows, calibrated file | Median | 90% of rows |
|---|---|---|
| Blocks 12 to 19, the reference after last-bit changes | 3.26e-2 | 9.23e-2 |
| Blocks 12 to 19, the binary32 copy of the reference | 3.32e-2 | 9.49e-2 |

Errors planted for this check, in copies of the reference. No single-block check can see them:

| Error | Small model (4 blocks) | Blocks 12 to 19 |
|---|---|---|
| Recurrent states of two blocks exchanged at every batch | found | not run |
| The same, once | found | found, median 2.9e-1 |
| Attention cache of one block shifted by one row | found | not run |
| One block's mixer update skipped for one row of every batch | found | not run |
| The same, for one row in 128 | found by the 90% quantile and the cosine | **missed by the spread limits** (1.04e-1, limit 1.4e-1), found by the cosine: 1.8e-2, limit 1e-2 |

So where the spread is wide, a rare error can hide below 1.5 times the spread. Only the cosine limit found it there, and
correct code came close to that limit too (8.6e-3). The comparison of one-row and larger batches also finds this error,
in the small model, because it depends on the batch. A rare error that doesn't would be hard to see.

One trap for 32-bit kernels: the binary32 copy missed the 1e-5 limit for steps in the indexed attention of block 17, with
1.9e-5. The cause is a single running total of the softmax weights over up to 2,048 keys. With only that total in binary64
the error is 2.9e-6. Add the weights in several parts instead.

An intermediate idea, a limit of 3 times the reference's own spread under last-bit changes, was dropped: it failed a
CUDA result whose cause was proven, and a mistake in the self-test once made that limit so wide that it checked nothing.

## The reference against llama.cpp

Public files, recorded inputs, llama.cpp's CPU backend. Errors are per row, as above.

| Comparison | Median | 90% of rows |
|---|---|---|
| Block 20 (recurrent), 16 rows | 4.9e-3 | 5.4e-3 |
| Block 22 (attention), 16 rows | 3.4e-3 | 3.6e-3 |
| Block 20, with llama.cpp's two extra roundings added to the reference | 1.5e-7 | 1.4e-3 |
| Block 22, the same | 5.6e-8 | 4.8e-5 |
| Blocks 20 to 28, 256 rows | 1.7e-2 | 4.4e-2 |
| Blocks 20 to 37, 512 rows | 2.9e-2 | 8.6e-2 |
| Blocks 20 to 37, 512 rows, the Vulkan worker instead of the reference | 3.1e-2 | 7.8e-2 |

The two roundings are llama.cpp's: it rounds the scale of every input block to binary16, and inputs to BF16 before
products with BF16 weights. The backends here do neither. The rows that still differ with both added are flipped codes:
with llama.cpp's own input for each recorded product, the worst row differs by 4.8e-5.

**A difference of 1 to 2% over nine blocks is not a bug by itself.** The model amplifies the smallest change: moving
every input value by its last bit changes llama.cpp's own output after nine blocks by 1.5% (median), and the
reference's by 1.5% as well. Compare single steps and single blocks to find errors, not whole segments.

## Support table

States: **tested** on that card, **path tested** (the same path ran correctly on another card), **compiled only**,
**not built**. Only the first means that a card is known to work.

| Target | Matrix unit for int8 | int8 dot product | Vendor support | Planned paths | State |
|---|---|---|---|---|---|
| CPU | - | - | - | reference | tested, see above |
| RDNA4 gfx1201 | WMMA | yes (`sudot4`) | ROCm | matrix, dot, baseline | **tested**, all three paths (R9700) |
| RDNA4 gfx1200 | WMMA | yes (`sudot4`) | ROCm | matrix, dot, baseline | path tested |
| RDNA3 gfx1100-1103, 1150, 1151 | WMMA, gfx11 operand form | yes (`sudot4`) | ROCm, most | dot, baseline | path tested |
| RDNA2 gfx1030-1032, 1034 | none | yes (`sdot4`) | ROCm: gfx1030 only | dot, baseline | baseline path tested, dot compiled only |
| RDNA1 gfx1011, gfx1012 | none | yes (`sdot4`) | not listed | dot, baseline | baseline path tested, dot compiled only |
| RDNA1 gfx1010 | none | **none** | not listed | baseline | path tested |
| Vega 20 gfx906 | none | yes (`sdot4`) | not listed | dot, baseline | compiled only |
| CDNA gfx908, 90a, 942, 950 | MFMA | yes (`sdot4`) | ROCm | dot, baseline | compiled only |
| CUDA Ampere sm_80, sm_86 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | path tested: its code and the PTX ran on an RTX 4090. No Ampere card |
| CUDA Ada sm_89 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | tested on an RTX 4090, see "CUDA backend" |
| CUDA Hopper sm_90 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | compiled only |
| CUDA Blackwell sm_100 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | compiled only |
| CUDA Blackwell sm_120 (RTX 50) | tensor cores, int8 and FP4 | yes (`dp4a`) | CUDA | matrix, dot, baseline; by name: fp4 | compiled only |
| SYCL Xe1 Arc Alchemist (dg2) | XMX | see below | oneAPI | matrix, baseline | not built |
| SYCL Xe2 Battlemage (bmg) | XMX | see below | oneAPI | matrix, baseline | not built |
| SYCL Xe-LP (tgl, dg1, rkl, adl) | none | see below | - | baseline | not built |

The AMD paths ran only on an R9700, with 32 lanes per wave. Targets whose dot product is another instruction (`sdot4`)
count as compiled only for that path, and so do Vega 20 and CDNA altogether, because they have only 64-lane waves.
Please run `moenet-native-check` on any card that is not marked **tested**.

Where this comes from:
- AMD instructions: each builtin was compiled for each target with the ROCm 10.1 clang. Dot product support is not
  uniform inside RDNA1. The generic targets `gfx9-generic` and `gfx10-1-generic` have no dot product either, so a
  generic code object serves only the baseline there. FP8 matrix instructions compile for gfx1200 and gfx1201 only
  among those tried. Not tried one by one: gfx1033, 1035, 1036, 1152 and 1153, which are taken from their group.
- "Vendor support": AMD's list for ROCm 10.2. "Not listed" cards may still work, without AMD's support.
- Vega 20 is not CDNA in AMD's naming (CDNA starts at gfx908). It is a target because the project asks for it.
- Ampere: NVIDIA's table for compute capability 8.6 (RTX 3090) has INT8, INT4, BF16, FP16 and TF32 tensor core inputs
  and no FP8, FP6 or FP4. sm_80 and sm_86 also differ in shared memory (163 KB against 99 KB per block), so tile and
  buffer sizes come from the device query.
- Intel: the matrix extension lists int8 with K 32 and M up to 8, and N 8 for dg2 and arl_h but N 16 for bmg, lnl, ptl
  and pvc. Devices without XMX are not in its
  tables and using it there throws, so Xe-LP must never reach that code. Kernels ask `matrix_combinations` first.
- CUDA, read on 2026-12-29. NVIDIA's CUDA Programming Guide, section 5.1, "Input Data Types Supported by Tensor Core
  Acceleration", lists INT8 for 8.0, 8.6, 8.9, 9.0, 10.0 and 12.x. INT4 ends with 8.9, FP8 starts with 8.9 and FP4 with
  10.0. PTX ISA 9.5: the int8 form of `mma` with shape m16n8k32 requires sm_80 or higher, `dp4a` sm_61 or higher. Both were
  also compiled for sm_80, 86, 89, 90, 100, 103, 120 and 121 with toolkit 13.2: `dp4a` becomes one instruction
  (`IDP.4A.S8.S8`) on each.
- Dot products on Intel cards were not looked up. Their author fills in those cells from vendor documents.

## CUDA backend

`runtime/backend/cuda/build.sh OUTPUT_DIR` builds one library with code for sm_80, 86, 89, 90, 100 and 120a, and PTX that the
driver compiles for other cards. It needs CUDA toolkit 13.x in a container, and no card. `build.ps1` does the same on Windows
and also builds the self-test. **It has not been run on Windows yet**: see [native-windows.md](native-windows.md).

Paths: `matrix` (int8 `mma`, the default), `dot` (`dp4a`) and `baseline` (plain integer arithmetic). They share one weight
layout and differ only in how the integer sums are formed. No path uses FP8.

### FP4 experts on Blackwell

The path `fp4` gives the experts NVFP4 inputs and multiplies on the FP4 tensor cores. Everything else in the model runs as in
`matrix`. It changes the model's results, so it is **never chosen automatically**: `MNB_PATH` or `--path` names it.

- Expert weights: NVFP4, an E4M3 scale for 16 values and one binary32 factor an output row. Inputs, rounded at run time: E2M1
  with an E4M3 scale for 16 values and one binary32 step a row. Power-of-two input scales were tried and dropped: they
  cost more accuracy.
- **No weight value changes.** The scales are converted at load. A row whose scales span more than 2^17 does not fit, and its
  matrix then takes the int8 product. Among all 28,672 expert matrices of the model that is one: block 3, expert 74, `ffn_down`.
- Instruction: `mma.sync.aligned.m16n8k64...mxf4nvf4.block_scale.scale_vec::4X`, 64 inputs at a time. It needs the target
  **sm_120a**; code built for plain sm_120 refuses this path. sm_100 has another instruction (`tcgen05`) and is not covered.
- NVIDIA leaves the order and rounding of the sums open, and a figure in its documentation does not say clearly which lane gives
  the scales of which rows. So opening a path first tries every pair of codes with every pair of scales on the card, exactly,
  finds the lane order from that, and refuses the path if neither order fits.
- `fp4-decoded` computes the same in software. It is **emulated, for checking only**: slow, not listed, not tuned. The CPU
  reference has a path of the same name, written separately from the CUDA code. The self-test compares `fp4` with that
  reference and says so, and always runs `matrix` against the int8 reference as a control.
- Loading seven routed layers (12.8 GB) from the file cache took 5.3-5.6 s, and 4.7-5.0 s for `matrix`. The weights take 0.6%
  more memory, and the conversion needs none beyond that. On an RTX 4090, with the emulated path.
- A pass says that the kernels compute what is specified, not that the model stays accurate with 4-bit inputs.

Self-test on an RTX 4090, 2026-12-29, **passed on all three int8 paths**: 423 checks with the generated model at small and at
full size, 279 each with the public and the calibrated Q8_0 weights (blocks 12-13, recorded inputs), and 165 with calibrated
block 17. In detail:
- Single products and steps are off by 9e-7 at most. Input codes, repeated runs, single rows and rollbacks are bit-identical.
- Some composite results are above 1e-3 and pass only with the proof by steps. In all proofs the chained steps give exactly
  the result of the fused kernels.
- The sm_80 and sm_86 code and the PTX, compiled by the driver, also pass the 423 checks on this card.
- 26 errors planted one at a time in the CUDA kernels were all found, three of them only at full size or with 96 experts.

Path `fp4`, **emulated on the RTX 4090**, against its own reference: passed with the generated model at small and at full size and
with public and calibrated blocks 12-13 (recorded inputs). It also ran in `moenet-segment-native` over its pipe with
seven layers: batches of 4 and of 16 rows gave the same bytes, also after a rollback of 7 rows.

**Open:** the limits for a whole segment. Calibrated blocks 12-19 with int8 miss the cosine limit on all three paths (1.2e-2 at 99%
of rows, limit 1e-2), while every step and every single block passes and the median and 90% errors equal the reference's own
spread. With other generated inputs `fp4` has missed segment limits too. Whether the reference alone does so is being measured.
Until then these count as failures.

Errors planted in the FP4 kernels were all found: wrong scales, a wrong clip divisor, wrong ties, a dropped output row, a skipped
expert, wrong row factors and steps, and an instruction that reads its scales in another order. Wrong ties were missed at first;
the self-test now has inputs for them. A copy that takes the scale rows from exchanged lanes, as a card might, was recognised.

Speed on that card, **limited to 150 W (its default is 450 W)**, recorded inputs after a 2,048-row prompt, host copies included,
back to back, median ms per batch. Other jobs were using the CPU, and a benchmark may have been running on another card behind
the same PCIe root. Seven routed layers (blocks 12-19), next to moenet's Vulkan worker on the same card:

| Backend | 1 row | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Vulkan, from position 256 | 3.3 | 3.5 | 5.2 | 9.0 | 13.4 |
| Vulkan, from position 2,304 | 2.6 | 3.3 | 5.6 | 9.4 | 13.7 |
| CUDA, `matrix`, first version | 2.7 | 3.0 | 3.7 | 4.8 | 7.4 |
| CUDA, `matrix`, after two rounds of tuning | 2.4 | 2.7 | 3.2 | 4.3 | 6.7 |
| The same, 20 ms idle before each batch | 2.1 | 2.3 | 2.6 | 3.3 | 4.3 |

So CUDA takes about half the time at 8 and 16 rows and gains little at 1 and 2. The Vulkan times include the worker's own
hand-over of a batch and vary more from batch to batch. Continuous work is slower than work with pauses because the card
reaches its power limit and lowers its clock. Neither backend has been timed at the card's full power. The other paths, first
version, 12 routed layers at 16 rows: `dot` 37.9 ms, `baseline` 49.1, `matrix` 13.0.

Attention searches every position held, so a batch costs more late in a long text. The same seven layers, 32,768 positions, one
run each. CUDA was called in process, Vulkan over its pipe from Node, on a busy machine:

| Positions held | Vulkan, 4 rows | Vulkan, 16 rows | CUDA, 4 rows | CUDA, 16 rows | CUDA before, 4 rows | CUDA before, 16 rows |
|---|---|---|---|---|---|---|
| 0 | 4.8 | 14.2 | 2.7 | 6.7 | 2.8 | 6.5 |
| 8,192 | 5.8 | 15.5 | 3.2 | 7.0 | 3.3 | 7.3 |
| 16,384 | 6.2 | 15.4 | 3.4 | 7.1 | 3.4 | 7.8 |
| 30,000 | 8.1 | 16.6 | 3.5 | 7.6 | 3.7 | 8.9 |

"Before" is the search that read every key once per row. It now reads a key once for 8 rows. The output has the same bits up to
position 30,960. Five errors planted in the new search were all found.

GPU timestamps for 16 rows, 6.4 ms of kernels in total: expert products 2.2, dense 8-bit products 1.6, recurrent state 0.6,
residual streams 0.4, float products 0.3, everything else about 1.3.

Not done: a run on any other card, the Windows build, and a run behind the JavaScript side.

## What can break a card we have not seen

| Risk | Rule |
|---|---|
| wave32 or wave64, SIMD16 or SIMD32 | The baseline does not depend on the size. Other paths ask for one and check it |
| Limit per allocation | One buffer per tensor, and experts split when `max_allocation` is smaller |
| No 64-bit atomics | None are used |
| Alignment | Host pointers have 4-byte alignment. 34- and 17-byte blocks are split into aligned arrays at load |
| No FP16 or BF16 arithmetic | The baseline converts with integer operations and computes in binary32 |
| Display watchdog | On `MNB_IS_DISPLAY` devices no submission may run for more than about 100 ms, loading and warm-up included |
| No large BAR | Uploads and downloads use staging copies, never direct writes to device memory |
| Driver differences | Kernels are built ahead of time. The report prints the driver version, and features are queried |
| Division and denormals | Quantization needs correctly rounded division. Each backend sets the compiler flag and the check covers it |

A target that cannot be run here is built with the vendor's compiler for that exact architecture, and the generated
code is searched for instructions the target does not have. That proves only that it compiles.

## Moving the coordinator's parts over later

The coordinator's card still runs blocks 0-2, 38 and 39, the embedding, the output head and the MTP head in llama.cpp.
Not built, but the interface leaves room for it:
- Blocks 0-2, 38 and 39 are already covered: recurrent mixers with a dense or no feed-forward part.
- `MNB_PART_EMBED`, `_HEAD` and `_MTP` are reserved. They need added functions for token IDs in, and logits or the best
  candidates out, plus tensors without a block number (`token_embd`, `output`, `output_norm`, `hc_head_read`).
- The MTP block uses the attention and routed parts described here, without the residual streams. It also needs
  `eh_proj`, its norms and its own cache.
- The embedding and the output head are the same in the main and MTP files, so one copy can serve both.
- Sampling, the tokenizer and the draft policy live in the decoder, which would have to be separated from llama.cpp.
  That is the larger part of the work.

## Licences

moenet is MIT. Radiance and the Glint decision server are Apache-2.0. Code taken from either keeps its notice, is marked
as changed, and is listed in `THIRD_PARTY_NOTICES.md` with the Apache licence text (and Radiance's NOTICE entries that
apply).
