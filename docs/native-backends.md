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
| `libmoenet_hip`, `_cuda`, `_sycl`, `_metal` | One library per vendor, each with a baseline path and faster paths |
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
| `MNB_DEVICE_PCI` | The launcher sets this to the HIP worker's PCI address. The worker verifies its own card and any same-backend helper selected by number before the first memory query. It checks other helpers against their own backend before opening each helper. An address mismatch stops loading without printing the address. |
| `HIP_VISIBLE_DEVICES` | Linux launcher, for HIP cards, also as helpers of a worker of another maker: the helpers of the worker's experts and then its own card, by unique id (`GPU-...`) or by number. The numbers in `MNB_DEVICE` and in the worker's report count only these cards. The launcher first runs `moenet-segment-native --devices` with this choice and starts the worker only if every card shows its approved PCI address. Your own `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` stays and gets the same check |
| `MOENET_HIP_RECURRENT` | `new` (default) or `old`, only for the HIP library. `old` keeps the recurrent kernels from before the read-ahead, for comparisons. Both give the same output bits. Anything else is an error |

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
656 MiB above the rest of the estimate, so the planner adds 768 MiB for a native worker on
that card. With CUDA
the worker used up to 516 MiB beyond its own buffers on an RTX 4090 under Linux (7 layers), and 366 to 419 MiB with only
14,600 or 15,800 MiB of the card free (7 and 8 layers). On Windows and on an RTX 50 card this is unmeasured. With SYCL on an Arc Pro B50 the driver counted up to 255 MiB more than the estimate (7 layers, with and
without the tail, 32,768 positions, 16 rows), and 209 MiB more on an Arc Pro B70 (14 layers with the tail). The planner adds 512 MiB for these two chips and 768 MiB for every other one. `gpu-cards.mjs` holds the figures.

**Host buffers of AMD workers on Linux.** ROCm by default places the buffers that a worker shares with the GPU, and the
save areas of its queues, in ordinary process memory. When the Linux kernel compacts memory it may move those pages, also
because another program asked for memory. The driver then stops all queues of the worker and starts them again. If such a
stop fails, the driver may reset the card, and a failed reset can need a reboot. moenet therefore starts its GPU programs
with `HSA_USE_SVM=0` and `HSA_USERPTR_FOR_PAGED_MEM=0`, which put this memory under the driver's control. If you set either
variable yourself, moenet leaves both alone. To turn this off, set `HSA_USE_SVM=1`, and ROCm uses its own defaults.

Measured on two R9700s with ROCm 10.1.0, one session with three requests per run, 16,384 prompt and 512 output tokens each:

| Setting | Runs | Stops per run | Prompt tok/s | Output tok/s |
|---|---:|---:|---:|---:|
| ROCm's default | 3 | 144, 12, 5 | 726 to 743 | 77.2 to 79.4 |
| Both variables 0 | 3 | 0, 0, 0 | 734 to 739 | 76.1 to 79.9 |
| Only `HSA_USE_SVM=0` | 1 | 4 | 726 to 738 | 77.4 to 78.4 |
| Both 0 and `HSA_ENABLE_SDMA=0` | 3 | 0, 0, 0 | 487 to 497 | 50.3 to 50.9 |

All tokens and logit hashes were equal. This removes one reason for stopping the queues, not the fault in the driver when a
stop fails. Flash, other AMD chips such as the MI50, and other ROCm versions were not tested. ROCm's source reads
`HSA_USERPTR_FOR_PAGED_MEM` in every release we looked at from 3.5 to 10.1. `HSA_USE_SVM` is there in the
releases we looked at from 5.6 on, but not in 5.5 and earlier. There it has no effect, and at least 5.5 can keep the queues'
save areas in process memory.

## Release files

`runtime/backend/build-linux.sh` builds the Linux worker, `libmoenet_hip.so`, the CPU reference and the self-test into
`.cache/linux-native`. It needs Docker and network access, but no GPU. The base image, Ubuntu's packages, AMD's signing key
and the ROCm version are fixed in [`linux.Dockerfile`](../runtime/backend/linux.Dockerfile). Two builds from different folders and
with different job counts gave identical files. The packager compares them with the SHA-256 values in
[`package-binaries.py`](../tools/package-binaries.py), so after a change of the sources, build again and update those values.

~~~bash
bash runtime/backend/build-linux.sh      # CPUS=8 limits the load
bash runtime/backend/sycl/build-linux.sh # libmoenet_sycl.so, into .cache/linux-sycl
bash runtime/backend/cuda/build-linux.sh # libmoenet_cuda.so, into .cache/linux-cuda
~~~

The second script does the same for Intel cards, with oneAPI and `ocloc` at fixed versions in an image of its own. Two builds of
it gave identical files too. The third builds for NVIDIA cards in NVIDIA's own CUDA 13.2.0 image, fixed by its digest, again with
identical files from two builds.

A source checkout looks for the worker next to its [Vulkan build](linux-vulkan.md). To use the native one there:

~~~bash
cp .cache/linux-native/{moenet-segment-native,libmoenet_hip.so} .cache/linux-sycl/libmoenet_sycl.so .cache/linux-cuda/libmoenet_cuda.so "$HOME/.cache/moenet-phase0-vulkan/build/bin/"
~~~

The Windows files come from `runtime/backend/cuda/build.ps1` with `-Out .cache\windows-native`. They are not pinned, like the
other Windows files built by the maintainer. The packager checks that worker and library are recent enough.

**Old CPUs.** The native programs, the CPU reference and `moenet-vulkan-info` run on any x86-64 CPU. Until alpha.12 the reference and
`moenet-vulkan-info` needed AVX2 and stopped with "Illegal instruction" without it, for example on the small Celeron and Pentium
CPUs in many mining rigs. The reference gives the same bits as before. The Vulkan worker still needs AVX2, because llama.cpp does.
`check-old-cpu.sh` runs the programs on an emulated CPU of 2008. Run it on the unpacked archive before a release:

~~~bash
bash runtime/backend/check-old-cpu.sh moenet-*-linux-x64/bin
~~~

`moenet-vulkan-info` comes from the [Vulkan build](linux-vulkan.md), so that one must be built again too, and both sets of
SHA-256 values updated.

At run time the Linux files need glibc 2.38, libstdc++ and the ROCm 10.1 runtime. The library looks for it in `/opt/rocm/lib`
and `/opt/rocm/core-10.1/lib`, because the runtime package alone does not create the first. In a container with only
`amdrocm-runtime10.1`, without a GPU, the library loaded. The CUDA libraries contain the CUDA runtime and need only NVIDIA's driver, 580 or newer:
[NVIDIA's table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) names it for CUDA 13.x.

## Paths

Every backend starts with one **baseline** path that runs the whole model and uses only what all its targets have.
Faster paths sit on top, are offered only when the capability query finds the features, and can always be replaced by
the baseline with `MNB_PATH`. Tuning for a card waits until somebody can test on it, except RDNA4.

HIP offers `dot-wave` next to `dot` wherever the dot product exists. It computes groups of up to four rows in blocks of 64
threads instead of 256. On chips with 64-lane waves such a block is a single wave: it never waits for another one, and it has the
loads of several parts of the sum under way at once. The partial sums and their order are the same, so the bits are too. It is
meant for Vega 20, comes after `dot` in the list of a card and is therefore never chosen automatically.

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

## Large prompt batches

A sparse routed layer is slow in small batches: 16 rows use about 128 of 512 experts, most of them for one row. So the native
worker computes prompt frames that are already waiting as one batch. Nothing changes for its neighbours: frames keep their 16
rows, and every frame gets its own reply, in order.

- **What is joined:** consecutive, full 16-row prompt frames that are in the worker when the card becomes free. It never waits
  for more. Rounds of the output phase, marks between requests and a jump in position always end a batch.
- **How many rows:** the launcher sizes the batch after the layout is chosen, from the memory left on each card: at most 1,024
  rows and half of the rows in flight, so 128 with a pipeline of 16. With less memory it halves this, down to 16. A layout that
  fits without large batches is therefore never refused or changed because of them. The worker checks the free memory again.
- **Not with experts on a second card or a border layer:** those exchanges hold one frame. Such workers compute every frame alone.
- **Switching it off:** `MOENET_GPU_JOIN_ROWS=16` in the launcher's environment. A higher power of two sets another maximum.
- **Timing:** with `MOENET_GPU_TIMING=1` the worker prints one line per run of the card, before the lines of its frames:
  `MOENET_GPU_BATCH ID FRAMES ROWS MS DECODE_MS WAIT_MS QUEUED_MS`. ID is the first frame's sequence number, MS the whole run,
  DECODE_MS the backend's decode call with its copies, WAIT_MS the time from when the first frame could have started until it
  did, and QUEUED_MS the time since that frame arrived. All are host times, not timestamps of the GPU.

## Border layers

A border layer is one routed layer shared by two neighbouring machines. **So far the CPU reference and HIP have it, and Flash
routes can name such a layer.** Complete Flash sessions with one shared layer gave the same tokens and logits as without it, on R9700s and with a simulated 42 ms link.
The Linux lab also reported matching tokens, hashes and rollbacks with a middle worker sharing two layers at `18c9f23`. That run used a separate coordinator patch and a simulated link. The second machine owns the attention or recurrent part, state, rollback, shared expert and final sum.
The first machine holds some of the experts. Behind its last layer it runs the layer's router and its own chosen experts, and
sends the choice and these products after the ordinary frame. That is one trip, as before.

- This works because router and experts read the residuals before the layer's attention changes them.
- **Calls:** `mnb_border_bind_v1` and `mnb_border_route_v1` in the first machine, `mnb_border_choice_v1` in the second. The
  experts use the existing pools and `mnb_place_experts_v1`, so either machine may spread its share over several cards.
- **First version:** float32 frames and products, one message per batch. Compressed frames and a message in two parts are tested
  here but need a comparison of whole requests first. With a compressed frame the first machine has to calculate from the values
  that the second one will rebuild. Otherwise the two would start from different inputs.
- A segment can be second at its first layer and first behind its last one, even with a single layer. Its own layers can have
  experts on another card at the same time. Every layer keeps its own helpers.
- **Message:** `host/border.hpp`. A wrong, missing, repeated or late message ends the request on both sides. The checks
  cover form and identity. They can't show that the first machine calculated correctly.

**In the segment worker** (`host/border-worker.hpp`) the launcher names each part in one line:

| Variable | Machine |
|---|---|
| `MNB_BORDER_FIRST`, with the layer's file in `MNB_BORDER_GGUF` | the first one, in the worker of its last card |
| `MNB_BORDER_SECOND` | the second one, in the worker of its first card |

The line is `moenet-border-v1 MODEL-SHA256 ROUTE LAYER BLOCK PADDING id,id,...`, with the experts of the first machine. Flags 32
(sends) and 64 (expects) in the ready frame confirm the parts. On the pipes a message follows the frame of its batch:

- The first machine's worker writes the frame, then runs router and experts, then writes the message.
- The second machine's worker gets the frame and starts. It reads the message when the block asks for the choice.
- The native worker leaves request and route at zero and counts its own batches. The launcher fills in the numbers of the
  session before the message goes to the other machine, and checks and removes them there.
- SIGTERM inside a message ends the worker as at the end of its input. That batch has no reply.

`moenet-native-check --backend cpu --path baseline --small --check-border` (or `--backend hip --path matrix`) compares shared layers with uncut ones, with all
machines on one device. It covers 1 to 16 rows, several shares, three machines with a middle one that has every kind of share, rollback, rebuilt frames, damaged messages and
planted errors. It says nothing about speed or a network. Add `--flash` for the other model's layer sizes,
and leave out `--small` for full-size layers with 64 experts (several minutes on a CPU).

## Small cards and testers

`mnb_segment_create` takes any number of consecutive blocks from one. One routed block needs about 1.8 GB of weights
plus its state (estimate from the file sizes), so it fits a card with 3 GB free. `moenet-native-check` builds a small
model from generated codes and scales, compares every operation and whole blocks with the CPU reference, tests rollback
and prints the card, the path, the result and a short speed figure. It prints no serial numbers, addresses, host names
or file paths. Without `--path` it runs every kernel path that the device offers, except the "fp4" paths, whose
arithmetic is different: those must be named. Before each compared weight product another input goes through the same
operation, so a kernel that writes nothing cannot pass on old buffer contents.

**`--small` is only a quick check. A result counts only without it.** The small model has fewer heads and 256 positions, so
some parts of the kernels never run there. Two errors planted in the HIP key selection and six in the SYCL attention
passed `--small` and were found at full size.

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
| Whole segment, real inputs | median err <= 1e-2, and cosine >= 0.99 for 99% of rows (both replaced, see the second correction) |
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

**Batches above 16 rows** exist only for prompts and only on backends with `mnb_rows_v1`. `moenet-native-check --rows N` checks
one of N rows, up to 4,096 (`--small --rows N` for the generated model alone). Use at least 512: the small model has only 4
experts per row, so its smaller batches never reach HIP's grouping for large batches. Backends that split the attention of a
large batch do so only with a long context, so one more check decodes 4,096 rows through a full-size attention block, in
batches of 1,024 and of 16.

**Before a changed HIP kernel runs on a card**, run `runtime/backend/hip/check-stand-in.sh FOLDER`. It compiles the kernels for the
CPU, puts an unreadable page next to every buffer, and stops when a kernel leaves its memory or a lane misses a barrier. On a
card, such an error is a page fault or a hang. It doesn't replace the test on the card: it can't see errors of the GPU compiler
or of queues.

- All limits above hold unchanged, with one exception that was **added after a finding, 2026-12-31**: a row whose result is
  smaller than a tenth of the typical (median) row of its batch counts as that tenth when its error is judged. The first
  large batches on Intel cards missed 1e-5 in one row of 64: its two outputs nearly cancel to 0.7% of the typical row, so an
  ordinary absolute error of 3e-7 typical rows became 3.9e-5 of the row itself. The same row, computed in a batch of 16, had
  the same bits and the same error: more rows only make such a row likely. The limit stays 1e-5, and batches of up to 16
  rows are judged as before. The self-test prints how many rows used this and the worst error without it. An error planted
  only in such rows, 1e-5 of a typical row, is found.
- The same rows go through batches of 16 and through every larger size. A backend with `MNB_ROWS_EXACT` must give the same
  bits. Without it, 90% of the rows must stay within twice the reference's own last-bit spread, or 1e-5 if that is more.
- Repeats, and rollbacks after and into a large batch, must be bit-identical on every backend.

Up to 16 rows the result never depends on the batch size, in any bit.

The self-test was itself tested with 26 errors planted one at a time in copies of the CPU reference: wrong experts,
scales, ties, norms and stale states, and eight mistakes in the wiring of a block. It found all of them. Two of the
wiring mistakes change a block by less than 1e-2, and for those only the proof tells them from flipped codes. Errors of
kinds that nobody planted may still slip through. Five more, for whole segments, are listed below.

One such gap is known and closed: with 16 or 24 experts, a tie between two groups of 32 experts never occurred, and a CUDA
router with that error passed. The small model has 96 experts since then. Errors planted in the HIP kernels showed two
more: no expert was ever chosen by all 16 rows of a batch, and the recurrent keys were only 64 wide, so a lost 16th row
and an incomplete sum over 128 values passed. The small model now covers both.

**Second correction, 2026-12-29: no limit on the size of whole-segment errors holds at full size.** The first limits were
a median of 1e-2 and a cosine of 0.99 for 99% of rows. Correct code failed both. How far a last-bit difference grows
depends on the blocks and their number, and a row either agrees to about 1e-7 or, once an 8-bit input code has flipped,
is off by about 1e-2. A few rows make far bigger jumps. Any quantile that happens to sit between two such groups jumps
from run to run. What was tried, all limits set in advance and each one dropped after correct code had failed it:

| Rule | Why it was dropped |
|---|---|
| Median up to 1e-2 | Correct code: 1.4e-2 on blocks 20 to 28, 3.4e-2 on blocks 12 to 19 |
| Median and 90% up to 1.5 times the reference's own spread, one device run | Two 4-bit formats failed in the small model with every product and block passing |
| The same with the device on the changed inputs too | The reference in place of the device failed the median in 9 to 24% of draws |
| 1 - cosine up to 1e-2 for 99% of rows | The reference against itself reached 1.0e-2 to 1.1e-2 on blocks 12 to 19 (int8), and up to 3.3e-2 with NVFP4 |
| 75% and 90% up to 1.5 times, cosine up to 2 times the reference's | Holds in the small model. At full size HIP failed the cosine on two of three paths, all blocks and steps passing |

The rules since then:

- **Wiring, bit for bit, at every size.** The device first runs the blocks one at a time, each on its own output of the
  block before. The whole segment must give the same bits. This needs no reference and has no tolerance.
- **Size of the errors, judged in the small model only.** The reference runs the same rows eight more times, each time
  with every input value moved by one binary32 step up or down (fixed seeds). The device runs on the same nine inputs,
  each compared with the reference on that input. Over all runs, the device's 75% and 90% quantiles may be at most 1.5
  times the reference's, and 1 - cosine for 99% of rows at most 2 times. These factors were fixed on one set of 96 runs
  and confirmed on a second one with other seeds: the reference in place of the device fails in 0.47% and 0.20% of
  4,000 draws (int8 and 4-bit inputs judged together).
- **At full size and on real blocks the same figures are printed for information**, with the reference's own spread.
  With the generated full-size model (int8, 128 rows a run) the reference in place of the device failed the cosine rule
  in 24% of 4,000 draws from 48 runs, and never the 75% or 90% rule. The cause is rare: 0.8 rows a run with 1 - cosine
  above 1e-3.
- How often that happens depends on the size of a device's rounding errors. An exact copy of the reference whose
  products and residual writes are each moved by one binary32 step had 0.5 such rows a run, like the reference on the same
  inputs (0.5; 24 runs). The binary32 copy, whose running sums are off by up to 2e-5, had 4.2 (48 runs). So clearly more
  jumps than the reference has are a hint of inaccurate sums, but not proof of a mistake.
  HIP on an R9700, on the same 24 inputs: `matrix` 1.2 rows a run, in 12 of 24 runs, and `dot` 1.8, in 14 runs, against
  0.5 in 8 runs for the reference. That is far from the binary32 copy, but probably above the reference. The rows are not
  independent, so 24 runs cannot settle it.

So at full size the proof consists of the single products, the steps, each block on real inputs, single rows against
larger batches, rollbacks, and the wiring check. A first run on a new kind of card should also compare a whole session's
checkpoints and tokens with the Vulkan worker's.

Errors planted for this check, in copies of the reference. No single-block check against the reference can see them:

| Error | Small model: 75%, 90%, cosine (limits 1.8e-2, 2.1e-2, 3.7e-4) | Generated model at full size: what finds it |
|---|---|---|
| Recurrent states of two blocks exchanged at every batch | 5.0e-1, 6.1e-1, 3.1e-1 | wiring, one-row batches, rollbacks |
| The same, once | 2.8e-1, 4.1e-1, 2.0e-1 | **wiring only** |
| Attention cache of one block shifted by one row | 5.5e-1, 6.3e-1, 2.8e-1 | wiring, one-row batches, rollbacks |
| One block's mixer update skipped for one row of every batch | 1.2e-1, 1.5e-1, 1.9e-1 | wiring, one-row batches, rollbacks |
| The same, for one row in 128 | 2.8e-2, 4.8e-2, 8.2e-3 | wiring, one-row batches |

In the small model the wiring check finds all five as well. On calibrated blocks 12 to 19 the last error stayed within 1.5
times the spread, and its cosine value was 2.01 times the reference's, so sizes alone say little there.

Two of the 26 earlier errors also ran at full size, in their faint forms: two streams exchanged on input, and a mixer
update missing in one value of one row. The proof by steps finds both.

What the wiring check cannot see: a mistake that a block makes in the same way when it runs alone. That is the task of the
single-block checks against the reference.

**Long contexts, same day.** The self-test now also runs the steps of the indexed attention near position 32,768. A wrong
order of the counts for positions from 1,024 on, planted in the HIP key selection, passed all other attention checks.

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
| Vega 20 gfx906 | none | yes (`sdot4`) | not listed | dot, dot-wave, baseline | compiled only. [Guide](mi50.md) |
| CDNA gfx908, 90a, 942, 950 | MFMA | yes (`sdot4`) | ROCm | dot, baseline | compiled only |
| CUDA Ampere sm_80, sm_86 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | path tested: its code and the PTX ran on an RTX 4090. No Ampere card |
| CUDA Ada sm_89 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | tested on an RTX 4090, see "CUDA backend" |
| CUDA Hopper sm_90 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | compiled only |
| CUDA Blackwell sm_100 | tensor cores, int8 (`mma` 16x8x32) | yes (`dp4a`) | CUDA | matrix, dot, baseline | compiled only |
| CUDA Blackwell sm_120 (RTX 50) | tensor cores, int8 and FP4 | yes (`dp4a`) | CUDA | matrix, dot, baseline and explicit fp4 | **tested** on Windows RTX 5090 with synthetic blocks. No RTX 5080 yet |
| SYCL Xe1 Arc Alchemist (dg2) | XMX | yes (`dp4a`) | oneAPI | matrix, baseline | compiled only. The baseline path ran on bmg_g21, the matrix path with 8 outputs nowhere |
| SYCL Xe2 Battlemage bmg_g21 (Arc Pro B50) | XMX | yes (`dp4a`) | oneAPI | matrix, baseline | tested, also in a session next to an R9700, see [`native-sycl.md`](native-sycl.md) |
| SYCL Xe2 Battlemage bmg_g31 (Arc Pro B70) | XMX | `dp4a` expected, not looked at | oneAPI | matrix, baseline | tested, also in a session as the only worker card, see [`native-sycl.md`](native-sycl.md) |
| SYCL Xe2 Lunar Lake (lnl_m) | XMX | `dp4a` expected, not looked at | oneAPI | matrix, baseline | compiled only. The same two paths ran on bmg_g21 and bmg_g31 |
| SYCL Xe-LP (tgl, dg1, rkl, adl) | none | yes (`dp4a`) | - | baseline | compiled only. The same path ran on bmg_g21 |
| Metal, Apple family 10 (M5) | Metal 4 tensor operations | none | macOS | matrix, simd, baseline | simd and baseline **tested** on an M5 Max with synthetic blocks. matrix there not yet in this version, see [below](#metal-backend) |
| Metal, Apple family 7-9 (M1-M4) | none; simdgroup matrices in binary32 | none | macOS | simd, matrix, baseline | **tested** on an M4 with synthetic blocks |

HIP self-test on an R9700, 2026-12-29, **passed on all three paths**: 438 checks with the small generated model, 342 with public
blocks 20-22, 951 with calibrated blocks 12-19 and 192 with the calibrated last blocks 38-39. With the generated model at
full size `matrix` and `dot` passed as well, and `baseline` passed its 143 checks in a run of its own. All
22 errors planted in the HIP kernels were found, two of them only at full size.

HIP attention searches every position held. Fourteen routed layers, 16 rows, moenet's Node client, back to back, median ms
per batch, one run each on a busy machine:

| Positions held | Before | Keys loaded once |
|---|---|---|
| 0 | 20.8 | 19.6 |
| 8,192 | 25.1 | 20.3 |
| 14,336 | 28.1 | 18.3 |

**HIP against the Vulkan worker of alpha.11.** The same fourteen layers plus the last blocks (`--tail`), a window of 32,768
positions, moenet's Node client, one R9700. Two runs each in the order Vulkan, HIP, HIP, Vulkan, no other work on the AMD
cards, but the CPU was busy with other jobs. Median ms per batch, both runs:

| Rows | From position | HIP, back to back | Vulkan, back to back | HIP, after 40 ms idle | Vulkan, after 40 ms idle |
|---|---|---|---|---|---|
| 1 | 2,325 | 8.4, 8.5 | 7.8, 9.6 | 9.8, 9.8 | 13.5, 14.5 |
| 4 | 2,025 | 11.0, 11.0 | 11.9, 12.6 | 12.0, 12.3 | 17.2, 19.6 |
| 4 | 18,409 | 11.4, 12.1 | 13.6, 14.5 | 12.6, 12.7 | 22.1, 23.3 |
| 4 | 30,697 | 11.1, 12.0 | 15.6, 19.9 | 12.2, 13.1 | 24.1, 24.5 |
| 16 | 0 | 18.3, 18.8 | 24.5, 25.0 | 19.5, 20.2 | 32.9, 32.9 |
| 16 | 16,384 | 18.7, 19.0 | 25.2, 25.3 | 20.1, 20.2 | 33.9, 34.9 |
| 16 | 28,672 | 19.6, 19.6 | 26.2, 38.3 | 21.0, 21.2 | 35.1, 37.8 |

So with one row back to back and a short text HIP is not faster. Generation has pauses between batches, so there the
columns after idle time count. An earlier pair of runs gave the same picture.

**One hour of repeated requests** on one R9700: 360 requests, 163,215 batches with prompts of 4,096 and 14,000 rows and
rollbacks. Every request gave the same bits as the first of its length. The memory of the card and of the process did not grow.

**Whole sessions with the release files.** Two R9700s served as the Linux site, with registration, `--resident`, `--tail`,
16,384 prompt tokens, 16 rows and depth 12, over a simulated link of 42 ms and 265 Mbit/s. The coordinator and its first
routed layers ran with Vulkan on the first of the two cards, not on a Windows PC. Other jobs ran on the machine. These are
the requests with 256 output tokens, two each with `mxfp4` and one each with `mxfp4-q8`.
Both directions share the simulated bandwidth, which limits the prompt more than a real link of that speed would:

| Model files | Linux workers | Prompt, tok/s | 256 output tokens, tok/s |
|---|---|---|---|
| `mxfp4` | HIP | 612-622 | 25.7-26.7 |
| `mxfp4` | Vulkan | 495-528 | 19.5-19.8 |
| `mxfp4-q8` | HIP | 613 | 28.1 |
| `mxfp4-q8` | Vulkan | 446 | 19.7 |

With each set of files, HIP and Vulkan gave the same token at all 256 prompt checkpoints and the same output, for two prompts
with 16 and 256 output tokens. The logits do differ. The gap between the two best tokens changed by 0.13 to 0.15 in the median
and by up to 2.7, while the closest choice in these texts had a gap of 0.3. No hash is equal, and another text can end
differently after a close choice. Repeating both prompts in a resident `mxfp4` session gave identical bits.
Without `--tail` the tokens were the same again, with 416 (HIP) and 402 tok/s (Vulkan) for the prompt, because full replies fill
this link, and 26.0 and 18.5 tok/s for the output.

**An unmodified alpha.11 coordinator with HIP workers** (same set-up, `mxfp4`, two requests each with 16 and 256 output tokens
in one resident session): the same tokens and the same bits as with the new coordinator, and the same tokens as its own
Vulkan session. HIP reached 615-630 tok/s for the prompt and 27.0-27.9 for the output, Vulkan 409-442 and 18.9-19.3. The
Vulkan session ran later, with other jobs on the neighbouring cards. The Windows program itself was not part of this test:
its JavaScript ran on Linux with a Linux build of the decoder.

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
- Dot products on Intel: read from the machine code Intel's compiler generated, see [`native-sycl.md`](native-sycl.md).

## CUDA backend

`runtime/backend/cuda/build.sh OUTPUT_DIR` builds one library with code for sm_80, 86, 89, 90, 100 and 120a, and PTX that the
driver compiles for other cards. It needs CUDA toolkit 13.x in a container, and no card. `build.ps1` does the same on Windows
and also builds the self-test. `build-linux.sh` makes the release file for Linux. See the [Windows build and verification notes](native-windows.md).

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

Self-test on an RTX 4090, 2026-12-29, with the current rules, **passed on all three int8 paths**: 438 checks with the small
generated model, 429 at full size, 285 each with the public and the calibrated Q8_0 weights (blocks 12-13, recorded inputs),
951 with calibrated blocks 12-19 and 192 with the last two blocks, 38-39. In detail:
- Single products and steps are off by 9e-7 at most. Input codes, repeated runs, single rows and rollbacks are bit-identical.
- Some composite results are above 1e-3 and pass only with the proof by steps. In all proofs the chained steps give exactly
  the result of the fused kernels.
- The sm_80 and sm_86 code and the PTX, compiled by the driver, also pass the small model on this card.
- 33 errors planted one at a time in the CUDA kernels were all found, three of them only at full size or with 96 experts. Two
  of them sit where the last write of a block shares a launch with the first read of the next. Every block alone passes with
  them; the wiring check and the limits for the whole small model find them. Only the 7 newest errors ran on the current kernels.

Path `fp4`, **emulated on the RTX 4090**, against its own reference: passed with the generated model at small and at full size,
with public and calibrated blocks 12-13 (recorded inputs), and with block 3, whose expert 74 does not fit. It also ran in `moenet-segment-native` over its pipe with
seven layers: batches of 4 and of 16 rows gave the same bytes, also after a rollback of 7 rows.

An earlier limit on the cosine of whole segments failed on calibrated blocks 12-19 with int8. The reference alone missed it
too, so it was replaced: see the second correction above.

At full size a few rows make big jumps (1 - cosine above 1e-3). Counted over 24 changed inputs, `matrix`, int8, the generated
model with 128 rows: CUDA had them in 13 runs, the reference in 11 with one last-bit change of the input and in 14 with two.
Per run that is 1.7 rows for CUDA, and 0.7 and 1.2 for the reference. Neighbouring rows jump together, nearly always where the
reference jumps too. So there is no sign of a wrong sum, but a small effect of binary32 rounding is possible.

Errors planted in the FP4 kernels were all found, 10 of 10 with the current self-test: wrong scales, a wrong clip divisor, wrong ties, a dropped output row, a skipped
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

The Windows RTX 5090 passed the generated small and full cases on all three int8 paths and hardware FP4. A live Windows session with the Linux workers remains unverified.

## Metal backend

`runtime/backend/metal` needs macOS 14, an M1 or newer and the Command Line Tools. The shaders are
part of the library as text, and macOS compiles them when the device is opened. To test a Mac, run
`sh runtime/backend/metal/check-mac.sh` and send us the archive that it names.

**State on 2026-12-30**, on an M5 Max with macOS 27.0.1: `simd` and `baseline` pass the full self-test. `matrix` was missing there,
because its shaders used `char` where Apple's header accepts only `int8_t`. The tester's own correction of the same two places
passed 0 of 143 full-size checks. The version here has not run on an M5 yet.

On an M4 MacBook Air with macOS 26.6.2, SDK 15.2 and Apple clang 16, all three paths pass the full self-test. Median ms per batch,
4 Nano blocks, back to back:

| Rows | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| matrix | 7.7 | 8.6 | 10.8 | 14.0 | 23.6 |
| simd | 6.6 | 7.5 | 10.1 | 16.3 | 29.5 |
| baseline | 6.9 | 8.4 | 14.1 | 25.4 | 47.0 |

After 40 ms without work, batches of 1 to 8 rows take up to twice as long.

| Path | Products | Needs |
|---|---|---|
| `matrix` | One Metal 4 tensor operation (int8 x int8 -> int32) per block of 32 inputs, 8 or 16 rows by 64 outputs. Runs on the matrix units of an M5's GPU cores, by shaders on older chips | macOS 26 |
| `simd` | Dot products in binary32, with the inputs loaded once per simdgroup and passed on by broadcast. A block's sum is an integer of at most 2^19, so binary32 is exact | M1 |
| `baseline` | 32-bit integers | M1 |

Both faster paths use the kernel of `simd` for the experts. `matrix` fills fewer than 8 rows up to 8, because Apple's header allows no
smaller operations. All three paths share one layout: tiles of 64 outputs, the 34 or
17 bytes of every file block split into codes and scale, no value changed.

- **Measured on an M5 Max** (40 cores, macOS 27.0.1, 2026-12-30) with a separate probe, not with this library: the tensor operation of
  16 x 64 x 32 gives exact int32 sums, and with the scales of every 32 inputs it does 5.0e12 products per second against
  0.68e12 with simdgroup matrices.
- **Proof when opening.** The faster paths are compared with `baseline` on made-up codes, first with scales of 1, where every
  result must be equal, then with other scales. A path that fails is not offered.
  The self-test and `moenet-segment-native --devices` (`missingPaths`) then say why.
- **Tensor operations.** How the elements of a result are dealt to the 32 threads is up to macOS. A thread can have more slots than
  elements: 32 slots with 16 valid ones for 8 rows on an M5. The shaders have room for 64 and skip the invalid ones. If
  operations of 8 rows don't work, the path uses 16 rows for everything, and the self-test says so.
- **Choice.** All paths add the same integers and scale them in the same order, so they give the same bits. The launcher therefore
  lets the worker time all paths after loading, on its own layers, and take the fastest for 1, 2, 4, 8 and 16 rows. This takes a
  few seconds at most. The line `MOENET_GPU_KERNELS` in the worker's log shows the times and the choice. A path must be 5% faster to
  replace one before it in the list, so a near tie always ends the same way. The self-test takes another path in every batch, with
  rollbacks, and compares all bits. If the proof when opening finds any different bit, the worker keeps one path.
  `MOENET_GPU_FIXED_PATH=1` also keeps one path, the first in the list. Without the launcher, `MNB_PATH` alone fixes a path, and
  `MNB_OPTIONS=kernels=measure` allows the choice.
- **Safe math.** Metal compiles with fast math by default, whose division is not correctly rounded, so the codes would be wrong.
- **Subnormal numbers.** Apple GPUs before family 11 may read them as zero. That affects only MXFP4 scales of 2^-127 and 2^-128.
- **Identity.** Apple GPUs have no PCI address, so the library has no `mnb_device_location`.
- **Memory.** The CPU and the GPU use the same memory. `memory_total` is what macOS recommends for the GPU, `memory_free` counts
  only this process. Other programs need memory too.

**Emulation.** `metal/emulate/build.sh` compiles the same shader files as C++ on Linux, with threads of a group as fibers, and puts
them behind the same host code. The normal self-test then runs on it. This checks arithmetic, logic, address spaces and barriers
that some threads miss. It can't check Metal's compiler, its math functions, memory ordering or speed, nor `engine_metal.mm`.
`tensor-test`, built with it, runs the tensor products alone with several ways to deal the elements.

Results of 2026-12-30: the small model passes on all three paths, 0 of 146 checks failed on each. 30 of 30 errors planted in
the kernels and the host code were found, four of them by the proof when opening. Twelve more were planted for the tensor
operations. The compiler, `tensor-test` or the proof when opening finds each. Two of them only break operations of fewer than
16 rows: then the self-test passes with larger operations, and only its line `no tensor operations below 16 rows` shows it.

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
