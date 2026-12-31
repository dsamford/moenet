# SYCL backend (Intel GPUs)

`libmoenet_sycl` implements [`runtime/backend/moenet_backend.h`](../runtime/backend/moenet_backend.h) for Intel cards. The
source is in `runtime/backend/sycl/`:

| File | Contents |
|---|---|
| `common.hpp` | Weight layouts, exact number conversions, activation functions |
| `baseline.hpp` | The whole model as plain work items |
| `matrix.hpp` | The two integer products on the matrix engine (XMX) |
| `moenet_sycl.cpp` | Loading, state, block order, checks and the C interface |
| `build.sh`, `build.ps1` | Build with Intel's oneAPI compiler on Linux and Windows |
| `build-linux.sh`, `linux.Dockerfile` | The same build in a fixed container, for releases |
| `tools/bench.cpp` | Speed for 1 to 16 rows, back to back and with idle gaps |
| `tools/replay.cpp` | Decodes recorded rows and compares the output with recorded outputs |

## Installation on Ubuntu 24.04

Releases contain `libmoenet_sycl.so`, but not the Intel runtime it needs: Intel's licence allows passing those files on only under
terms of its own. Install these packages from their publishers. They take about 1 GB of disk.

~~~sh
# 1. Intel's SYCL runtime, from Intel's repository
sudo mkdir -p /etc/apt/keyrings
wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor | sudo tee /etc/apt/keyrings/oneapi.gpg >/dev/null
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" | sudo tee /etc/apt/sources.list.d/oneapi.list
sudo apt update && sudo apt install intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2=2026.2.2-5 libhwloc15 libgomp1

# 2. The Level Zero loader and the GPU driver, from their GitHub releases
mkdir intel-gpu && cd intel-gpu
wget -O level-zero.deb https://github.com/oneapi-src/level-zero/releases/download/v1.28.2/level-zero_1.28.2%2Bu24.04_amd64.deb
wget -O igc-core.deb https://github.com/intel/intel-graphics-compiler/releases/download/v2.42.6/intel-igc-core-2_2.42.6%2B23070_amd64.deb
wget -O gmm.deb https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/libigdgmm12_22.10.2_amd64.deb
wget -O driver.deb https://github.com/intel/compute-runtime/releases/download/26.40.40196.8/libze-intel-gpu1_26.40.40196.8-0_amd64.deb
sha256sum -c <<'EOF'
df339abcc8872b3d30887b8845c62a9768db943debcdd96a900b573a02a12cae  level-zero.deb
e20539632f2d99875d8f8b225d5da58b31f98baa54bb47c6328aa98ec473ab9d  igc-core.deb
053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d  gmm.deb
d9c86b2bb195baea6936c2708846cd1fceeadc39bc5e167f728858a5ca6fb86e  driver.deb
EOF
sudo apt install ./*.deb && sudo ldconfig
sudo usermod -a -G render,video "$LOGNAME"   # then log in again
~~~

- **Do not use Ubuntu 24.04's own `libze1`.** Intel's 2026.2 runtime crashes with that version (1.16.1). The library detects it and
  lists no Intel card. 1.20.2 to 1.28.2 worked.
- No `setvars.sh` and no environment variable is needed.
- `./moenet inventory` must then list the card under `native`, backend `sycl`, with the path `matrix` and the same PCI address as under
  Vulkan. If something is missing, only the Intel card is refused. Other cards are not affected.

## In moenet

`--backend native` selects this backend for any discrete Intel card for which the library reports kernels. moenet knows the Arc Pro B50 and
the Arc Pro B70 by their PCI IDs (8086:e212 and 8086:e223). Other cards run the
[self-test](gpu-quickstart.md#which-gpus-work) on the machine before their first session.

- **A B70 can be the only worker card.** It then holds 14 of the 28 routed layers and the tail, for which the driver counted
  24.6 GiB with 16,384 prompt tokens. Mesa may list the card as "Intel(R) Graphics (BMG G31)".
- **A B50 needs a second card in the same Linux machine with the four segment files**, for example an R9700. With 16 GB it holds 7 of the 28 routed
  layers, and a single RTX 5090 cannot hold the other 21.
- Two different cards differ in speed. moenet times both before the first session and shares out the layers accordingly.
  `--layer-ms` replaces that measurement.

## Build and check from source

This section is for testing a source revision. `runtime/backend/sycl/build-linux.sh` builds the released Linux library instead. The
Windows package does not include a SYCL library. Use a fresh output directory so the checker,
CPU reference and SYCL library come from the same revision. No model files or network connection are needed for the generated checks.

On x86-64 Linux, install a C++17 compiler with OpenMP, Intel oneAPI DPC++ (tested with 2026.2), an Intel GPU driver
and `ocloc` for ahead-of-time compilation. Run these commands from the checkout root in a shell with oneAPI initialized.
The library from `build.sh` finds Intel's runtime only in such a shell, so initialize each new one that runs the checker or worker,
including after the build. The released library needs no such step. For a default Linux installation,
run `source /opt/intel/oneapi/setvars.sh` once in that shell. Adjust the path for a custom installation. If the loader
reports a missing library even though `libmoenet_sycl.so` is present, check its dependencies with
`ldd .cache/intel/libmoenet_sycl.so` in the same shell.

~~~bash
bash runtime/backend/build.sh .cache/intel
bash runtime/backend/sycl/build.sh .cache/intel
.cache/intel/moenet-native-check --backend sycl --small
.cache/intel/moenet-native-check --backend sycl
~~~

For portable device code only, prefix the second command with `MNB_SYCL_TARGETS=spir64`. On Windows the equivalent
build is experimental. Use a oneAPI x64 developer prompt with VS 2022 C++ tools and start PowerShell there
for both the build and subsequent runs so Windows can locate the oneAPI runtime DLLs.
The first command builds only the CPU reference, checker and native host. The CUDA toolkit is unnecessary.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -OnlyHost -Out .cache\intel
powershell.exe -NoProfile -ExecutionPolicy Bypass -File runtime\backend\sycl\build.ps1 -Out .cache\intel
& .\.cache\intel\moenet-native-check.exe --backend sycl --small
& .\.cache\intel\moenet-native-check.exe --backend sycl
~~~

Stop on a failed command. Use `--device N` to select a native ordinal and `--path baseline` or `--path matrix` to isolate one
path. Without a path filter the checker exercises all advertised Intel paths. Record the complete full-size output, device,
driver, compiler and revision. A small run only checks basic operation.

### Before a changed kernel runs on a card

On a card, one wrong address resets the engine and leaves the process hanging. `runtime/backend/sycl/tools/check-stand-in.sh` finds
it on a CPU device first. It runs the self-test with the real matrix kernels at batches of up to 2,048 rows. The ESIMD operations
are plain C++ there, and every buffer lies between two unreadable pages, so an access outside of it ends the program.

It was written after a test kernel read past the end of a table and reset two cards on 2026-12-31. With that error put back, the
stand-in crashes in the same test. It doesn't cover the compiler's ESIMD code, the matrix unit itself, or a wrong address
inside another valid buffer.

### Optional recorded-row tools

These tools use device zero. On Linux, build next to the libraries and substitute the paths to a compatible MXFP4
segment covering blocks 20–28 and your own recordings.

~~~bash
g++ -std=c++17 -O2 runtime/backend/sycl/tools/bench.cpp -ldl -o .cache/intel/bench
g++ -std=c++17 -O2 runtime/backend/sycl/tools/replay.cpp -ldl -o .cache/intel/replay
.cache/intel/bench --backend sycl --gguf segment-2.gguf --blocks 20-28 --rows 1,4,5,16 --gaps 0,40
.cache/intel/replay sycl baseline segment-2.gguf 20-28 in.bin 128 16 out.bin reference.bin
~~~

Block numbers are inclusive, 0–39. The benchmark needs at least three batches. Gap values are nonnegative milliseconds.
Both tools accept as many rows per batch as the backend does (64, or up to 4,096 for a backend that offers more) within a
maximum of 1,048,576 positions. `--total N` decodes the same `N` rows with every batch size and compares the results. Replay reads the first `TOTAL` rows from
each recording. Every file must have at least that many complete rows, with no trailing partial row. Each Nano row is
9,216 little-endian binary32 values. Comparison files are optional. Nonfinite values and undefined cosine comparisons
fail the run. Choose a fresh output path for every replay and disregard partial results if the process exits with an error.

## Paths

- **baseline**: every operation, in 32-bit integers and binary32, with no fixed subgroup size and no matrix unit. The source
  uses no dot-product function either, but Intel's compiler recognises the integer sums and emits its `dp4a` instruction
  for every target tried, Xe-LP included. The results are the same bit for bit.
- **matrix**: the same, except that Q8_0 and expert products run on XMX as int8. Offered only when the device's
  `matrix_combinations` query lists int8 with 8 rows, 32 inputs and 8 or 16 outputs. One instruction covers one block of 32
  inputs, so each block keeps its own weight scale and input scale.

Opening the matrix path first runs one small product on both paths and compares them. A library without matrix code for the
card, or a driver that computes something else, gives an error that names the baseline path.

`MNB_PATH` or `mnb_open_options.path` chooses a path. Options (`key=value;key=value`): `max_alloc` (bytes, to test the splitting
of experts), `staging` (bytes copied per loading step), `profile=1` (times per step on stderr; it waits after every step, so
the total is slower than normal), `sort_from` (rows from which the jobs are sorted by expert) and `scores` (bytes of attention scores
per piece). The last two never change a result. `recurrent=plain` or `recurrent=staged` forces one of the two recurrent kernels, see
[Large batches](#large-batches).

## Large batches

The backend takes up to 2,048 rows per batch, for prompts. A row's result and state have the same bits at every batch size.

- **Experts:** the jobs of a batch are sorted by expert. One kernel then multiplies up to 32 rows of an expert and reads its weights
  once for all of them. The matrix instruction takes 8 rows at a time.
- **Attention:** scores and probabilities are computed in pieces of at most 64 MB, but at least 16 rows.
- **Recurrent blocks:** the convolution state keeps only the rows that a rollback or the next batch can need. There are two kernels
  for the update. *Staged* keeps the state in registers for the whole batch and reads its inputs through local memory, 16 rows at a
  time. It needs a key width of 128, 3 update steps, a multiple of 32 values, sub-groups of 16 and about 39 KB of local memory. Every
  other shape or device gets *plain*. The two agree within rounding, not bit for bit. `profile=1` names the one that ran, and
  `recurrent=staged` fails where that kernel doesn't fit. On an Arc Pro B60, two routed blocks with recurrent layers took 8% less time
  with *staged* at 5 rows, 11% at 16 and 41% at 1,024.

A block with experts on a second card still takes at most 16 rows.

Prompt rows per second for blocks 3 to 5 (3 routed layers, public file, generated inputs, 8,192 rows per figure), 2026-12-31:

| Rows per batch | B50 | B60 | B70 |
|---|---|---|---|
| 16 | 1,384 | 2,012 | 2,615 |
| 32 | 1,853 | 2,840 | 3,725 |
| 64 | 2,449 | 3,910 | 5,260 |
| 128 | 3,326 | 5,377 | 7,388 |
| 256 | 4,454 | 6,870 | 9,918 |
| 512 | 5,612 | 8,299 | 11,978 |
| 1,024 | 6,357 | 9,298 | 13,398 |
| 2,048 | 6,756 | 9,785 | 14,260 |

Outputs are bit-identical over all sizes and on all three cards. Real text chooses other experts, so its speed can differ. Sorting
starts at 16 rows (`sort_from`): below 12 rows it takes longer than it saves, 3 to 7% at 5 rows, and at 16 rows it saves 4 to 7%.

## Storage

Experts stay at 4 bits per weight, with one exponent byte per 32. The codes are only reordered: 16 outputs side by side on
Xe2 and the baseline, 8 on Xe1. They become int8 in registers. A table holds the address of every expert, so a tensor can be
split over several allocations where the device limits their size. Q8_0 scales stay binary16. Nothing is rounded.

## Compiler flags that matter

| Flag | Why |
|---|---|
| `-fp-model=precise` | `icpx` defaults to fast floating point |
| `-foffload-fp32-prec-div`, `-foffload-fp32-prec-sqrt` | SYCL allows 2.5 and 3 units of error in the last place; the input scales need correct rounding. Intel's pages disagree about the default, so both are set. The driver gets `-ze-fp32-correctly-rounded-divide-sqrt` |
| `-fsycl-device-code-split=per_kernel` | A device only loads kernels it can run |

The SYCL headers define every `__SYCL_TARGET_INTEL_GPU_*` macro as 0 or 1. Code must test the value, not `defined()`.

## Targets

`build.sh` makes ahead-of-time code for the targets below and portable code (SPIR-V) that the driver compiles on first use
on other Intel GPUs.

| Target | int8 matrix tile (M x N x K) | `dp4a` in the generated code | binary64 |
|---|---|---|---|
| bmg_g21, bmg_g31, lnl_m (Xe2) | 8 x 16 x 32 | yes | yes, used by the compiler for integer remainders |
| dg2_g10, g11, g12 (Xe1) | 8 x 8 x 32 | yes | none in the code |
| tgllp, rkl, adl_s, adl_p, adl_n, dg1 (Xe-LP) | none | yes | none in the code |

Sources: the tiles are from the table "Intel XMX Supported Combinations" in the specification of
[`sycl_ext_oneapi_matrix`](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_matrix/sycl_ext_oneapi_matrix.asciidoc),
and for bmg_g21 also from the device query. `dp4a` was found by compiling a dot product for each family member except
bmg_g31, lnl_m, dg2_g11 and dg2_g12 and reading the machine code. The whole library's code was searched for tgllp, dg2_g10
and bmg_g21.

## Test states

| Card | State |
|---|---|
| Arc Pro B50 (bmg_g21), Linux, Level Zero driver 1.18.40196 | Both paths tested on the card. The matrix path also ran in a session beside an R9700 |
| Arc Pro B70 (bmg_g31), Linux, the same driver | Both paths tested on the card. The matrix path also ran in a session as the only worker card |
| Arc Pro B60 (bmg_g21), Linux, the same driver | Both paths tested on the card, see [below](#results-on-the-b60-2026-12-30). The matrix path also ran in a session beside a B70 and a B50 |
| Lunar Lake | Compiled only. The same two paths ran on the B50 and B70 |
| Alchemist (dg2) | Compiled only. The baseline ran on the B50; the 8-wide matrix kernels have never run |
| Xe-LP (tgl, rkl, adl, dg1) | Compiled only. The baseline ran on the B50 |
| Windows, any card | **Untested.** `build.ps1` and the Windows build have never been run |

No card with a small allocation limit was available. The splitting was tested on the B50 with `max_alloc` at 1 GB and 300 MB on
one routed attention block: the outputs were bit-identical to those without a limit, on both paths. At 40 MB loading stops
with an error, because one tensor or buffer needs more in one piece.

## Results on the B50, 2026-12-29

All checks of the self-test pass on both paths, with the library built for all targets and the kernels described here. 128 rows
unless noted, positions from 0. Recorded rows are real residual rows, recorded with a 2-bit version of the model.

| Weights | Blocks | Rows | Checks failed |
|---|---|---|---|
| generated, full size | 4 blocks | generated, attention also at position 32,767 | 0 of 286 |
| generated, `--small` | 4 blocks | generated | 0 of 292 |
| calibrated | 3-11 | generated | 0 of 672 |
| calibrated | 12-19 | recorded | 0 of 634 |
| calibrated | 20-28 | recorded | 0 of 672 |
| calibrated | 29-37 | output of 20-28 | 0 of 672 |
| calibrated | 22 | recorded, 2,304 rows, past the point where keys are selected | 0 of 114 |
| public | 20-28 | recorded | 0 of 672 |

- Input codes and cached values are bit-identical to the CPU reference. Every single product and step is within 1e-5.
- Many whole blocks, mixers and feed-forward parts are above the original limit of 1e-3 (up to 5.4e-3 for a whole block).
  They pass through the self-test's proof by steps, see [`native-backends.md`](native-backends.md).
- Repeated runs, one row at a time, and rollback by 1 to 7 rows are bit-identical. The two paths gave bit-identical outputs over
  30,960 rows of blocks 20 to 28.
- Against llama.cpp's CPU output (public files, blocks 20 to 37, 512 rows) the median difference is 2.8e-2. For the Vulkan worker
  it is 2.9e-2 to 3.1e-2.

The self-test itself was tested against this backend: 21 errors were planted one at a time in copies of these kernels (18 in
the baseline, 3 in the matrix path), such as a scale from the wrong block, reversed ties, a missing bias or a missing
snapshot. It found all 21, 20 of them with `--small`. The last one, in the selection past position 256, is out of the small model's
reach, so **a result counts only without `--small`**. Opening the matrix path already refuses the 3 matrix errors, so that
check was switched off for them.

### A session with an R9700

One lab session on 2026-12-30 with the files of a release package: two R9700s and the B50 in one machine, without network
delay, public files. It ran through moenet's registration, approval, file check, timing and planning. The prompts had 16,384
tokens in batches of 16 rows, the outputs 256 tokens, with `--tail`. One R9700 and a Linux build of the coordinator stood in for the
Windows site, with 14 layers. The Linux site had 7 layers on the other R9700 (HIP) and the last 7 with the tail on the B50
(SYCL, matrix path). moenet had timed both cards by itself.

- Four requests, alternating between `float32` and `int8` on the link: the same token at all 256 checkpoints and in the output
  as in a session on R9700s only (all HIP, `float32`). The logits differ slightly, as between any two kernels.
- The second request of each link format was bit-identical to the first. 59 of the 76 or 77 drafting rounds rejected part of the
  draft, so the rollback was in constant use.
- 432 to 444 tokens per second in the prompt and 47 to 55 in the output. The machine was running other work.
- The worker used 12.6 GiB by the driver's count.

An earlier session that day used an earlier build of the same kernels. The B50's batches took 18.1 ms for 4 rows, 19.6 for 5 and 33.6
for 16 (medians from position 2,048). The connection was cut once in the prompt and once during the output: the worker ended within
half a second, the card's memory was free again and the small self-test passed.

Not tested: a session over the internet, a B50 with more than 7 layers, several B50s, and a B50 next to an MI50.

## Results on the B70, 2026-12-30

The released library, on a card that another program shared. Both paths, checked as on the B50:

| Weights | Blocks | Rows | Checks failed |
|---|---|---|---|
| generated, full size | 4 blocks | generated, attention also at position 32,767 | 0 of 286 |
| generated, `--small` | 4 blocks | generated | 0 of 292 |
| calibrated | 3-11 | generated | 0 of 672 |
| calibrated | 20-28 | recorded | 0 of 672 |
| calibrated | 22 | recorded, 2,304 rows, past the point where keys are selected | 0 of 114 |

The self-test found the same 21 planted errors on this card, again the last one only without `--small`.

One lab session with packaged files ran through registration, approval, file check, timing and planning, with 16,384-token prompts and
256 output tokens. The B70 was the only worker card, with 14 routed layers and the tail. A Linux build of the coordinator on an R9700 stood in
for the Windows site, without network delay.

- Four requests, alternating between `float32` and `int8` on the link: all 256 checkpoint tokens and all output tokens equal the session on R9700s
  only. Repeats are bit-identical per link format. 58 or 59 of the 76 or 77 drafting rounds rejected part of the draft.
- 472 to 480 tokens per second in the prompt and 55 to 62 in the output. The machine was running other work.
- A batch took 31 to 32 ms for 16 rows and 18.8 ms for 5 (medians for the 14 layers and the tail).
- moenet's own timing before the session gave 1.60 ms per routed layer for 8 rows and 2.59 for 16.

### Sessions over a simulated link

More lab sessions that day ran with layer files, `--tail` and a simulated connection of 42 ms there and back at 265 Mbit/s. The coordinator again
ran on an R9700. Every output matches the session on R9700s only at all 256 checkpoints and in its first 256 tokens. Repeats are bit-identical per
link format. `--draft ahead` and `--draft fixed-4` gave bit-identical logits.

| Worker cards | Routed layers | Draft | Link | Prompt, tokens/s | Output, tokens/s |
|---|---|---|---|---|---|
| B70 | 14 | `ahead` | `float32`, `int8` | 485 to 493 | 31.4 to 32.2 |
| B70 | 14 | `fixed-4` | `int8` | 484 | 29.0 |
| B70 + B50 | 11 + 6 | `ahead` | `float32`, `int8` | 508 to 512 | 30.1 to 31.2 |
| B70 + B50 | 11 + 6 | `fixed-4` | `float32`, `int8` | 508 to 510 | 23.4 to 24.8 |

- Sending ahead discarded about 205 batches per 256 tokens, so the rollback over several batches was in constant use.
- Two outputs through both cards, one per link format, ended by themselves after 2,631 tokens. They are identical and all 48 expected
  facts are right.
- The coordinator was killed during the warm-up, at position 6,016 of the prompt and at 16,451 in the output. Each time the B70's worker site
  ended within 0.3 seconds with exit code 1, no program was left and the card's free memory was the same as before.

These sessions ran before the change in [Keeping the card awake](#keeping-the-card-awake), which `fixed-4` needs most.

Not tested on the B70: a session over the internet, and positions above 32,767.

### Speed on the B70

Blocks 20 to 28 (7 routed layers), public files, median ms per batch of 30, with recorded rows from position 0 on. Pauses are the idle time
before each batch. The machine was also running other work. Vulkan is the worker of v0.1.0-alpha.10 with Mesa, in a private copy that accepts this card.

| From position | Pause, ms | Rows | Vulkan | baseline | matrix |
|---|---|---|---|---|---|
| 112 | 0 | 1 | 10.4 | 6.4 | 5.3 |
| 112 | 0 | 4 | 20.2 | 11.0 | 6.8 |
| 112 | 0 | 5 | 24.1 | 14.0 | 7.6 |
| 112 | 0 | 8 | 33.6 | 15.8 | 9.5 |
| 112 | 0 | 16 | 60.7 | 26.0 | 14.6 |
| 1,192 | 60 | 1 | 19.1 | 7.6 | 6.5 |
| 1,192 | 60 | 5 | 46.3 | 14.5 | 9.0 |
| 1,192 | 60 | 16 | 56.2 | 23.3 | 15.2 |
| 30,000 | 0 | 1 | 12.3 | 8.6 | 7.3 |
| 30,000 | 0 | 4 | 25.8 | 12.6 | 8.4 |
| 30,000 | 0 | 5 | 30.2 | 15.8 | 9.3 |
| 30,000 | 0 | 8 | 40.9 | 17.7 | 10.6 |
| 30,000 | 0 | 16 | 65.1 | 27.5 | 15.5 |

The matrix path with 14 routed layers and the tail on the B70, and with 7 on the B70 followed by 7 and the tail on the B50:

| From position | Pause, ms | Rows | B70 alone | B70 + B50 |
|---|---|---|---|---|
| 112 | 0 | 1 | 10.6 | 16.6 |
| 112 | 0 | 5 | 15.9 | 25.6 |
| 112 | 0 | 16 | 30.2 | 48.0 |
| 1,192 | 60 | 5 | 17.9 | 28.4 |
| 8,192 | 0 | 5 | 18.2 | 28.2 |
| 8,192 | 0 | 16 | 31.3 | 48.7 |
| 30,000 | 0 | 5 | 19.4 | 29.5 |
| 30,000 | 0 | 16 | 32.0 | 49.4 |

### Keeping the card awake

Both cards lower their clock after a short pause. Without work for up to 85 ms, a batch of 5 rows on the B70 (7 routed layers)
took 9 to 10 ms. From 90 ms on it took 17 ms, and one of 16 rows 26 instead of 15 ms. The B50 changed at the same point, from 17 to 23 ms at 5 rows. In the B70's timeline the requested clock
fell from 2,800 to 1,200 MHz in that state. In an output that travels between machines, every round has such a pause: in the `fixed-4` session above,
the B70's 14 layers took 27.8 ms at 5 rows, against 18.8 in the session without a link.

So the library writes one number on the card whenever it has been idle for 50 ms, from a thread with its own queue and memory. It stops 0.9
seconds after the last batch, so a resident worker without a request leaves the card alone. It changes no driver, power or clock setting. Median ms per batch of 5 rows, 7 routed layers:

| Pause, ms | 0 | 60 | 100 | 200 | 330 | 800 |
|---|---|---|---|---|---|---|
| B70, off | 8.3 | 9.2 | 16.6 | 16.6 | 16.6 | 16.6 |
| B70, on | 8.6 | 8.9 | 9.3 | 9.5 | 9.6 | 9.4 |
| B50, off | 15.8 | 17.0 | 23.5 | 23.3 | 28.9 | 24.4 |
| B50, on | 15.8 | 16.6 | 17.0 | 17.5 | 17.3 | 17.6 |

- Outputs are bit-identical with and without it, on both cards.
- An interval of 60 ms was no longer enough with pauses of 800 ms, nor 70 ms with 200, although a batch keeps the clock up for 85 ms.
  Neither the reason for the limit of 85 to 90 ms nor why one small write counts for less is known.
- With pauses of 120 ms between batches, the B70 drew 40 W instead of 15 W on average and the B50 22 W instead of 12 W. The B70's chip was at 39 to
  40 C instead of 36 to 37 C, the B50's at 30 C both times.
- In four sessions with the B70 as the only worker card and `fixed-4` over the simulated 42 ms link (1,024 output tokens each, in the order off, on, on, off), the median 5-row batch of
  all 14 layers and the tail took 27.5, 18.9, 18.9 and 27.4 ms, and the output ran at 30.8, 32.7, 33.0 and 31.1 tokens per second. All four outputs
  and their logits are identical.
- With the B70, B60 and B50 in one worker machine, the same setup gained 17%, see [below](#results-on-the-b60-2026-12-30).
- In pauses of 30 to 40 seconds a loaded worker's card gets no work from the thread: where the driver's counters were compared, on all three cards, they stood still. Mean power in
  these pauses with and without the thread: B70 5 and 9 W (2 runs each), B60 10.6 and 9.4 W (6), B50 9.5 and 7.8 W (5). Single runs scatter between 4 and 14 W.
- With the new library the self-test had no failures. Both paths each: B70 generated weights, calibrated blocks 3 to 37, block 22 with 2,304 rows and public blocks 20 to 28 (4,014 checks); B50 generated weights and calibrated blocks 12 to 28 (1,884); B60 the same as the B70 (4,014).
- `MOENET_GPU_KEEP_AWAKE=0` before `moenet` starts turns it off on that site. Integrated graphics never use it.

## Results on the B60, 2026-12-30

The B60 has the B50's chip with more memory. The library with the keep-awake thread, both paths, 128 rows unless noted:

| Weights | Blocks | Rows | Checks failed |
|---|---|---|---|
| generated, full size | 4 blocks | generated, attention also at position 32,767 | 0 of 286 |
| generated, `--small` | 4 blocks | generated | 0 of 292 |
| calibrated | 3-11 | generated | 0 of 672 |
| calibrated | 20-28 | recorded | 0 of 672 |
| calibrated | 22 | recorded, 2,304 rows | 0 of 114 |
| calibrated | 12-19 | recorded | 0 of 634 |
| calibrated | 29-37 | generated | 0 of 672 |
| public | 20-28 | recorded | 0 of 672 |

That is 4,014 checks without a failure. moenet's timing gave 2.26 ms per routed layer for 8 rows and 3.68 for 16. With nothing else on the card, 21.09 of 22.45 GB were free.

With the new library, three Arc cards ran in one worker machine over the simulated 42 ms link: 9 routed layers on the coordinator's R9700, 9 on the B70,
6 on the B60 and 4 with the tail on the B50. `fixed-4`, `int8`, 16,384-token prompt, 1,024 output tokens:

| Order | Keep-awake | 5-row batch in the output, median ms, B70 / B60 / B50 | Prompt, tokens/s | Output, tokens/s | Average W, whole run, B70 / B60 / B50 |
|---|---|---|---|---|---|
| 1 | off | 19.7 / 17.5 / 16.9 | 712 | 25.3 | 43 / 31 / 23 |
| 2 | on | 10.7 / 11.0 / 12.4 | 716 | 29.7 | 54 / 37 / 28 |
| 3 | on | 10.7 / 11.0 / 12.4 | 719 | 29.6 | 55 / 37 / 27 |
| 4 | off | 19.7 / 17.5 / 16.9 | 718 | 25.4 | 43 / 32 / 23 |

The thread gains 17% output speed here, against 6% with the B70 alone. Tokens and logits are identical in all four runs. The
tokens equal those of the B70-only sessions, and all 256 checkpoints equal the session on R9700s only.

Not tested on the B60: a session with it as the only worker card.

### Speed on the B50

Blocks 20 to 28 (7 routed layers, 2 of them with attention, 12.8 GB), public files. Recorded rows, repeated every 4,096, were
decoded from position 0 to 30,959, with 30 timed batches per figure. The same program fed all three workers through the same
pipe, which adds to every figure, most of all at few rows. Median ms per batch divided by 7:

| Positions | Rows | Vulkan | baseline | matrix | matrix before the attention change |
|---|---|---|---|---|---|
| 0 to 1,055 | 1 | 3.02 | 1.65 | 1.38 | 1.47 |
| 0 to 1,055 | 4 | 5.58 | 2.58 | 2.08 | 2.08 |
| 0 to 1,055 | 5 | 6.84 | 3.39 | 2.52 | 2.40 |
| 0 to 1,055 | 6 | 7.94 | 3.73 | 2.56 | 2.74 |
| 0 to 1,055 | 16 | 16.36 | 6.67 | 4.66 | 4.61 |
| 8,192 to 9,151 | 1 | 2.93 | 1.98 | 1.76 | 1.86 |
| 8,192 to 9,151 | 4 | 5.95 | 3.02 | 2.28 | 2.52 |
| 8,192 to 9,151 | 5 | 6.97 | 3.55 | 2.49 | 3.29 |
| 8,192 to 9,151 | 6 | 8.04 | 3.89 | 2.82 | 3.37 |
| 8,192 to 9,151 | 16 | 16.36 | 6.88 | 4.80 | 5.91 |
| 16,384 to 17,343 | 1 | 3.14 | 2.06 | 1.84 | 1.88 |
| 16,384 to 17,343 | 4 | 6.16 | 3.07 | 2.45 | 2.71 |
| 16,384 to 17,343 | 5 | 7.39 | 3.64 | 2.64 | 3.18 |
| 16,384 to 17,343 | 6 | 8.35 | 3.84 | 2.96 | 3.71 |
| 16,384 to 17,343 | 16 | 16.68 | 7.08 | 4.93 | 6.07 |
| 30,000 to 30,959 | 1 | 3.17 | 1.96 | 1.96 | 1.97 |
| 30,000 to 30,959 | 4 | 7.02 | 2.89 | 2.47 | 2.82 |
| 30,000 to 30,959 | 5 | 8.07 | 3.64 | 2.66 | 3.35 |
| 30,000 to 30,959 | 6 | 9.05 | 3.83 | 3.01 | 3.46 |
| 30,000 to 30,959 | 16 | 17.39 | 7.12 | 4.96 | 6.74 |

**Positions above 30,959 were not measured.** The first attention kernels read each cached key again for every head and row, so a
16-row batch slowed from 32 to 47 ms by position 30,000. The kernels now read each key, value and score once for a group of heads
or rows. Outputs over all 30,960 rows are bit-identical to those before the change, and so are the outputs of the two paths.

With 40 ms of idle time before each batch, measured before that change at positions 3,288 to 4,527, the matrix path took 3 to 8%
longer than back to back.

Vulkan is the worker of v0.1.0-alpha.10 with Mesa. It accepts only the card named in its site check, so a private copy with
that one name changed was measured. The machine was also running other CPU work, which varied between the runs. The median batch of nine blocks took at most 50 ms with SYCL, so no single decoding submission comes near 100 ms on this
card. Submissions during loading, and slower cards, were not measured.

Time per step at 8 rows from position 4,096, in ms per routed layer, with the kernels described here. Measured with `profile=1`, which adds time:

| Path | Expert products | Mixer inputs | Recurrent update | Shared expert | Router | Attention | Latent | Streams | Mixer outputs | Attention index |
|---|---|---|---|---|---|---|---|---|---|---|
| matrix | 1.15 | 0.52 | 0.26 | 0.22 | 0.17 | 0.16 | 0.16 | 0.15 | 0.12 | 0.09 |
| baseline | 1.30 | 0.75 | 0.27 | 0.50 | 0.18 | 0.18 | 0.30 | 0.14 | 0.20 | 0.13 |

The expert products gain little from the matrix path. That points to memory bandwidth as their limit, but it was not proven.
Only the router and the attention kernels have been tuned.
