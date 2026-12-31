# NVIDIA Tesla P40 as a worker

> **Linux: compiled, never run on a P40.** The code below passed only on newer cards. Nothing here promises that the card works
> or how fast it is, until somebody has sent the output of the test.
>
> **Windows: theoretically supported, but untested.** The source is the same, but no such card has run it on Windows. The
> card's usual driver mode has no graphics: see [Windows driver modes](#windows-driver-modes).

The P40 is a Pascal card (chip GP102, compute capability 6.1, `sm_61`) with 24 GB. It has no matrix units, but one instruction for
four int8 products, `dp4a`. moenet uses that in its path `dot`. The path `baseline` needs no special instruction and is slower.
The card never gets the paths `matrix` or `fp4`: asking for one is an error, not a switch to another path.

## What to install

| | Linux | Windows |
|---|---|---|
| Driver | NVIDIA's **580 branch**, with the *proprietary* kernel module. NVIDIA's open module does not support Pascal | NVIDIA's data center driver of the 580 branch |
| Why 580 | It is the last branch for this card. 590 and newer do not support it, and moenet needs at least 580 for newer NVIDIA cards | the same |
| System | Ubuntu 24.04, Debian 13 or newer (glibc 2.38), with the package `libgomp1` | Windows 10 or 11, or a server version that the driver supports |
| CUDA toolkit | not needed | only to build: 12.9 and Visual Studio 2022 with C++ (not 2026) |

The card draws up to 250 W, takes the 8-pin plug of a processor and not that of a graphics card, and **has no fan**. In an
ordinary case it overheats within minutes without a blower. The test stops above 77 C.

## Test the card

No model files, network or account are needed. The card must be idle, with about 2 GB free. The processor computes the
reference and is busy for most of the time.

**Linux.** Unpack the test package, open a terminal in its folder and run

~~~bash
./test.sh
~~~

With several cards: `./test.sh 1` tests the second one that the self-test lists. `THREADS=4 ./test.sh` leaves processor threads
free.

**Windows, theoretically supported but untested.** The test needs a build from the repository folder, on this or another PC:

~~~powershell
powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out C:\moenet-p40 -Legacy
powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out C:\moenet-p40-warps -Legacy -CheckWarps
powershell -ExecutionPolicy Bypass -File tools\cuda-legacy-test\test.ps1 -Bin C:\moenet-p40 -WarpCheck C:\moenet-p40-warps
~~~

Both scripts end with `ALL TESTS PASSED` or `AT LEAST ONE TEST FAILED` and write **`result.txt`**. Please send that file in both
cases. It names the card, driver, processor and system version, the memory, whether ECC is on, on Windows whether the driver runs in TCC or
WDDM mode, the results and times. It has no computer name, user name, address, serial number or folder name.

### The single commands

~~~bash
bin/moenet-native-check --backend cuda                                # the full self-test and a speed table
bin/moenet-native-check --backend cuda --layer-time --path dot        # only the time per layer
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,ecc.mode.current --format=csv
~~~

`--small` is a quick first look. It does not count as a pass, because some errors show up only at full size.

### The test for the threads of a warp

On cards up to compute capability 6.x, the 32 threads of a warp may exchange values only if all of them reach that instruction
together. Newer cards make the threads wait for each other. A mistake there gives wrong numbers on a P40 and none on our cards, so
the package has a second copy of the library in `warp-check`. It looks at the active threads before every such instruction in the
real kernels, names the source line of each violation and then fails. It first proves on the card that it finds a planted
mistake. It is slow and never used for inference.

## Memory

ECC is on by default and takes part of the 24 GB, so go by the free memory that `nvidia-smi` reports. The planner's **estimates** for the
Nano model with 16 rows, without the first layers and the draft model:

| Context | 10 layers | 11 layers | 12 layers | 13 layers |
|---|---:|---:|---:|---:|
| 32,768 | 18.0 GiB | 19.7 GiB | 21.5 GiB | 23.2 GiB |
| 262,144 | - | 20.7 GiB | 22.7 GiB | - |

The last layers of the model take up to 0.6 GiB more. At first use moenet runs the full self-test by itself and
admits the card only after a pass.

## Windows driver modes

`nvidia-smi --query-gpu=name,driver_model.current --format=csv` shows the mode. A Tesla card is usually in **TCC**, a mode for computing
only, in which we expect no Vulkan device. **MCDM** is a newer mode of that kind.

The self-test and the native worker need only CUDA. So on Windows the launcher also lists NVIDIA cards that CUDA sees and Vulkan does not,
under the next free name, such as `Vulkan1`. The mode need not be changed. `.\moenet.cmd inventory` must show the card under `devices`,
there with `"noVulkan":true`. Start its worker with `--backend native`.

Such a card cannot be the coordinator's card or a Vulkan worker. No Tesla card has tried any of this on Windows.

Owners report that a Tesla card refuses **WDDM**, the mode with graphics, without a vGPU (GRID) licence. moenet does not need it. Leave the
registry alone: such changes have made cards disappear.

## Limits

- On Windows the card can only be a worker, unless Vulkan lists it: see [Windows driver modes](#windows-driver-modes).
- `sm_61` code cannot run on newer cards. We ran the driver's translation of the same intermediate code (PTX) on an RTX 4090.
  It passed the self-test at small and full size, with the layer shapes of Nano and Flash, on both paths. At full size every printed
  result equals that of the CUDA 13 library. Two blocks of the calibrated Nano model with recorded inputs passed as well. The warp
  test found no violation. All 11 errors planted in the source were found, one only at full size and one only by the warp test. One
  complete Nano session (10 layers on that card, two Radeon AI PRO R9700s for the rest) gave the same 256 tokens as an earlier
  session with the CUDA 13 library. For these runs a test build let the library accept a newer card. The released one refuses it.
- That tests the source and the compiler's first stage. It does not test the P40's real instructions, its memory limits, its
  handling of warps, or its speed.
- Volta and Turing cards take the same PTX. That is compiled only. No such card has run it.
- The card cannot be the coordinator of a Mistral 5 Flash run, only a worker.
- The card runs whole layers only. It neither gives experts of a layer to another card nor computes them for one, and the worker
  doesn't report it as able to. The code for that passed `--check-expert-pool` on both paths, but only as PTX on the RTX 4090.
