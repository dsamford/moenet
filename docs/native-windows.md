# Build and test the CUDA backend on Windows

The standalone checker runs synthetic blocks. It does not need a model, a network connection or a running Moenet
installation. The Windows RTX 5090 test used Visual Studio 2022 and CUDA 13.2. See the verification notes below.

## Install

| Component | Selection |
|---|---|
| Visual Studio 2022 or its Build Tools | Desktop development with C++ including MSVC, x64 tools and the Windows SDK. Use an AVX2-capable CPU. |
| [CUDA toolkit 13.x](https://developer.nvidia.com/cuda-downloads) | Use the full toolkit or the [13.2.0 Windows x64 archives](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.0.json) for cuda_nvcc, cuda_crt, cuda_cudart, cuda_cccl and libnvvm. Add cuda_cuobjdump and cuda_nvdisasm for binary inspection. |
| NVIDIA display driver | Use a driver supporting the card and toolkit. The test machine used 610.88. |

Use VS 2022 when available. VS 2026 requires CUDA 13.2 or newer. Check the
[NVIDIA compiler table](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-installation-guide-microsoft-windows/index.html)
and test the actual pairing. If nvcc rejects the host compiler, use the VS 2022 x64 shell. Keep the compiler checks
and precision flags enabled. VS 2019 can fuse operations in the reference that must remain separate.

## Build

From the repository root in ordinary 64-bit Windows PowerShell 5.1 or PowerShell 7, use a fresh output directory.
For one RTX 5090 use the architecture-specific target `120a`. A generic `120` build cannot run this FP4 path.

```powershell
$out = Join-Path (Get-Location) ('.cache\native-' + (Get-Date -Format yyyyMMdd-HHmmss))
powershell.exe -NoProfile -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out $out -Arch 120a
if ($LASTEXITCODE) { throw 'Native build failed' }
```

Selection order is `-CudaRoot <toolkit directory>`, `CUDA_PATH`, then `nvcc.exe` on PATH. Verify the selected
compiler with `nvcc --version` from that directory. A driver can report a different CUDA version. The build
keeps an existing x64 developer shell. Otherwise it searches for VS 2022 first, then a compatible VS 2026.
If discovery fails, launch PowerShell inside the x64 Native Tools Command Prompt for VS 2022 and retry.

Omitting `-Arch` builds all supported targets. Use `-Arch "89,120a"` for a 4090 and 5090 together. The output
contains `moenet_cuda.dll`, `moenet_cpu.dll`, `moenet-native-check.exe` and `moenet-segment-native.exe`.
Use `cuobjdump -lelf` on the CUDA DLL to verify `sm_120a` code. The device name at run time still says `sm_120`.
`-OnlyHost` builds the CPU reference, checker and worker without CUDA.
`-Legacy` builds `moenet_cuda_legacy.dll` for cards before Ampere instead. It needs CUDA toolkit 12.9 and Visual Studio 2022, and
does not work with Visual Studio 2026. These cards are theoretically supported on Windows, but untested. See [Tesla P40](tesla-p40.md).

## Test

Use an idle GPU with about 2 GB free. Coordinate before interrupting any resident worker. An idle registration
listener can remain up. Run each command separately, record `$LASTEXITCODE` after each and save stdout and stderr.
CPU load and reference thread count can change the timings substantially.

```powershell
& "$out\moenet-native-check.exe" --backend cuda --small    # small model, about a minute
& "$out\moenet-native-check.exe" --backend cuda            # full-size blocks and a speed table, about 5 minutes
```

The estimates are from an RTX 4090 with four CPU reference threads (`--threads 4`). The reference accounts
for much of the test duration. On systems with several cards, choose one with `--device N`.

### FP4 experts, Blackwell only

The commands above use int8 inputs everywhere. On an RTX 50 card the experts can also take 4-bit float inputs, which the FP4
tensor cores multiply. It is never chosen automatically, and int8 stays the default, because 4-bit inputs cost some accuracy.
Run the hardware path explicitly in both sizes.

```powershell
& "$out\moenet-native-check.exe" --backend cuda --small --path fp4   # first, about a minute
& "$out\moenet-native-check.exe" --backend cuda --path fp4           # then this, about 5 minutes
```

| Path | Expert weights | Expert inputs |
|---|---|---|
| `fp4` | NVFP4, converted at load without changing a value | NVFP4: E4M3 scale for 16 values, one step for the row |
| `matrix` | MXFP4 as stored, widened to int8 | int8; always run as a control |

What the output shows:
1. `FP4 test: 4129024 products ... exact` covers every pair of 4-bit codes with every pair of scales, tried on the card's own instruction in the first
   second. If the card computes differently than documented, the path stops there with the counts. That line is worth
   sending even if nothing else works.
2. `reference: 4-bit expert inputs decoded on the CPU`: this path is compared with its own reference, not with the int8
   one. A pass means that the kernels compute what they should. It says nothing about the model's accuracy with 4-bit inputs.
3. `all paths, ... median ms per batch` at the end: all paths side by side for 1 to 16 rows, also `late in a long text`
   (28,672 positions held), where attention costs more. This answers whether FP4 is faster at moenet's small batches.

`this library has no FP4 code` means that it was built with `-Arch 120` instead of `120a`. `needs a card with FP4 matrix units`
means that the chosen card is not an RTX 50 card.
`fp4-decoded` computes the same in software. It is emulated, for checking only, and very slow.

**Good result:** the last line is `PASSED: 0 of N checks failed`, and the exit code (`$LASTEXITCODE`) is 0. The first lines
name the card, its architecture (`sm_120` for an RTX 5090) and its paths. `matrix`, `dot` and `baseline` are tested one after
the other; `fp4` is listed there but must be named. A few feed-forward and block lines may show errors above 1e-3 and still
say `ok`: they are allowed only because the line `its steps:` below them proves each step. At full size, the sizes of the
errors under `whole segment` are for information only; `same as its blocks one by one` must say `bit-identical`.

Keep the complete output on success or failure. Record the source commit and any local changes, compiler versions,
architecture and driver. Inspect the output before sharing it. Build messages and runtime errors can include private paths.

| Message | Meaning |
|---|---|
| `Install Visual Studio 2022 or 2026` | add the workload named above |
| `Cannot find ... nvcc.exe` | toolkit missing, or the window is older than the installation |
| `library missing, or its GPU runtime is not installed` | `moenet_cuda.dll` or `moenet_cpu.dll` is not next to the program, or a DLL it needs is missing |
| `no supported device` | driver too old, or a card before Ampere without `moenet_cuda_legacy.dll` next to the program |
| `FAIL` in a line, or `FAILED` at the end | a real finding: please send the whole output |

Stop if Windows resets the display driver. Record which command was running and inspect the error before trying again.

## Verification scope

Windows RTX 5090, MSVC 14.44.35207 and nvcc 13.2.51, based on `559cad0` with the MSVC C2280 ownership fix.
All four checker commands exited 0. They use four generated blocks.

| Paths | Small | Full |
|---|---:|---:|
| matrix, dot, baseline | 438 passed | 429 passed |
| fp4 and matrix | 300 passed | 294 passed |

The card returned all 4,129,024 products exactly, with sums within 1e-6 and scale rows in order. At 16 rows,
the full FP4 run measured 1.99 ms per batch versus 1.97 ms for its matrix control. At 28,672 positions the
medians were 2.05 and 1.96 ms respectively. CPU load was high during this single run. Keep int8 as the default
until repeated trials on representative workloads justify changing it.

The revised build script was also tested from ordinary Windows PowerShell 5.1 and PowerShell 7 with VS 2022.
Both builds passed all 300 checks with `--backend cuda --small --path fp4 --no-speed --threads 4`.
These results cover the kernels. Model quality, multi-host performance and deployment need separate validation.

| Checked, under Linux | How |
|---|---|
| int8 kernels for sm_120a | compiled only; the same source passed on an RTX 4090 as sm_89, sm_86, sm_80 and PTX code |
| FP4 kernels | same loads, layout and scale code passed on an RTX 4090 with the FP4 instruction replaced by software. The real instruction was only compiled, and compared with NVIDIA's PTX documentation |
| Build script | parsed, its syntax checked for PowerShell 5.1 and 7, and run in PowerShell 7 with stand-ins for Visual Studio's programs and `nvcc.exe`. The command that loads Visual Studio's environment ran in Wine's `cmd` |
| CPU reference, self-test, segment worker | compiled for Windows with MinGW-w64. Under Wine the self-test passed with the CPU reference; it also opened a real segment file, and all checks of that block passed before a time limit ended the run. The worker was only compiled |
| CUDA library's host code | no Windows-specific code; the host compiler finds no non-standard C++ in it |

The earlier Linux and Wine checks above are separate from the Windows test. VS 2026 and a Windows native
segment worker in a live Moenet session remain unverified here.

Sources, read on 2026-12-29: NVIDIA's CUDA Installation Guide for Microsoft Windows 13.5 (compilers, parts, driver), the
same guide for 13.0 and 13.1 (no Visual Studio 2026), and CUDA release notes (driver 580 for 13.x); Microsoft Learn on `/fp`, `powershell.exe -File`, the MSVC command line and `TdrDelay`;
the vswhere wiki; `nvcc --help` of 13.2.

## Windows worker validation

The updated worker integration passed all four self-tests again on the RTX 5090 using `--threads 4`.
The Windows package preview verified its 91 payload files, and the Vulkan and CUDA inventories agreed
on the card's PCI address. The default selection stayed on Vulkan. Explicit native selection opened
CUDA `matrix` for int8 and `fp4` for NVFP4.

An offline check then loaded blocks 3 and 4 from the hash-verified public MXFP4 `segment-0.gguf` through
the JavaScript launcher. Each path ran 34 frames with synthetic residuals in a 4,096-position window.
After a 16-row prefix, the test kept a prefix of an eight-row verification batch, replaced the last
one through seven rows and compared the next four rows with a clean run. Reset, replay and continuation
were byte-identical within each path. The two input formats produced different residuals from one another.
This exercise covered the worker boundary. It did not test text generation or a WAN session.

## After the self-test: a moenet session

Continue only after a passing self-test. Native-enabled packages include all four files. The existing alpha.11 package
uses Vulkan. In a source checkout, build into
`.cache\windows-native`, where the packager also looks, and copy the worker and the library next to moenet's own programs:

```powershell
powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out .cache\windows-native
Copy-Item .cache\windows-native\moenet-segment-native.exe, .cache\windows-native\moenet_cuda.dll .cache\wan-engine
```

A release is built without `-Arch`, so that it contains the code for all supported cards.

The commands below are for a release package. In a source checkout, use `node tools/gpu-cli.mjs` instead of `.\moenet.cmd`.

1. Check the build with `dumpbin /dependents` from a Visual Studio prompt. On Windows x64 with VS 2022, the CUDA DLL,
   checker and worker directly imported only `KERNEL32.dll`. The CPU reference also imported `VCOMP140.DLL`.
   Install the x64 Visual C++ Redistributable if that runtime is missing.
2. `.\moenet.cmd inventory`. The `native` object must list the card under `cuda` with `"error":null`, its `arch`, its
   `paths`, and a `deviceId` that names the same PCI address as the Vulkan list.
3. Start the server with `--profile mxfp4 --backend native` and your usual site options. It must print a line such as
   `Vulkan0 native cuda worker (sm_120, path matrix, int8 expert inputs, library SHA-256 ...)`.
4. Run a short prompt twice in one resident session, then the same prompt with a Vulkan server. The commands are in the
   [quickstart](gpu-quickstart.md#start-a-native-session). Within the native session both runs must give the same tokens and
   hashes. Between native and Vulkan the hashes will differ.
5. Watch the dedicated and shared GPU memory in Task Manager. The CUDA worker shares the card with the Vulkan decoder, so
   check that shared memory stays flat while the worker loads. Full Windows sessions still need live validation.
6. Only then add `--experts nvfp4`. The server's line must say `path fp4, nvfp4 expert inputs`.

Review the output of steps 1 to 3, the reports and the server logs before sharing. Remove machine-specific paths,
addresses, credentials and private prompt text.
