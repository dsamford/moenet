# Build and test the CUDA backend on Windows

For a tester with an NVIDIA card from the Ampere generation on, for example an RTX 5090. The kernels passed the self-test on
an RTX 4090 under Linux. **Nobody has built or run them on Windows, and no Blackwell card has run them.** The test needs no
model, does not touch a moenet installation and never uses the network.

## Install

| What | Which parts |
|---|---|
| Visual Studio 2022 or 2026, or its free Build Tools | workload "Desktop development with C++" |
| [CUDA toolkit 13.x](https://developer.nvidia.com/cuda-downloads) | nvcc, crt, cudart, cccl. The full installer also works |
| NVIDIA display driver, 580 series or newer | separate download: toolkits from 13.1 on do not contain it |

The toolkit's silent installer takes the parts by name, for example for 13.5:
`<installer>.exe -s nvcc_13.5 crt_13.5 cudart_13.5 cccl_13.5`. Open a new window afterwards. The processor needs AVX2.
Visual Studio 2019 is refused: its compiler may fuse multiplications and additions, which would change the CPU reference.

## Build

In any PowerShell, in the repository folder. For an RTX 5090:

```powershell
powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out C:\moenet-native -Arch 120a
```

The script finds Visual Studio itself. Without `-Arch` it builds for every supported card, which takes longer. Several cards:
`-Arch "89,120a"`. `120a`, not `120`: the FP4 instruction exists only for the architecture-specific target. The folder then contains `moenet_cuda.dll`, `moenet_cpu.dll` (the reference), `moenet-native-check.exe` and
`moenet-segment-native.exe`.

## Test

Close programs that use the card, resident moenet included, and keep about 2 GB of VRAM free.

```powershell
C:\moenet-native\moenet-native-check.exe --backend cuda --small    # small model, about a minute
C:\moenet-native\moenet-native-check.exe --backend cuda            # full-size blocks and a speed table, some minutes
```

With several cards, choose one with `--device N`; the first lines list them.

### FP4 experts, Blackwell only

The commands above use int8 inputs everywhere. On an RTX 50 card the experts can also take 4-bit float inputs, which the FP4
tensor cores multiply. It is never chosen automatically, and int8 stays the default: in a first measurement, NVFP4 expert
inputs in 9 of the layers cost about one point of agreement with the original model's best token. **These kernels have not run on any Blackwell card**, so this is
the test that matters most:

```powershell
C:\moenet-native\moenet-native-check.exe --backend cuda --small --path fp4,fp4-mx16,fp4-mx32   # first
C:\moenet-native\moenet-native-check.exe --backend cuda --path fp4,fp4-mx16,fp4-mx32           # then this
```

| Path | Expert weights | Expert inputs |
|---|---|---|
| `fp4` | NVFP4, converted at load without changing a value | NVFP4: E4M3 scale for 16 values, one step for the row |
| `fp4-mx16` | MXFP4 as stored | power-of-two scale for 16 values |
| `fp4-mx32` | MXFP4 as stored | power-of-two scale for 32 values: standard MXFP4 |
| `matrix` | MXFP4 as stored, widened to int8 | int8; always run as a control |

What the output shows:
1. `FP4 test: ... exact`: every pair of 4-bit codes with every pair of scales, tried on the card's own instruction in the first
   second. If the card computes differently than documented, the path stops there with the counts. That line is worth
   sending even if nothing else works.
2. `reference: 4-bit expert inputs decoded on the CPU`: these paths are compared with their own reference, not with the int8
   one. A pass means that the kernels compute what they should. It says nothing about the model's accuracy with 4-bit inputs.
3. `all paths, ... median ms per batch` at the end: all paths side by side for 1 to 16 rows. This answers whether FP4 is
   faster at moenet's small batches.

**Known failure:** with `--small`, `fp4-mx16` and `fp4-mx32` fail one line, `median row` of `whole segment`, on the RTX 4090
too (about 1.3e-2 against a limit of 7.5e-3), so that command ends with `FAILED: 2 of N`. The cause seems to be how that check
compares a single run, not the kernels; it is being looked at. Any other failure is new.

`this library has no FP4 code` means that it was built with `-Arch 120` instead of `120a`. `needs a card with FP4 matrix units`
means that the chosen card is not an RTX 50 card.
Names ending in `-decoded` compute the same in software. They are emulated, for checking only, and very slow.

**Good result:** the last line is `PASSED: 0 of N checks failed`, and the exit code (`$LASTEXITCODE`) is 0. The first lines
name the card, its architecture (`sm_120` for an RTX 5090) and its paths. `matrix`, `dot` and `baseline` are tested one after
the other; the FP4 paths are listed there but must be named. A few feed-forward and block lines may show errors above 1e-3 and still say `ok`: they are allowed only because the
line `its steps:` below them proves each step.

**Please send back** the complete output, good or bad. It contains the card's name, driver version and memory size, but no
serial number, address, host name or path. The build prints paths, so look through its output before posting it.

| Message | Meaning |
|---|---|
| `Visual Studio has no C++ tools` | add the workload named above |
| `nvcc.exe not found` | toolkit missing, or the window is older than the installation |
| `library missing, or its GPU runtime is not installed` | `moenet_cuda.dll` or `moenet_cpu.dll` is not next to the program, or a DLL it needs is missing |
| `no supported device` | driver too old, or a card before Ampere |
| `FAIL` in a line, or `FAILED` at the end | a real finding: please send the whole output |

If the screen freezes for a moment or Windows reports that the display driver was reset, stop and send that too. Windows
resets a card that does not respond for 2 seconds by default. No single step here should come near that, but this is
untested on Windows.

## What was checked before, and what was not

| Checked, under Linux | How |
|---|---|
| int8 kernels for sm_120a | compiled only; the same source passed on an RTX 4090 as sm_89, sm_86, sm_80 and PTX code |
| FP4 kernels | same loads, layout and scale code passed on an RTX 4090 with the FP4 instruction replaced by software, except for the known failure above. The real instruction was only compiled, and compared with NVIDIA's PTX documentation |
| Build script | parsed, its syntax checked for PowerShell 5.1 and 7, and run in PowerShell 7 with stand-ins for `cl.exe` and `nvcc.exe` |
| CPU reference, self-test, segment worker | compiled for Windows with MinGW-w64. Under Wine the self-test passed with the CPU reference; it also opened a real segment file, and all checks of that block passed before a time limit ended the run. The worker was only compiled |
| CUDA library's host code | no Windows-specific code; the host compiler finds no non-standard C++ in it |

Not checked: a build with Microsoft's compiler, nvcc on Windows, the search for Visual Studio, the CUDA library on Windows,
any Blackwell card, and the segment worker in a moenet session. The worker is not connected to moenet yet: this is a test of
the kernels only.

Sources, read on 2026-12-29: NVIDIA's CUDA Installation Guide for Microsoft Windows 13.5 (compilers, parts, driver) and CUDA
release notes (driver 580 for 13.x); Microsoft Learn on `/fp`, `powershell.exe -File`, the MSVC command line and `TdrDelay`;
the vswhere wiki; `nvcc --help` of 13.2.
