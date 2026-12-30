# Windows build and test guide

Alpha.12 packages include the Vulkan worker and the native worker for each platform. The Windows decoder uses Vulkan. Choosing `--backend native` switches the routed layers to CUDA on Windows or HIP on Linux. The default stays Vulkan. The standalone checker runs on synthetic blocks without model files, network access or enrollment. See the [native trial instructions](gpu-quickstart.md#start-a-native-session) for deployment.

| Task | Toolchain | Entry point |
|---|---|---|
| Build the released Windows WAN runtime | PowerShell 7 x64, VS 2022 C++ and CMake | `pwsh -NoProfile -File runtime/wan/build.ps1 -Jobs 4` |
| Build only the standalone native host, reference and checker | Windows PowerShell 5.1 or PowerShell 7 x64, VS 2022 C++ with Windows SDK, AVX2 | Native build script with `-OnlyHost` |
| Test the RTX 5090 CUDA kernels | Same native host plus CUDA 13.x and compatible driver | Native build with `-Arch 120a`, then four checks |

## Isolate a review

Run the examples from the checkout containing this guide. On branches without `runtime/backend/cuda/build.ps1`, inspect the PR in a separate worktree. Use a fresh name for a different revision. Review the changes before running build scripts.

```powershell
git fetch origin refs/pull/7/head
git worktree add --detach .cache/native-review FETCH_HEAD
$source = (Resolve-Path .cache/native-review).Path
git -C $source rev-parse HEAD
git -C $source status --short
```

If the native source is already in the current checkout, set `$source = (Get-Location).Path`. Read that revision's `docs/native-windows.md`. Keep a diff of any required fixes. At `559cad0`, VS discovery works in ordinary PowerShell, but MSVC fails with C2280 when the vector of layers grows. Each layer owns move-only weights. The fix in `runtime/backend/cpu/moenet_cpu.cpp` explicitly defaults the nested `Layer` default constructor and move operations and deletes both copy operations. Check whether the fix has landed before building. If working from the original review revision with a supplied patch, run `git -C $source apply --check <absolute-patch-path>` before applying it. A failure to apply calls for reviewing the new diff first.

## Select the compiler

Start in an ordinary 64-bit PowerShell. Prefer Visual Studio 2022 (Community or Build Tools) with **Desktop development with C++**. Use the x64 Native Tools Command Prompt for VS 2022 as a fallback if discovery fails or picks the wrong installation. Start PowerShell inside that prompt to retain its environment. For VS 2026 use CUDA 13.2 or later and verify the actual compiler pair. NVIDIA [lists the supported Windows compilers for 13.2](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-installation-guide-microsoft-windows/index.html). Avoid compiler override flags and changes to floating-point precision.

```powershell
$PSVersionTable.PSVersion
nvidia-smi --query-gpu=index,name,driver_version,memory.free,utilization.gpu --format=csv
$env:CUDA_PATH
if ($env:CUDA_PATH) { & "$env:CUDA_PATH\bin\nvcc.exe" --version }
```

Use `nvcc --version` to identify the compiler. The CUDA version in a driver report can differ. For several installed toolkits, select a 13.x root with `$env:CUDA_PATH` in a disposable build shell. The revised build script also accepts `-CudaRoot` for a single invocation.

If the installed toolkit is older, the optional command below prepares NVIDIA's [CUDA 13.2.0 redistribution](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.0.json) under the current repo's ignored cache. It needs Windows x64, `curl.exe` and `tar.exe`. It checks the pinned manifest and every archive by SHA-256. The components are nvcc, CRT, cudart, CCCL, libnvvm, cuobjdump and nvdisasm. The helper leaves the driver, existing toolkits and persistent environment settings alone.

```powershell
# Run the first line only to prepare a new toolkit.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools\prepare-cuda.ps1
if ($LASTEXITCODE) { throw 'CUDA setup failed' }
$env:CUDA_PATH = (Resolve-Path .cache/cuda-13.2.0).Path
& "$env:CUDA_PATH\bin\nvcc.exe" --version
```

## Build a clean RTX 5090 test directory

```powershell
$id = (git -C $source rev-parse --short HEAD) + '-' + (Get-Date -Format yyyyMMdd-HHmmss)
$out = Join-Path (Get-Location) ".cache\cuda-$id"
$logs = Join-Path (Get-Location) "results\local\cuda-$id"
if (Test-Path $out) { throw 'Choose a fresh output path' }
$build = Join-Path $source 'runtime\backend\cuda\build.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $build -Out $out -Arch 120a
if ($LASTEXITCODE) { throw 'Native build failed' }
& "$env:CUDA_PATH\bin\cuobjdump.exe" -lelf "$out\moenet_cuda.dll"
```

Check for `sm_120a` in the DLL. The runtime device line still says `sm_120`. Plain `-Arch 120` or generic PTX cannot exercise this instruction. Keep the checker, CPU reference, CUDA library and native segment worker from this build together. Never add one DLL from an older build to a failed build directory.

## Run and interpret the checks

Keep the card idle with at least 2 GB free. Check for resident workers and ongoing jobs. An idle registration listener can stay up. Avoid other benchmarks during the timed sections. These tests can be CPU intensive. `--threads 4` limits CPU reference threads, while the build script's `-Threads` controls compilation.

From the guide's checkout, run the four cases with Python 3.10+.

```powershell
python tools/check-native-cuda.py $out $logs --fp4
if ($LASTEXITCODE) { throw "Check the raw logs in $logs" }
```

Use `--device N` on multi-GPU systems. Omit `--fp4` to run just the two default cases on other supported NVIDIA cards. The helper records binary SHA-256 hashes, raw logs, commands, exit codes and elapsed seconds. Test its output checks without a GPU using `python test/test_native_cuda.py`. It writes a combined `checks.txt` after each case. Exit codes and logs still matter on a failure. Stop after a driver reset and inspect the failure before restarting. Keep build output separate because it contains local paths. Before handing off the results, check that all intended cases are present and inspect the logs for local identifiers.

To run manually without Python, use these four separate commands and record `$LASTEXITCODE` immediately after each.

```powershell
& "$out\moenet-native-check.exe" --backend cuda --small
& "$out\moenet-native-check.exe" --backend cuda
& "$out\moenet-native-check.exe" --backend cuda --small --path fp4
& "$out\moenet-native-check.exe" --backend cuda --path fp4
```

A successful run needs exit 0 and a final `PASSED: 0 of N checks failed` with a positive count. Default runs must pass `matrix`, `dot` and `baseline`. Both FP4 runs at `559cad0` need all 4,129,024 products exact with sums within 1e-6, `path fp4: passed` and a passing int8 `matrix` control. `fp4-decoded` as a GPU path is emulation. Its name in the CPU reference line is expected. A skipped path, an incomplete run or a compiled DLL alone is insufficient evidence.

Compare medians within the same full FP4 run by row count and test conditions. Keep back-to-back, after-idle and late-context timings separate. Record missing late timings as unavailable. This test covers synthetic blocks with a dedicated reference for each input format. Deployment, real weights, output quality, interop with Radeon workers and WAN throughput need separate trials.

## Windows test record

The RTX 5090 run on PR #7 at `559cad0` plus the MSVC ownership fix used MSVC 14.44.35207, nvcc 13.2.51 and driver 610.88. The default cases passed 438 small and 429 full checks. The native FP4 cases including their matrix controls passed 300 small and 294 full checks. All 4,129,024 products matched, with sums within 1e-6 and scale rows in order. Both revised PowerShell builds also passed the small FP4 checks using `--no-speed --threads 4`. VS 2026 was not exercised.

## Release checks

1. Run `npm.cmd test` and `python test/test_native_cuda.py`. Use the same source revision for both platforms. Build the Windows Vulkan runtime and the [Linux Vulkan worker](linux-vulkan.md). The Linux Vulkan inputs go in `.cache/linux-bundle-return/`.
2. Build all CUDA targets with `powershell.exe -NoProfile -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out .cache\windows-native`. Leave `-Arch` unset for a release. Verify the architecture list with `cuobjdump` and test the exact DLL you will ship.
3. On Linux, run `bash runtime/backend/build-linux.sh` from the repository root with `TARGETS` unset. The container needs both `runtime/backend` and the shared headers in `runtime/wan`. Copy all five outputs, including `LICENSE-hip`, into `.cache/linux-native/` on the packaging host. Verify the pinned SHA-256 values in `tools/package-binaries.py` before publication.
4. For a preview, check `git diff --cached` and run `python tools/package-binaries.py --preview`. For a release, check out the matching version tag, then run `node tools/package-release.mjs <tag>` and `python tools/package-binaries.py <tag>`. The release packagers use the tagged Git snapshot. Keep models, credentials, compiler archives, local settings and raw logs out of the package.
5. Verify every download against `SHA256SUMS`, extract into fresh directories and run the packaged `verify` and `inventory` commands. Confirm native workers match Vulkan GPUs by PCI address and use the requested path. If a GPU model is unavailable, record that limit and have the operator verify it before inference.
