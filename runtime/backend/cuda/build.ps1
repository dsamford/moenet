# Builds moenet_cuda.dll with nvcc and MSVC. UNTESTED: nobody has run this script yet.
# Needs the CUDA toolkit 13.x and the Visual Studio C++ build tools, and must be started from an
# "x64 Native Tools" prompt, where cl.exe is on the path. The DLL contains the CUDA runtime, so
# the PC that loads it needs only the NVIDIA driver. It goes next to moenet-segment-native.exe.
#   powershell -File build.ps1 -Out C:\moenet\native [-Arch 120]
param(
    [Parameter(Mandatory=$true)][string]$Out,
    [string[]]$Arch = @('80','86','89','90','100','120'),
    [string]$Ptx = '80'
)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw 'cl.exe not found: use an x64 Native Tools prompt.' }
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH 'bin\nvcc.exe' } else { 'nvcc.exe' }
New-Item -ItemType Directory -Force $Out | Out-Null
$gen = @()
foreach ($a in $Arch) { $gen += '-gencode'; $gen += "arch=compute_$a,code=sm_$a" }
if ($Ptx) { $gen += '-gencode'; $gen += "arch=compute_$Ptx,code=compute_$Ptx" }
# Division must round correctly and denormals must be kept: see moenet_backend.h.
& $nvcc -std=c++17 -O3 --threads 4 --prec-div=true --prec-sqrt=true --ftz=false @gen `
    -Xcompiler '/EHsc,/O2,/MT,/DNOMINMAX' --use-local-env -shared `
    (Join-Path $PSScriptRoot 'moenet_cuda.cu') -o (Join-Path $Out 'moenet_cuda.dll')
if ($LASTEXITCODE -ne 0) { throw 'nvcc failed' }
