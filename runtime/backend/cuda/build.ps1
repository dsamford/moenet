# Builds everything a Windows PC needs to run and test the CUDA backend, into one folder:
#   moenet_cuda.dll, moenet_cpu.dll (the reference), moenet-native-check.exe, moenet-segment-native.exe
# Start it from any PowerShell (5.1 or 7) in the repository folder:
#   powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out C:\moenet-native -Arch 120a
# Needs Visual Studio 2022 or 2026 (or its Build Tools) with "Desktop development with C++", and CUDA toolkit
# 13.x (at least the parts nvcc, crt, cudart and cccl). The CUDA runtime is linked in, so running needs only
# the NVIDIA driver. See docs/native-windows.md.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    # Comma-separated in one string: -File cannot pass arrays.
    [string]$Arch = '80,86,89,90,100,120a', # 120a, not 120: the FP4 instruction needs it
    [string]$Ptx = '80', # compiled by the driver on cards without their own code; '' for none
    [ValidateRange(1, 64)][int]$Threads = 4,
    [switch]$OnlyHost    # without the CUDA library
)
$ErrorActionPreference = 'Stop'

function Invoke-Tool([string]$Tool, [string[]]$Arguments) {
    Write-Host "> $([IO.Path]::GetFileName($Tool)) $($Arguments -join ' ')"
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$([IO.Path]::GetFileName($Tool)) failed with exit code $LASTEXITCODE" }
}

# The toolkit first: its version decides which Visual Studio fits.
$range = '[17.0,'
$release = $null
if (-not $OnlyHost) {
    $nvcc = 'nvcc.exe'
    if ($env:CUDA_PATH) { $nvcc = Join-Path $env:CUDA_PATH 'bin\nvcc.exe' }
    if (-not (Get-Command $nvcc -ErrorAction SilentlyContinue)) { throw 'nvcc.exe not found: install the CUDA toolkit 13.x, then open a new window.' }
    if ("$(& $nvcc --version)" -match 'release (\d+\.\d+)') { $release = [version]$Matches[1] }
    Write-Host "CUDA toolkit $release, $nvcc"
    if ($release -and $release -lt [version]'13.0') { throw "CUDA toolkit $release is too old: 13.x is needed. CUDA_PATH chooses among several." }
    if ($release -and $release -lt [version]'13.2') { $range = '[17.0,18.0)' } # it refuses Visual Studio 2026
}

# The x64 compiler environment: the current one, or that of the newest Visual Studio from 2022 on.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio 2022 or newer (or its Build Tools) is not installed.' }
    $studio = & $vswhere -latest -products * -version $range -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $studio) {
        if ($range -ne '[17.0,') { throw "CUDA toolkit $release needs Visual Studio 2022 with C++ tools. Visual Studio 2026 needs toolkit 13.2 or newer." }
        throw 'Visual Studio has no C++ tools: add the workload "Desktop development with C++".'
    }
    Write-Host "Visual Studio in $studio"
    $batch = Join-Path $studio 'VC\Auxiliary\Build\vcvars64.bat'
    # PowerShell puts the whole command in quotes, and /s makes cmd take off exactly those.
    foreach ($line in (& $env:ComSpec /d /s /c "`"$batch`" >nul && set")) {
        $at = $line.IndexOf('=')
        if ($at -gt 0) { [Environment]::SetEnvironmentVariable($line.Substring(0, $at), $line.Substring($at + 1), 'Process') }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "cl.exe is missing after $batch" }
}
# Older compilers may fuse multiplications and additions under /fp:precise, which the reference must not do.
if ($env:VisualStudioVersion -and [double]::Parse($env:VisualStudioVersion, [Globalization.CultureInfo]::InvariantCulture) -lt 17) {
    throw 'Visual Studio 2022 or newer is needed.'
}
if ($range -ne '[17.0,' -and $env:VisualStudioVersion -like '18.*') {
    throw "CUDA toolkit $release refuses Visual Studio 2026: use Visual Studio 2022 or toolkit 13.2 or newer."
}

$backend = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path -LiteralPath $Out).ProviderPath
$work = Join-Path $Out 'obj'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$common = '/nologo', '/std:c++17', '/O2', '/arch:AVX2', '/fp:precise', '/EHsc', '/MT', '/W3', '/D_CRT_SECURE_NO_WARNINGS'
Invoke-Tool 'cl.exe' ($common + '/openmp', '/LD', "/Fo$work\moenet_cpu.obj", "/Fe$Out\moenet_cpu.dll",
    "$backend\cpu\moenet_cpu.cpp", '/link', "/IMPLIB:$work\moenet_cpu.lib")
Invoke-Tool 'cl.exe' ($common + "/Fo$work\check.obj", "/Fe$Out\moenet-native-check.exe", "$backend\host\check.cpp")
Invoke-Tool 'cl.exe' ($common + "/Fo$work\segment.obj", "/Fe$Out\moenet-segment-native.exe", "$backend\host\segment.cpp")

if (-not $OnlyHost) {
    $gen = @()
    foreach ($a in ($Arch -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })) { $gen += '-gencode', "arch=compute_$a,code=sm_$a" }
    if ($Ptx) { $gen += '-gencode', "arch=compute_$Ptx,code=compute_$Ptx" }
    if (-not $gen) { throw 'Give -Arch or -Ptx.' }
    # Division must round correctly and denormals must be kept: see moenet_backend.h.
    Invoke-Tool $nvcc (@('-std=c++17', '-O3', '--threads', "$Threads", '--prec-div=true', '--prec-sqrt=true', '--ftz=false', '-cudart', 'static') + $gen +
        @('-Xcompiler', '/EHsc,/O2,/MT', '-use-local-env', '-shared', "$PSScriptRoot\moenet_cuda.cu", '-o', "$Out\moenet_cuda.dll"))
}
Write-Host ''
Write-Host "Built in $Out. Test it with:"
Write-Host "  & '$Out\moenet-native-check.exe' --backend cuda"
