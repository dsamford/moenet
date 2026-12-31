# Builds everything a Windows PC needs to run and test the CUDA backend, into one folder:
#   moenet_cuda.dll, moenet_cpu.dll (the reference), moenet-native-check.exe, moenet-segment-native.exe
# Start it from any PowerShell (5.1 or 7) in the repository folder:
#   powershell -ExecutionPolicy Bypass -File runtime\backend\cuda\build.ps1 -Out C:\moenet-native -Arch 120a
# Needs Visual Studio 2022 or 2026 (or its Build Tools) with "Desktop development with C++", and CUDA toolkit
# 13.x (see native-windows.md for redist components). The CUDA runtime is linked in, so running needs only
# the NVIDIA driver. See docs/native-windows.md.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    # Comma-separated in one string: -File cannot pass arrays.
    [string]$Arch = '80,86,89,90,100,120a', # 120a, not 120: the FP4 instruction needs it
    [string]$Ptx = '80', # compiled by the driver on cards without their own code; '' for none
    [ValidateRange(1, 64)][int]$Threads = 4,
    [string]$CudaRoot = $env:CUDA_PATH,
    [switch]$OnlyHost,   # without the CUDA library
    # moenet_cuda_legacy.dll for the Tesla P40 and other cards before Ampere, instead of moenet_cuda.dll. Needs CUDA toolkit
    # 12.9 and Visual Studio 2022: CUDA 13 cannot build for these cards, and 12.9 is the last toolkit before it.
    [switch]$Legacy,
    [switch]$CheckWarps  # for testers of old cards: looks at every warp shuffle, see warps.cuh. Slow, never for use
)
$ErrorActionPreference = 'Stop'

function Invoke-Tool([string]$Tool, [string[]]$Arguments) {
    Write-Host "> $([IO.Path]::GetFileName($Tool)) $($Arguments -join ' ')"
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$([IO.Path]::GetFileName($Tool)) failed with exit code $LASTEXITCODE" }
}

if ($Legacy) {
    if (-not $PSBoundParameters.ContainsKey('Arch')) { $Arch = '61' }
    if (-not $PSBoundParameters.ContainsKey('Ptx')) { $Ptx = '61' }
    # The installer sets this variable for each version, while CUDA_PATH names the newest one.
    if (-not $PSBoundParameters.ContainsKey('CudaRoot') -and $env:CUDA_PATH_V12_9) { $CudaRoot = $env:CUDA_PATH_V12_9 }
}
$library = if ($Legacy) { 'moenet_cuda_legacy' } else { 'moenet_cuda' }

# The toolkit first: its version decides which Visual Studio fits.
$release = $null
if (-not $OnlyHost) {
    $nvcc = 'nvcc.exe'
    if ($CudaRoot) { $nvcc = Join-Path $CudaRoot 'bin\nvcc.exe' }
    $compiler = Get-Command $nvcc -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $compiler) { throw "Cannot find $nvcc. Install CUDA $(if ($Legacy) { '12.9' } else { '13.x' }) or specify -CudaRoot pointing to the toolkit." }
    $nvcc = $compiler.Source
    $info = & $nvcc --version
    if ($LASTEXITCODE -ne 0 -or "$info" -notmatch 'release (\d+\.\d+)') { throw "Cannot read the CUDA version from $nvcc --version." }
    $release = [version]$Matches[1]
    Write-Host "CUDA toolkit $release, $nvcc"
    if ($Legacy) {
        if ($release.Major -ne 12 -or $release.Minor -lt 9) { throw "CUDA toolkit $release does not fit -Legacy. Install 12.9, the last one for these cards, and use -CudaRoot to select it." }
    } elseif ($release -lt [version]'13.0') { throw "CUDA toolkit $release is too old. Use -CudaRoot to select CUDA 13.x." }
}

# Respect an x64 developer shell. Prefer the tested VS 2022 toolchain for automatic discovery.
$allow2026 = $OnlyHost -or $release -ge [version]'13.2'
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio 2022 or newer (or its Build Tools) is not installed.' }
    $ranges = @('[17.0,18.0)')
    if ($allow2026) { $ranges += '[18.0,19.0)' }
    foreach ($range in $ranges) {
        $studio = & $vswhere -latest -products * -version $range -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($LASTEXITCODE -ne 0) { throw "vswhere failed for $range." }
        if ($studio) { break }
    }
    if (-not $studio) {
        if (-not $allow2026) { throw "CUDA toolkit $release needs Visual Studio 2022 with C++ tools. $(if (-not $Legacy) { 'Visual Studio 2026 needs toolkit 13.2 or newer.' })" }
        throw 'Install Visual Studio 2022 or 2026 with the workload "Desktop development with C++".'
    }
    Write-Host "Visual Studio in $studio"
    $batch = Join-Path $studio 'VC\Auxiliary\Build\vcvars64.bat'
    # PowerShell puts the whole command in quotes, and /s makes cmd take off exactly those.
    $variables = & $env:ComSpec /d /s /c "`"$batch`" >nul && set"
    if ($LASTEXITCODE -ne 0) { throw "Could not initialise $batch. Try the x64 Native Tools Command Prompt for VS 2022." }
    foreach ($line in $variables) {
        $at = $line.IndexOf('=')
        if ($at -gt 0) { [Environment]::SetEnvironmentVariable($line.Substring(0, $at), $line.Substring($at + 1), 'Process') }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "cl.exe is missing after $batch" }
}
# Older compilers may fuse multiplications and additions under /fp:precise, which the reference must not do.
if ($env:VisualStudioVersion -and [double]::Parse($env:VisualStudioVersion, [Globalization.CultureInfo]::InvariantCulture) -lt 17) {
    throw 'Visual Studio 2022 or newer is needed.'
}
if (-not $allow2026 -and $env:VisualStudioVersion -like '18.*') {
    throw "CUDA toolkit $release refuses Visual Studio 2026: use Visual Studio 2022$(if (-not $Legacy) { ' or toolkit 13.2 or newer' })."
}

Write-Host "Visual Studio $env:VisualStudioVersion, MSVC $env:VCToolsVersion, $((Get-Command cl.exe).Source)"
$backend = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path -LiteralPath $Out).ProviderPath
$work = Join-Path $Out 'obj'
New-Item -ItemType Directory -Force -Path $work | Out-Null

# Old cards often sit in computers whose processor has no AVX2. The reference gives the same results without it.
$cpu = if ($Legacy) { @() } else { @('/arch:AVX2') }
$common = @('/nologo', '/std:c++17', '/O2') + $cpu + @('/fp:precise', '/EHsc', '/MT', '/W3', '/D_CRT_SECURE_NO_WARNINGS')
Invoke-Tool 'cl.exe' ($common + '/openmp', '/LD', "/Fo$work\moenet_cpu.obj", "/Fe$Out\moenet_cpu.dll",
    "$backend\cpu\moenet_cpu.cpp", '/link', "/IMPLIB:$work\moenet_cpu.lib")
Invoke-Tool 'cl.exe' ($common + "/Fo$work\check.obj", "/Fe$Out\moenet-native-check.exe", "$backend\host\check.cpp")
Invoke-Tool 'cl.exe' ($common + "/Fo$work\segment.obj", "/Fe$Out\moenet-segment-native.exe", "$backend\host\segment.cpp")

if (-not $OnlyHost) {
    $gen = @()
    if ($CheckWarps) { $gen += '-DMNB_CUDA_CHECK_WARPS' }
    if ($Legacy) { $gen += '-DMNB_CUDA_LEGACY', '-Wno-deprecated-gpu-targets' }
    foreach ($a in ($Arch -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })) { $gen += '-gencode', "arch=compute_$a,code=sm_$a" }
    if ($Ptx) { $gen += '-gencode', "arch=compute_$Ptx,code=compute_$Ptx" }
    if (-not $gen) { throw 'Give -Arch or -Ptx.' }
    # Division must round correctly and denormals must be kept: see moenet_backend.h.
    Invoke-Tool $nvcc (@('-std=c++17', '-O3', '--threads', "$Threads", '--prec-div=true', '--prec-sqrt=true', '--ftz=false', '-cudart', 'static') + $gen +
        @('-Xcompiler', '/EHsc,/O2,/MT', '-use-local-env', '-shared', "$PSScriptRoot\moenet_cuda.cu", '-o', "$Out\$library.dll"))
}
Write-Host ''
Write-Host "Built in $Out. Test it with:"
if ($OnlyHost) {
    Write-Host "  & '$Out\moenet-native-check.exe' --backend cpu --small"
} else {
    Write-Host "  & '$Out\moenet-native-check.exe' --backend cuda --small"
    if ($gen -contains 'arch=compute_120a,code=sm_120a') {
        Write-Host "  & '$Out\moenet-native-check.exe' --backend cuda --small --path fp4"
    }
}
