# Build the independent MTP projection checker. Never runs GPU work.
# From the checkout root in a disposable x64 PowerShell:
# pwsh -NoProfile -File runtime/backend/cuda/draft/build.ps1 -CudaRoot .cache/cuda-13.2.0
param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [ValidateSet('80','86','89','90','100','120','120a')][string]$Arch = '120a',
    [switch]$Flash
)
$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Specify -CudaRoot pointing at the CUDA 13 toolkit.' }
$bin = (Resolve-Path (Join-Path $CudaRoot 'bin')).Path
$nvcc = Join-Path $bin 'nvcc.exe'
$info = & $nvcc --version
if ($LASTEXITCODE -or "$info" -notmatch 'release 13\.') { throw 'Expected CUDA 13.x.' }
Write-Host "$info"
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64' -or -not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $where = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $where -latest -products * -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -or -not $vs) { throw 'Install Visual Studio 2022 x64 C++ tools.' }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
if ($env:VisualStudioVersion -notlike '17.*') { throw 'Use an x64 VS 2022 shell for this checker.' }
$root = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
$rev = git -C $root rev-parse --short HEAD
if ($LASTEXITCODE) { throw 'Build from the source checkout.' }
$out = New-Item -ItemType Directory -Path "$root\.cache\cuda-draft-$rev-$(Get-Date -Format yyyyMMdd-HHmmss)"
Write-Host "MSVC $env:VCToolsVersion, sm_$Arch, $rev plus local changes"
Push-Location $out.FullName
try {
    $opts = @('-std=c++17','-O3','--prec-div=true','--prec-sqrt=true','--ftz=false',
              '-cudart','static',"-arch=sm_$Arch",'-Xcompiler','/EHsc,/O2,/MT,/arch:AVX2','-use-local-env')
    if ($Flash) { $opts += '-DMOENET_FLASH=1' }
    & $nvcc @opts "$PSScriptRoot\check.cu" -o check.exe
    if ($LASTEXITCODE) { throw "Draft projection compile failed ($LASTEXITCODE)." }
    $images = & "$bin\cuobjdump.exe" -lelf check.exe
    if ($LASTEXITCODE -or "$images" -notmatch "sm_$Arch\.cubin") { throw "Missing sm_$Arch image." }
    $images | ForEach-Object { Write-Host $_ }
    Get-FileHash -Algorithm SHA256 -Path check.exe,"$PSScriptRoot\check.cu","$PSScriptRoot\head.cuh","$PSScriptRoot\input.cuh","$root\runtime\wan\segment-context.hpp" |
        ForEach-Object { Write-Host "$($_.Hash)  $(Split-Path -Leaf $_.Path)" }
    Write-Host "Built $($out.FullName)\check.exe"
    Write-Host 'Usage after checking GPU availability: check.exe MTP_GGUF [device]'
} finally {
    Pop-Location
}
