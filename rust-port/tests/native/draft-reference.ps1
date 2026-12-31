# Build only, in a fresh directory. No driver calls or model loads.
# pwsh -NoProfile -File rust-port/tests/native/draft-reference.ps1 -CudaRoot .cache/cuda-13.2.0 -Out .cache/rust-pt16/ref
param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [Parameter(Mandatory)][string]$Out,
    [ValidateSet('80','86','89','90','100','120','120a')][string]$Arch = '120a'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
$rev = git -C $root rev-parse HEAD
if ($LASTEXITCODE) { throw 'Build from the source checkout.' }
$source = "$PSScriptRoot\draft-reference.cu"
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
if ($env:VisualStudioVersion -notlike '17.*') { throw 'Use an x64 VS 2022 shell.' }
Write-Host "MSVC $env:VCToolsVersion sm_$Arch $rev"
$dir = New-Item -ItemType Directory -Path $Out
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
Push-Location $dir.FullName
try {
    # NVCC emits a #include containing the temp path during device linking.
    # Keep intermediate files in the same isolated build directory.
    $env:TEMP = $dir.FullName
    $env:TMP = $dir.FullName
    # Match runtime/backend/cuda/draft/build.ps1 exactly.
    $opts = @('-std=c++17','-O3','--prec-div=true','--prec-sqrt=true','--ftz=false',
              '-cudart','static',"-arch=sm_$Arch",'-Xcompiler','/EHsc,/O2,/MT,/arch:AVX2','-use-local-env')
    & $nvcc @opts $source -o draft-reference.exe
    if ($LASTEXITCODE) { throw "Draft reference compilation failed ($LASTEXITCODE)." }
    $images = & "$bin\cuobjdump.exe" -lelf draft-reference.exe
    if ($LASTEXITCODE -or "$images" -notmatch "sm_$Arch\.cubin") { throw "Missing sm_$Arch image." }
    $images | ForEach-Object { Write-Host $_ }
    $cuda = "$root\runtime\backend\cuda"
    Get-FileHash -Algorithm SHA256 -Path draft-reference.exe,$source,"$cuda\draft\input.cuh","$cuda\draft\head.cuh","$cuda\linear.cuh" |
        ForEach-Object { Write-Host "$($_.Hash)  $(Split-Path -Leaf $_.Path)" }
} finally {
    $env:TEMP, $env:TMP = $savedTemp, $savedTmp
    Pop-Location
}
