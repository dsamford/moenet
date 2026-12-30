# Called by build.ps1 or build-flash.ps1 in a verified, patched llama.cpp tree.
param([ValidateRange(1,16)][int]$Jobs = 4, [switch]$Flash)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows -or -not [Environment]::Is64BitProcess) { throw 'Requires Windows x64 PowerShell 7' }
if (-not (Test-Path "$env:CUDA_PATH\lib\x64\cublas.lib")) {
    throw 'Set CUDA_PATH to the full CUDA toolkit including cuBLAS. The worker-only redist is insufficient.'
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -version '[17,18)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Requires Visual Studio 2022 with C++ tools' }
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$env:Path = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$env:CUDA_PATH\bin;$env:Path"
Get-Command ninja.exe, nvcc.exe, cl.exe -ErrorAction Stop | Select-Object Name,Source
& "$env:CUDA_PATH\bin\nvcc.exe" --version
$build = '.cache/cuda-coord-13'
$cxxFlags = '/EHsc /fp:precise'
if ($Flash) { $cxxFlags += ' /DMOENET_FLASH=1' }
$settings = @(
    '-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=ON','-DGGML_BACKEND_DL=ON',
    '-DGGML_CUDA=ON','-DGGML_CUDA_GRAPHS=ON','-DGGML_CUDA_FA=OFF','-DCMAKE_CUDA_ARCHITECTURES=120-real',
    '-DGGML_NATIVE=OFF','-DGGML_CPU=ON','-DGGML_CPU_ALL_VARIANTS=OFF','-DGGML_CPU_REPACK=OFF',
    '-DGGML_SSE42=ON','-DGGML_AVX=ON','-DGGML_AVX2=ON','-DGGML_BMI2=ON','-DGGML_FMA=ON','-DGGML_F16C=ON',
    '-DGGML_AVX_VNNI=OFF','-DGGML_AVX512=OFF','-DGGML_AVX512_VBMI=OFF','-DGGML_AVX512_VNNI=OFF',
    '-DGGML_AVX512_BF16=OFF','-DLLAMA_BUILD_COMMON=OFF','-DLLAMA_BUILD_TOOLS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_APP=OFF','-DLLAMA_BUILD_NUMBER=13735','-DLLAMA_BUILD_COMMIT=fd36a77cf',
    "-DCMAKE_CXX_FLAGS=$cxxFlags"
)
if ($Flash) {
    if ((Split-Path -Leaf (Get-Location).Path) -notmatch '^fc-[0-9a-f]{3,12}$') {
        throw 'Use build-flash.ps1 -CudaCoordinator to keep Flash separate from Nano.'
    }
    $settings += '-DMOENET_FLASH=ON'
} else { $settings += '-DMOENET_FLASH=OFF' }
cmake -S .cache/llama.cpp-b13735 -B $build -G Ninja @settings
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build $build --parallel $Jobs --target ggml-cuda ggml-cpu moenet-decode
if ($LASTEXITCODE) { throw 'CUDA coordinator build failed' }
$bin = '.cache/cuda-coordinator/bin'
New-Item -ItemType Directory -Force -Path $bin | Out-Null
foreach ($name in 'ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll','llama.dll','moenet-decode.exe') {
    Copy-Item -LiteralPath "$build/bin/$name" -Destination "$bin/$name" -Force
}
if ($Flash) {
    $exports = & dumpbin.exe /nologo /exports "$bin/ggml-cuda.dll"
    if ($LASTEXITCODE -or -not ($exports -match '\bmoenet_flash_draft_width\b')) {
        throw 'CUDA backend lacks Flash MTP geometry'
    }
} else {
    Get-FileHash "$bin/moenet-decode.exe","$bin/ggml-cuda.dll"
}
