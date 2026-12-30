# PowerShell 7 x64, VS 2022 C++ and CMake. Keep the stock b13735 installation intact.
param([switch]$CoreOnly, [ValidateRange(1,16)][int]$Jobs = 1, [switch]$CudaCoordinator)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    if (-not (Test-Path .cache/llama/llama-server.exe)) { & ./runtime/install-llama.ps1 }
    $archive = '.cache/llama-src-b13735.tar.gz'
    if (-not (Test-Path -LiteralPath $archive)) {
        curl.exe -fL --retry 2 -o $archive https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13735
        if ($LASTEXITCODE -ne 0) { throw "llama.cpp download failed" }
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne 'CD90709E82C94DF2D7499E7FD6FEC15B5F4E5025EDA783F79BBD0E739AA78430') {
        throw 'Source archive SHA-256 mismatch'
    }
    if (-not (Test-Path .cache/llama.cpp-b13735/src/llama-graph.cpp)) {
        tar.exe -xf $archive -C .cache
        if ($LASTEXITCODE -ne 0) { throw "Source extraction failed" }
    }
    node runtime/wan/patch.mjs
    if ($LASTEXITCODE -ne 0) { throw "Graph patch failed" }
    if ($CudaCoordinator) {
        if ($CoreOnly) { throw 'Choose -CudaCoordinator or -CoreOnly' }
        & "$PSScriptRoot/build-coordinator.ps1" -Jobs $Jobs
        return
    }
    cmake -S .cache/llama.cpp-b13735 -B .cache/wan-build -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER=13735 -DLLAMA_BUILD_COMMIT=fd36a77cf "-DCMAKE_CXX_FLAGS=/EHsc /MP8"
    if ($LASTEXITCODE -ne 0) { throw "Configure failed" }
    $targets = @('llama','ggml-cpu')
    if (-not $CoreOnly) { $targets += 'moenet-bank','moenet-decode','moenet-segment','moenet-vulkan-info' }
    # Override the cached /MP setting without invalidating already built targets.
    $previous = $env:_CL_
    try {
        $env:_CL_ = "$previous /MP$Jobs /fp:precise"
        cmake --build .cache/wan-build --config Release --parallel 1 --target @targets
    } finally { $env:_CL_ = $previous }
    if ($LASTEXITCODE -ne 0) { throw 'Integration build failed' }
    $bin = '.cache/wan-engine'
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Get-ChildItem .cache/llama -File | Where-Object {
        $_.Name -eq 'llama-server.exe' -or ($_.Extension -eq '.dll' -and $_.Name -ne 'llama.dll')
    } | Copy-Item -Destination $bin -Force
    Copy-Item .cache/wan-build/bin/Release/llama.dll -Destination $bin -Force
    Copy-Item .cache/wan-build/bin/Release/ggml-cpu.dll -Destination "$bin/moenet-cpu.dll" -Force
    if (-not $CoreOnly) { Copy-Item .cache/wan-build/bin/Release/moenet-bank.exe -Destination $bin -Force }
    if (-not $CoreOnly) { Copy-Item .cache/wan-build/bin/Release/moenet-decode.exe -Destination $bin -Force }
    if (-not $CoreOnly) { Copy-Item .cache/wan-build/bin/Release/moenet-segment.exe -Destination $bin -Force }
    if (-not $CoreOnly) { Copy-Item .cache/wan-build/bin/Release/moenet-vulkan-info.exe -Destination $bin -Force }
    & "$bin/llama-server.exe" --version
    if ($LASTEXITCODE -ne 0) { throw "Could not start custom engine" }
} finally { Pop-Location }
