# Build Flash from a pinned tree without mutating a running deployment.
# The optional CUDA build uses the same coordinator toolchain as Nano.
param(
    [ValidateRange(1,16)][int]$Jobs=3,
    [switch]$CudaCoordinator,
    [ValidatePattern('^fc-[0-9a-f]{3,12}$')][string]$ResumeStage
)
$ErrorActionPreference='Stop'
if($ResumeStage -and -not $CudaCoordinator){throw '-ResumeStage requires -CudaCoordinator'}
if($CudaCoordinator -and (-not $IsWindows -or -not [Environment]::Is64BitProcess)){
    throw 'The CUDA coordinator requires Windows x64 PowerShell 7'
}
$root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cache=Join-Path $root '.cache'
$archive=Join-Path $cache 'llama-src-b13735.tar.gz'
if((Get-FileHash -LiteralPath $archive).Hash -ne 'CD90709E82C94DF2D7499E7FD6FEC15B5F4E5025EDA783F79BBD0E739AA78430'){
    throw 'The pinned llama.cpp source archive is required.'
}
$vendor=Join-Path $cache 'llama'
$vulkan=Join-Path $vendor 'ggml-vulkan.dll'
if(-not $CudaCoordinator -and (-not (Test-Path -LiteralPath $vulkan) -or
    (Get-FileHash -LiteralPath $vulkan).Hash -ne 'DDC60C5606C6018E32703955D93FE917952D634B434CA2E53D364125042E34A3')){
    throw 'Install the pinned b13735 Vulkan library first.'
}
if($ResumeStage){
    $stage=Get-Item -LiteralPath (Join-Path $cache $ResumeStage)
    if(-not (Test-Path -LiteralPath (Join-Path $stage.FullName '.cache/cuda-coord-13/CMakeCache.txt'))){
        throw 'Expected a previous Flash CUDA configure directory'
    }
} else {
    $id=[guid]::NewGuid().ToString('N')
    $name=if($CudaCoordinator){'fc-'+$id.Substring(0,10)}else{'flash-'+$id}
    $stage=New-Item -ItemType Directory -Path (Join-Path $cache $name)
    $stageCache=New-Item -ItemType Directory -Path (Join-Path $stage.FullName '.cache')
    tar.exe -xf $archive -C $stageCache.FullName
    if($LASTEXITCODE){throw 'Source extraction failed'}
}
Write-Output "Flash staging $($stage.FullName)"
# Preserve timestamps on unchanged files so Ninja can reuse expensive CUDA
# objects. Touch changed files even when a checkout restored an older mtime.
$inputs=Get-ChildItem -LiteralPath $PSScriptRoot -File | Where-Object { $_.Extension -in '.mjs','.cpp','.inc','.hpp','.h' }
if($CudaCoordinator){
    $inputs+=Get-ChildItem -LiteralPath (Join-Path $root 'runtime/backend') -File -Recurse |
        Where-Object { $_.Extension -in '.cu','.cuh','.hpp','.h' }
}
foreach($inputFile in $inputs){
    $dst=Join-Path $stage.FullName $inputFile.FullName.Substring($root.Length+1)
    if($ResumeStage -and (Test-Path -LiteralPath $dst) -and
       (Get-FileHash -LiteralPath $dst).Hash -eq (Get-FileHash -LiteralPath $inputFile.FullName).Hash){continue}
    New-Item -ItemType Directory -Path (Split-Path $dst) -Force | Out-Null
    Copy-Item -LiteralPath $inputFile.FullName -Destination $dst
    [IO.File]::SetLastWriteTimeUtc($dst,[DateTime]::UtcNow)
}
Push-Location $stage.FullName
try {
    if($CudaCoordinator){node runtime/wan/patch.mjs --flash-cuda}
    else {node runtime/wan/patch.mjs}
    if($LASTEXITCODE){throw 'Graph patch failed'}
    if($CudaCoordinator){
        & "$PSScriptRoot/build-coordinator.ps1" -Flash -Jobs $Jobs
        $bin=Get-Item -LiteralPath '.cache/cuda-coordinator/bin'
        $probes=@('moenet-decode')
    } else {
        $bin=New-Item -ItemType Directory -Path (Join-Path $stage.FullName 'bin')
        cmake -S .cache/llama.cpp-b13735 -B build -G 'Visual Studio 17 2022' -A x64 -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER=13735 -DLLAMA_BUILD_COMMIT=fd36a77cf "-DCMAKE_CXX_FLAGS=/EHsc /DMOENET_FLASH=1 /MP$Jobs /fp:precise"
        if($LASTEXITCODE){throw 'Flash configure failed'}
        cmake --build build --config Release --parallel 1 --target moenet-decode moenet-segment ggml-cpu
        if($LASTEXITCODE){throw 'Flash build failed'}
        # Match the Nano Windows package. The vendor ggml-base.dll would
        # introduce a second OpenMP runtime (libomp.dll) absent from this build.
        Copy-Item -LiteralPath $vulkan -Destination $bin.FullName
        foreach($name in 'ggml.dll','ggml-base.dll','ggml-cpu.dll','llama.dll','moenet-decode.exe','moenet-segment.exe'){
            Copy-Item -LiteralPath (Join-Path 'build/bin/Release' $name) -Destination $bin.FullName
        }
        $probes=@('moenet-decode','moenet-segment')
    }
    # Exercise the staged DLL imports without opening a model or GPU.
    foreach($name in $probes){
        $start=New-Object System.Diagnostics.ProcessStartInfo
        $start.FileName=Join-Path $bin.FullName ($name+'.exe')
        $start.WorkingDirectory=$bin.FullName
        $start.UseShellExecute=$false
        $start.CreateNoWindow=$true
        $start.RedirectStandardError=$true
        $probe=[System.Diagnostics.Process]::Start($start)
        try {
            if(-not $probe.WaitForExit(15000)){ $probe.Kill(); throw "$name startup check timed out" }
            if($probe.ExitCode -ne 1 -or -not $probe.StandardError.ReadToEnd().Contains("usage: $name ")){
                throw "$name startup check failed with exit code $($probe.ExitCode)"
            }
        } finally { $probe.Dispose() }
    }
    Get-ChildItem -LiteralPath $bin.FullName -File | Get-FileHash -Algorithm SHA256 |
        ForEach-Object { Write-Output "$($_.Hash)  $($_.Path)" }
    Write-Output "Flash coordinator $($bin.FullName)"
} finally {Pop-Location}
