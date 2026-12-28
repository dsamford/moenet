param([string] $CudaArchitectures = 'native')
$ErrorActionPreference = 'Stop'
$output = Join-Path $PSScriptRoot 'build'
cmake -S $PSScriptRoot -B $output -G "Visual Studio 17 2022" -A x64 -DMOENET_CUDA=ON -DMOENET_HIP=OFF "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
if ($LASTEXITCODE -ne 0) { throw "CUDA worker configuration failed." }
cmake --build $output --config Release --target nano-cuda
if ($LASTEXITCODE -ne 0) { throw "CUDA worker compilation failed." }
