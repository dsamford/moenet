$ErrorActionPreference = 'Stop'
$output = Join-Path $PSScriptRoot 'build'
cmake -S $PSScriptRoot -B $output -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE -ne 0) { throw "DirectCompute worker configuration failed." }
cmake --build $output --config Release --target nano-d3d11
if ($LASTEXITCODE -ne 0) { throw "DirectCompute worker compilation failed." }
