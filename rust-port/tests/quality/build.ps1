# Standalone answer capture built against the existing reference crate.
param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$build=[IO.Path]::GetFullPath($Out)
$prefix=[IO.Path]::GetFullPath("$root/.cache") + [IO.Path]::DirectorySeparatorChar
if(-not $build.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $build)){
    throw 'Choose a fresh build folder under .cache.'
}
$null=New-Item -ItemType Directory -Path $build
$env:CARGO_TARGET_DIR=$build
$env:CARGO_INCREMENTAL='0'
$env:RUSTFLAGS='-Ctarget-cpu=native -Cstrip=symbols'
cargo +1.97.1 build --manifest-path "$root/rust-port/Cargo.toml" --offline --locked --release --features mapped,simd,parallel,device-rows -j3 --bin moenet-reference
if($LASTEXITCODE){throw 'CPU reference build failed'}
$deps=Join-Path $build 'release/deps'
$reference=@(Get-ChildItem -LiteralPath $deps -Filter 'libmoenet_reference-*.rlib')
$json=@(Get-ChildItem -LiteralPath $deps -Filter 'libserde_json-*.rlib')
if($reference.Count -ne 1 -or $json.Count -ne 1){throw 'Expected one reference library and one serde_json library'}
rustc +1.97.1 --edition 2021 -Ctarget-cpu=native -Cstrip=symbols -O "$PSScriptRoot/answers.rs" --extern "moenet_reference=$($reference[0].FullName)" --extern "serde_json=$($json[0].FullName)" -L "dependency=$deps" -o "$build/answers.exe"
if($LASTEXITCODE){throw 'CPU answer capture build failed'}
Get-FileHash -LiteralPath "$build/answers.exe"
