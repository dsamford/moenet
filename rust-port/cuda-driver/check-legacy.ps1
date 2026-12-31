# Offline Windows check. Compile exactly the PTX selected by the Rust driver.
[CmdletBinding()]
param(
    [string]$ToolDir = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin",
    [ValidatePattern('^[\w-]+(/[\w-]+)*$')]
    [string]$Run = "cuda-legacy-$([guid]::NewGuid().ToString('N'))"
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$build = (New-Item -ItemType Directory -Path "$root/.cache/$Run").FullName
$logs = (New-Item -ItemType Directory -Path "$root/results/local/$Run").FullName
git -C $root rev-parse HEAD *> "$logs/source.txt"
if ($LASTEXITCODE) { throw 'Cannot identify revision' }
Get-FileHash "$PSScriptRoot/src/*.rs","$PSScriptRoot/src/*.ptx" | Export-Csv "$logs/sources.csv"
& "$ToolDir/ptxas.exe" --version *> "$logs/compiler.txt"
if ($LASTEXITCODE) { throw 'Cannot identify ptxas' }

# Test configuration makes the independent dense arithmetic probes available.
@"
type Result<T> = std::result::Result<T, String>;
#[path = r"$PSScriptRoot/src/image.rs"]
mod image;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let cc: i32 = args[1].parse().unwrap();
    let selected = image::Image::select((cc / 10, cc % 10)).unwrap();
    let dir = std::path::Path::new(&args[2]);
    std::fs::write(dir.join(format!("experts-{cc}.ptx")), selected.experts().unwrap().to_bytes()).unwrap();
    std::fs::write(dir.join(format!("probes-{cc}.ptx")), selected.probes().unwrap().to_bytes()).unwrap();
}
"@ | Set-Content -Encoding utf8 "$build/export.rs"
rustc +1.97.1 --edition 2021 --cfg test -Aunused_imports "$build/export.rs" -o "$build/export.exe" *> "$logs/export.log"
if ($LASTEXITCODE) { throw 'Cannot build image exporter' }
foreach ($sm in 61, 75) {
    & "$build/export.exe" $sm $build *> "$logs/export-$sm.log"
    if ($LASTEXITCODE) { throw "PTX export failed on SM$sm" }
    foreach ($kind in 'experts', 'probes') {
        $name = "$kind-$sm"
        & "$ToolDir/ptxas.exe" -v "-arch=sm_$sm" "$build/$name.ptx" -o "$build/$name.cubin" *> "$logs/$name.log"
        if ($LASTEXITCODE) { throw "Assembly failed for $name" }
        & "$ToolDir/cuobjdump.exe" -sass "$build/$name.cubin" *> "$logs/$name.sass"
        if ($LASTEXITCODE) { throw "Disassembly failed for $name" }
        $sass = Get-Content "$logs/$name.sass" -Raw
        if ($sass -match 'IMMA|HMMA|Function : (group_|retile)') { throw "Unexpected grouped code in $name" }
        $required = if ($kind -eq 'experts') { 'mx_project', 'q8_project' } else { 'test_i8' }
        foreach ($entry in $required) {
            $body = ($sass -split 'Function : ' | Where-Object { $_.StartsWith("$entry") })
            if (!$body -or $body -notmatch 'IDP\.4A\.S8\.S8') { throw "Missing native signed DP4A in $name $entry" }
        }
        Write-Output "$name assembled with signed DP4A"
    }
}
Get-FileHash "$build/*.ptx","$build/*.cubin" | Export-Csv "$logs/images.csv"
Write-Output "Offline assembly passed. Logs in results/local/$Run"
