# Optional, per-checkout Windows x64 compiler kit for the native CUDA tests.
# No installer, global environment changes, driver changes or release payloads.
[CmdletBinding()]
param(
    [string]$Cache,
    [string]$Out
)
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess -or $env:OS -ne 'Windows_NT') { throw 'Run from 64-bit Windows PowerShell or pwsh.' }
if (-not $Cache) { $Cache = Join-Path $PSScriptRoot '..\.cache\cuda-redist-13.2.0' }
if (-not $Out) { $Out = Join-Path $PSScriptRoot '..\.cache\cuda-13.2.0' }
$stage = "$Out.partial"
foreach ($dir in $Out, $stage) {
    if (Test-Path -LiteralPath $dir) { throw "Already present: $dir. Choose a fresh -Out directory to retry." }
}

$base = 'https://developer.download.nvidia.com/compute/cuda/redist/'
$manifest = 'redistrib_13.2.0.json'
$pin = '8CE26EE1CB7FF13286F20DD2C6EFBE268776BB13D71108C69CD04453B9D85D2B'
New-Item -ItemType Directory -Force -Path $Cache | Out-Null

function Get-CudaFile([string]$Relative, [string]$Name, [string]$Digest) {
    $file = Join-Path $Cache $Name
    if (-not (Test-Path -LiteralPath $file)) {
        Write-Host "Downloading $Name"
        & curl.exe --disable --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --retry 2 --max-time 300 -o "$file.partial" "$base$Relative"
        if ($LASTEXITCODE) { throw "Download failed for $Name" }
        if ((Get-FileHash -LiteralPath "$file.partial" -Algorithm SHA256).Hash -ne $Digest) { throw "SHA-256 mismatch for $Name" }
        Move-Item -LiteralPath "$file.partial" -Destination $file
    } elseif ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Digest) {
        throw "SHA-256 mismatch for cached $Name. Use a fresh -Cache directory."
    }
    return $file
}

$index = Get-Content -LiteralPath (Get-CudaFile $manifest $manifest $pin) -Raw | ConvertFrom-Json
# The compiler also needs libnvvm. The last two components let us inspect the DLL.
$archives = foreach ($name in 'cuda_nvcc','cuda_crt','cuda_cudart','cuda_cccl','libnvvm','cuda_cuobjdump','cuda_nvdisasm') {
    $entry = $index.$name.'windows-x86_64'
    if (-not $entry -or $entry.relative_path -notlike "$name/windows-x86_64/*.zip" -or $entry.relative_path.Contains('..')) {
        throw "Invalid manifest entry for $name"
    }
    Get-CudaFile $entry.relative_path "$name.zip" $entry.sha256
}

# Keep stale or partial builds out of the selected toolkit.
New-Item -ItemType Directory -Path $stage | Out-Null
foreach ($archive in $archives) {
    & tar.exe -xf $archive --strip-components 1 -C $stage
    if ($LASTEXITCODE) { throw "Cannot unpack $archive" }
}
& (Join-Path $stage 'bin\nvcc.exe') --version
if ($LASTEXITCODE) { throw 'CUDA compiler did not start.' }
Move-Item -LiteralPath $stage -Destination $Out
Write-Host "Toolkit ready. CUDA_PATH for a build shell: $((Resolve-Path -LiteralPath $Out).Path)"
