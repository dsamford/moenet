#Requires -Version 7.0
# Optional Nano multi-token prediction weights. Keep the target model and
# MISTRAL-LICENSE.md in the same directory. Neither is modified here.
param([string]$ModelDir = (Join-Path $env:LOCALAPPDATA 'Moenet\models'))
$ErrorActionPreference = 'Stop'

$name = 'mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
$revision = 'f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b'
$url = "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/$revision/$name"
$sha256 = '36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19'
$bytes = 3530462432L

function Assert-MtpArtifact([string]$Path) {
    $item = Get-Item -LiteralPath $Path
    if ($item.PSIsContainer -or $item.Length -ne $bytes) {
        throw "Expected $bytes bytes at $Path. Existing data preserved."
    }
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $sha256) {
        throw "SHA-256 mismatch at $Path. Move the file aside before retrying."
    }
}

$directory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelDir)
[IO.Directory]::CreateDirectory($directory) | Out-Null
$target = Join-Path $directory $name
$partial = "$target.part"
if (Test-Path -LiteralPath $target) {
    Assert-MtpArtifact $target
} else {
    $offset = 0L
    if (Test-Path -LiteralPath $partial) {
        $item = Get-Item -LiteralPath $partial
        if ($item.PSIsContainer -or $item.Length -gt $bytes) {
            throw "Invalid partial download at $partial. Move it aside before retrying."
        }
        $offset = $item.Length
    }
    if ($offset -lt $bytes) {
        Write-Host "Downloading $name from byte $offset of $bytes"
        curl.exe --disable --fail --location --retry 4 --proto '=https' --proto-redir '=https' --continue-at - --output $partial $url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed (curl exit $LASTEXITCODE). Re-run to resume $partial."
        }
    }
    Assert-MtpArtifact $partial
    # Promote only a verified file and never overwrite a concurrent download.
    [IO.File]::Move($partial, $target)
}
Write-Output $target
