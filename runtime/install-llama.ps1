# Windows x64, PowerShell 7. Engine only. No model download or GPU invocation.
$ErrorActionPreference = 'Stop'
$release = 'b13735'
$asset = 'llama-b13735-bin-win-vulkan-x64.zip'
$sha256 = '846bee5b71f06f9b371939bba1d1abcda13944891eb5d7abe24ca66ba386514e'
$cache = Join-Path (Split-Path -Parent $PSScriptRoot) '.cache/llama'
$archive = Join-Path $cache "$release.zip"
$server = Join-Path $cache 'llama-server.exe'
if (-not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'This installer targets Windows x64. For other systems pass --server with an installed llama-server.'
}
New-Item -ItemType Directory -Path $cache -Force | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/releases/download/$release/$asset" -OutFile $archive
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $sha256) {
    throw "Unexpected checksum for $archive. Refusing to extract."
}
if (-not (Test-Path -LiteralPath $server)) {
    Expand-Archive -LiteralPath $archive -DestinationPath $cache
}
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "Installation did not produce $server"
}
Write-Output "Archive SHA-256 verified. Server location: $server"
