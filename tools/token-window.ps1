# Run from the project root after build.ps1. Use -Report to save a new JSON report.
# This reads the vocabulary and checks the decoder's admission rule. It creates no KV cache.
param(
    [string]$Model = (Join-Path $env:LOCALAPPDATA 'Moenet\models\NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'),
    [string]$Report
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$originalPath = $env:PATH
$target = Get-Item -LiteralPath $Model
$control = Get-Content -Raw -LiteralPath (Join-Path $root 'results/paired-local.json') | ConvertFrom-Json
if ($control.modelSha256 -ne '72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839' -or $target.Length -ne 26760020512) {
    throw 'Expected the pinned Nano local control and GGUF'
}
# Bound I/O during the trial. The complete model digest was checked by the local
# control. Recheck the prefix containing this GGUF's vocabulary and metadata.
$prefix = [byte[]]::new(19277796)
$file = $target.OpenRead()
try { $file.ReadExactly($prefix, 0, $prefix.Length) } finally { $file.Dispose() }
$prefixHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($prefix)).ToLowerInvariant()
if ($prefixHash -ne '6f38da824141aff9f8ced4368e9941dde8d796103862d20332fcabc2c687309e') {
    throw 'Unexpected GGUF vocabulary prefix'
}
$decoder = Get-Content -Raw -LiteralPath (Join-Path $root 'runtime/wan/decode.cpp')
if (-not $decoder.Contains('n>0 && n<=int(llama_n_ctx(ctx))-cap')) {
    throw 'Decoder admission rule changed. Review the boundary fixture.'
}
Push-Location -LiteralPath $root
try {
    $null = New-Item -ItemType Directory -Force -Path .cache/token-window
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $build = 'call "' + $vcvars + '" >nul && cl.exe /nologo /std:c++17 /EHsc /MD /O2 /I.cache\llama.cpp-b13735\include /I.cache\llama.cpp-b13735\ggml\include /Iruntime\wan /Fo.cache\token-window\token-window.obj /Fe.cache\token-window\token-window.exe tools\token-window.cpp .cache\wan-build\src\Release\llama.lib'
    $log = & cmd.exe /d /c $build 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Standalone compiler failed $log" }
    $env:PATH = (Join-Path $root '.cache/wan-engine') + ';' + $originalPath
    $output = & .cache/token-window/token-window.exe $target.FullName 2> .cache/token-window/vocab.log
    if ($LASTEXITCODE -ne 0) { throw 'Tokenizer test failed. See .cache/token-window/vocab.log.' }
    $row = $output | ConvertFrom-Json
    $result = [ordered]@{
        kind = 'moenet-token-window-v1'
        scope = 'Vocabulary tokenization and mirrored decoder budget check only'
        control = 'paired-local.json'
        controlModelSha256 = $control.modelSha256
        verifiedPrefixBytes = $prefix.Length
        verifiedPrefixSha256 = $prefixHash
        model = $target.Name
        tokenizerDllSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath .cache/wan-engine/llama.dll).Hash.ToLowerInvariant()
        contextAllocated = $false
        generatedTokens = 0
        tokenizer = $row
    } | ConvertTo-Json -Depth 6
} finally {
    $env:PATH = $originalPath
    Pop-Location
}
if ($Report) {
    $path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Report)
    $stream = [IO.File]::Open($path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($result + [Environment]::NewLine)
        $stream.Write($bytes, 0, $bytes.Length)
    } finally { $stream.Dispose() }
}
$result
