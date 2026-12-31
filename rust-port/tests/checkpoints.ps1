#requires -Version 7.0
<#
.SYNOPSIS
Checks pinned local target files and records full-vocabulary CPU logits.
.DESCRIPTION
Run from PowerShell 7 with Node 22+, rustup toolchain 1.97.1 and the locked
Cargo dependencies already cached. This script performs no downloads. Each
run uses a new build directory under .cache and writes private scores and
logs under results/local. Keep model files and outputs out of Git.

Pass one full Nano IQ2_XXS or MXFP4 target, or all three full Flash MXFP4
shards in source order. Do not pass an MTP head, layer or metadata excerpt.
The script hashes every model byte and runs the streamed CPU reference.
BudgetMiB covers admitted encoded tensors and state. Leave RAM for scratch,
the OS and, when requested, the separate native CPU oracle.
CacheMiB reserves room inside BudgetMiB for retained expert pairs. Simd
builds the optional simd feature. PrefetchExperts budgets a second pair.
Mapped uses read-only views of immutable local files on 64-bit Windows.
PageMiB bounds advisory read-ahead for the mapped streamed target.
Passes repeats the same forced sequence after a reset, keeping weights warm.

TokenCsv is a forced sequence of 1 to 4096 decimal IDs, including any BOS.
Each input token produces 262144 little-endian f32 scores (1 MiB). Golden
must contain these rows for the same model and sequence, without a header,
concatenating one full trace for each pass. Default is one pass.
Oracle and Golden are mutually exclusive. With neither, only trace creation
is checked. GgmlProducts selects trace-ggml for the Rust side.
Exact requires a reference and rejects any nonidentical logit bits.
Threads sets both CPU thread counts. Omit it for serial Rust and the
original two-thread oracle. Each trace records per-position decode times
in its stderr log. Model loading and writing the scores are excluded.

Exit 2 indicates a greedy-token mismatch or a non-identical replay.
A successful comparison reports
numerical drift in compare.csv even if all greedy decisions agree.
.EXAMPLE
./rust-port/tests/checkpoints.ps1 -Family nano -Models $nano -BudgetMiB 16384 -TokenCsv '1,21424' -Oracle .cache/rust-pt2-perf/llama_oracle.exe -Engine .cache/wan-engine
.EXAMPLE
./rust-port/tests/checkpoints.ps1 -Family flash -Models @($part1,$part2,$part3) -BudgetMiB 32768 -TokenCsv '1,21424' -Golden $reference -GgmlProducts
.EXAMPLE
./rust-port/tests/checkpoints.ps1 -Family nano -Models $nano -BudgetMiB 16384 -CacheMiB 4096 -Threads 8 -Simd -Passes 2 -GgmlProducts -Oracle $oracle -Engine $engine
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('nano', 'flash')][string]$Family,
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string[]]$Models,
    [Parameter(Mandatory)][ValidateRange(1, 17592186044415)][long]$BudgetMiB,
    [ValidateNotNullOrEmpty()][string]$TokenCsv = '1,21424',
    [ValidateNotNullOrEmpty()][string]$Oracle,
    [ValidateNotNullOrEmpty()][string]$Engine,
    [ValidateNotNullOrEmpty()][string]$Golden,
    [ValidateRange(1, 4096)][int]$Threads,
    [ValidateRange(0, 17592186044415)][long]$CacheMiB = 0,
    [ValidateRange(1, 16)][int]$Passes = 1,
    [switch]$Simd,
    [switch]$Mapped,
    [switch]$Overlap,
    [switch]$PrefetchExperts,
    [switch]$GgmlProducts,
    [switch]$Exact,
    [ValidateRange(0, 17592186044415)][long]$PageMiB = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$Family = $Family.ToLowerInvariant()

function Get-CheckpointFile([string]$Path) {
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    if (![IO.File]::Exists($full)) { throw "Missing file $Path" }
    return [IO.FileInfo]::new($full)
}

function Get-CheckpointPassDigests([string]$Path) {
    $file = [IO.File]::OpenRead($Path)
    $buffer = [byte[]]::new(1MB)
    $hash = [Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
    try {
        for ($p = 0; $p -lt $Passes; $p++) {
            $left = [long]$ids.Count * 1MB
            while ($left -gt 0) {
                $n = $file.Read($buffer, 0, [int][Math]::Min([long]$buffer.Length,$left))
                if (!$n) { throw 'Truncated scores during replay check.' }
                $hash.AppendData($buffer,0,$n)
                $left -= $n
            }
            [BitConverter]::ToString($hash.GetHashAndReset()).Replace('-', '')
        }
        if ($file.ReadByte() -ne -1) { throw 'Unexpected trailing scores.' }
    } finally {
        $hash.Dispose()
        $file.Dispose()
    }
}

# Process streams keep binary stdout intact on every supported PowerShell 7
# version. Drain stderr concurrently and isolate the oracle's DLL search path.
function Invoke-CheckpointTool {
    param([string]$Program, [string[]]$Arguments, [string]$OutputName, [string]$EngineDirectory)
    $start = [Diagnostics.ProcessStartInfo]::new($Program)
    $start.UseShellExecute = $false
    $start.WorkingDirectory = $root
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($word in $Arguments) { $start.ArgumentList.Add($word) }
    # Keep profile state and private oracle capture settings out of child
    # processes. Never change the calling shell or system environment.
    foreach ($name in @($start.Environment.Keys)) {
        if ($name -match '^(MOENET_|RAYON_NUM_THREADS$|OMP_NUM_THREADS$|OMP_THREAD_LIMIT$|OMP_DYNAMIC$)') {
            [void]$start.Environment.Remove($name)
        }
    }
    $countThreads = if ($EngineDirectory) { $oracleThreads } else { $rustThreads }
    $start.Environment['MOENET_PROFILE_TRACE'] = '1'
    $start.Environment['MOENET_MAPPED'] = if ($Mapped) { '1' } else { '0' }
    $start.Environment['MOENET_CPU_OVERLAP'] = if ($Overlap) { '1' } else { '0' }
    $start.Environment['MOENET_TRACE_PASSES'] = [string]$Passes
    $start.Environment['MOENET_CPU_THREADS'] = [string]$countThreads
    $start.Environment['OMP_NUM_THREADS'] = [string]$countThreads
    $start.Environment['OMP_DYNAMIC'] = 'FALSE'
    $start.Environment['MOENET_EXPERT_CACHE_MIB'] = [string]$CacheMiB
    if ($Arguments[0] -in @('trace','trace-ggml','stream-estimate')) {
        $start.Environment['MOENET_PAGE_MIB'] = [string]$PageMiB
    }
    $start.Environment['MOENET_GGML'] = if ($GgmlProducts) { '1' } else { '0' }
    $start.Environment['MOENET_PREFETCH_EXPERTS'] = if ($PrefetchExperts) { '1' } else { '0' }
    if ($EngineDirectory) {
        $start.Environment['PATH'] = $EngineDirectory + [IO.Path]::PathSeparator + $env:PATH
        $start.Environment['MOENET_DEMAND_MMAP'] = '1'
    }
    $stdout = [IO.File]::Open((Join-Path $results $OutputName), [IO.FileMode]::CreateNew)
    $stderr = $null
    $process = $null
    try {
        $stderr = [IO.File]::Open((Join-Path $results "$OutputName.stderr.log"), [IO.FileMode]::CreateNew)
        $process = [Diagnostics.Process]::Start($start)
        $readOut = $process.StandardOutput.BaseStream.CopyToAsync($stdout)
        $readErr = $process.StandardError.BaseStream.CopyToAsync($stderr)
        while (!$process.WaitForExit(500)) {
            # A failed copy can leave the producer blocked on a full pipe.
            if ($readOut.IsFaulted -or $readErr.IsFaulted) {
                $process.Kill()
                $process.WaitForExit()
                break
            }
        }
        [void]$readOut.GetAwaiter().GetResult()
        [void]$readErr.GetAwaiter().GetResult()
        $code = $process.ExitCode
    } finally {
        if ($process) { $process.Dispose() }
        if ($stderr) { $stderr.Dispose() }
        $stdout.Dispose()
    }
    if ($code -eq 2 -and $OutputName -eq 'compare.csv') {
        Write-Warning "Greedy decisions differ. See $results/compare.csv"
        exit 2
    }
    if ($code -ne 0) { throw "Exit $code while producing $OutputName. See $results/$OutputName.stderr.log" }
}

if ($CacheMiB -ge $BudgetMiB) { throw 'CacheMiB must fit inside BudgetMiB with room for non-expert weights.' }
if ($PageMiB -gt 0 -and !$Mapped) { throw '-PageMiB requires -Mapped.' }
if ($Oracle -and $Golden) { throw 'Choose either -Oracle or -Golden.' }
if ($Mapped -and (!$IsWindows -or ![Environment]::Is64BitProcess)) { throw '-Mapped requires 64-bit Windows.' }
if ($Exact -and !$Oracle -and !$Golden) { throw '-Exact requires an oracle or a golden trace.' }
if ($Engine -and !$Oracle) { throw '-Engine requires -Oracle.' }
if ($Oracle -and !$IsWindows) {
    throw 'The bundled CPU oracle uses Windows DLLs. Supply -Golden for other comparisons.'
}
$count = if ($Family -eq 'nano') { 1 } else { 3 }
if ($Models.Count -ne $count) { throw "Expected $count complete target file(s) for $Family." }
$ids = $TokenCsv.Split(',')
if ($ids.Count -gt 4096) { throw 'The token list exceeds the default context.' }
foreach ($id in $ids) {
    if ($id -cnotmatch '\A(?:0|[1-9][0-9]{0,5})\z' -or [int]$id -ge 262144) {
        throw 'Supply comma-separated decimal token IDs from 0 to 262143.'
    }
}
$scoreBytes = [long]$ids.Count * 1MB * $Passes
$files = @(foreach ($path in $Models) { Get-CheckpointFile $path })
if ($Golden) {
    $reference = Get-CheckpointFile $Golden
    if ($reference.Length -ne $scoreBytes) { throw "Expected $scoreBytes bytes in -Golden." }
}
if ($Oracle) {
    $oracleFile = Get-CheckpointFile $Oracle
    if (!$Engine) { $Engine = Join-Path $root '.cache/wan-engine' }
    $backend = Get-CheckpointFile (Join-Path $Engine 'moenet-cpu.dll')
    $llama = Get-CheckpointFile (Join-Path $Engine 'llama.dll')
}

# Import local pins from this checkout. No alternate or downloaded manifest.
$query = @'
import {gpuModel} from './runtime/wan/gpu-model.mjs';
import {flashFiles} from './runtime/wan/flash-model.mjs';
if (+process.versions.node.split('.')[0] < 22) throw Error('Node 22+ required');
const nano = ['iq2','mxfp4'].map(id => {
    const {bytes,sha256} = gpuModel(id);
    return {id,bytes,sha256};
});
console.log(JSON.stringify({nano,flash:flashFiles.slice(0,3)}));
'@
Push-Location -LiteralPath $root
try {
    $json = $query | & node --input-type=module -
    if ($LASTEXITCODE) { throw 'Unable to load local checkpoint pins.' }
    $pins = $json | ConvertFrom-Json
} finally {
    Pop-Location
}
$expected = @($pins.flash)
$profile = 'flash-mxfp4'
if ($Family -eq 'nano') {
    $expected = @($pins.nano | Where-Object { $_.bytes -eq $files[0].Length })
    if ($expected.Count -ne 1) { throw 'Unrecognized full Nano target size.' }
    $profile = $expected[0].id
}
for ($i = 0; $i -lt $count; $i++) {
    if ($files[$i].Length -ne $expected[$i].bytes) { throw "Incorrect size or order for target file $($i + 1)." }
}
$installed = & rustup toolchain list
if ($LASTEXITCODE -or !($installed -match '^1\.97\.1(?:-|\s|$)')) {
    throw 'Rust 1.97.1 must already be installed.'
}
for ($i = 0; $i -lt $count; $i++) {
    Write-Host "Checking SHA-256 for target file $($i + 1) of $count"
    # Avoid millions of small filesystem reads on external model drives.
    $reader = [IO.FileStream]::new($files[$i].FullName, [IO.FileMode]::Open,
        [IO.FileAccess]::Read, [IO.FileShare]::Read, 4MB, [IO.FileOptions]::SequentialScan)
    try {
        $hash = Get-FileHash -InputStream $reader -Algorithm SHA256
    } finally {
        $reader.Dispose()
    }
    if ($hash.Hash -ne $expected[$i].sha256) { throw "Wrong checkpoint digest or order for file $($i + 1)." }
}

$run = 'rust-checkpoint-' + [guid]::NewGuid().ToString('N')
$build = Join-Path $root ".cache/$run"
$results = Join-Path $root "results/local/$run"
[void][IO.Directory]::CreateDirectory($results)
Write-Host "Local results in $results"
$cargo = (Get-Command cargo -CommandType Application).Source
$rustThreads = if ($Threads) { $Threads } else { 1 }
$oracleThreads = if ($Threads) { $Threads } else { 2 }
$buildArgs = @('+1.97.1', 'build', '--release', '--bins', '--examples',
    '--manifest-path', 'rust-port/Cargo.toml', '--locked', '--offline', '--target-dir', $build)
$features = @()
if ($rustThreads -gt 1) { $features += 'parallel' }
if ($Simd) { $features += 'simd' }
if ($Mapped) { $features += 'mapped' }
if ($features.Count) { $buildArgs += @('--features', ($features -join ',')) }
Invoke-CheckpointTool $cargo $buildArgs 'build.log'

$suffix = if ($IsWindows) { '.exe' } else { '' }
$binary = Join-Path $build "release/moenet-reference$suffix"
$mode = if ($GgmlProducts) { 'trace-ggml' } else { 'trace' }
# target-estimate is informational. A streamed run only needs stream-estimate
# to fit the user's budget. Neither estimate allocates any weight payload.
Invoke-CheckpointTool $binary (@('target-estimate', $Family, '17592186044415') + $files.FullName) 'resident.bytes'
Invoke-CheckpointTool $binary (@('stream-estimate', $Family, $BudgetMiB) + $files.FullName) 'stream.bytes'
$resident = [long](Get-Content -LiteralPath (Join-Path $results 'resident.bytes') -Raw)
$stream = [long](Get-Content -LiteralPath (Join-Path $results 'stream.bytes') -Raw)
Write-Host "Resident estimate $resident bytes. Streamed estimate $stream bytes."
$actual = Join-Path $results 'actual.f32'
Invoke-CheckpointTool $binary (@($mode, $Family, $TokenCsv, $BudgetMiB) + $files.FullName) 'actual.f32'
if ([IO.FileInfo]::new($actual).Length -ne $scoreBytes) { throw 'Wrong Rust trace length.' }
if ($Oracle) {
    $oracleScores = Join-Path $results 'oracle.f32'
    $command = if ($Family -eq 'flash') { 'flash-logits' } else { 'logits' }
    $arguments = @($command) + $files.FullName + @($TokenCsv, $oracleScores, $backend.FullName, $oracleThreads)
    Invoke-CheckpointTool $oracleFile.FullName $arguments 'oracle.log' $llama.DirectoryName
    $reference = Get-CheckpointFile $oracleScores
    if ($reference.Length -ne $scoreBytes) { throw 'Wrong native trace length.' }
}
$scored = [bool]($Oracle -or $Golden)
$actualPasses = @(Get-CheckpointPassDigests $actual)
$referencePasses = @(if ($scored) { Get-CheckpointPassDigests $reference.FullName })
$matched = $scored -and (($actualPasses -join ',') -ceq ($referencePasses -join ','))
$replayed = ($actualPasses | Select-Object -Unique | Measure-Object).Count -eq 1 -and
    (!$scored -or ($referencePasses | Select-Object -Unique | Measure-Object).Count -eq 1)
[ordered]@{
    profile = $profile
    pins = $expected
    mode = $mode
    tokens = $TokenCsv
    budgetMiB = $BudgetMiB
    cacheMiB = $CacheMiB
    pageMiB = $PageMiB
    simd = [bool]$Simd
    mapped = [bool]$Mapped
    overlap = [bool]$Overlap
    passes = $Passes
    replayMatched = if ($Passes -gt 1) { $replayed }
    actualPassSha256 = $actualPasses
    requireExact = [bool]$Exact
    exactMatch = if ($scored) { $matched }
    referencePassSha256 = $referencePasses
    rustThreads = $rustThreads
    prefetchExperts = [bool]$PrefetchExperts
    oracleThreads = if ($Oracle) { $oracleThreads }
    oracleSha256 = if ($Oracle) { (Get-FileHash -LiteralPath $oracleFile.FullName).Hash }
    cpuSha256 = if ($Oracle) { (Get-FileHash -LiteralPath $backend.FullName).Hash }
    llamaSha256 = if ($Oracle) { (Get-FileHash -LiteralPath $llama.FullName).Hash }
    residentBytes = $resident
    streamBytes = $stream
    reference = if ($Oracle) { 'native' } elseif ($Golden) { 'golden' } else { 'none' }
    referenceSha256 = if ($scored) { (Get-FileHash -LiteralPath $reference.FullName).Hash }
    actualSha256 = (Get-FileHash -LiteralPath $actual).Hash
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $results 'run.json') -Encoding utf8
if (!$scored) {
    Write-Warning 'No oracle or golden scores supplied. The Rust trace is unscored.'
} else {
    $compare = Join-Path $build "release/examples/compare$suffix"
    Invoke-CheckpointTool $compare @($reference.FullName, $actual) 'compare.csv'
    Write-Host "All $($ids.Count * $Passes) greedy decisions agree. Review numerical drift in $results/compare.csv"
}
if ($Exact -and !$matched) {
    Write-Warning 'Logit bits differ from the reference. See compare.csv and run.json.'
    exit 2
}
if (!$replayed) {
    Write-Warning "Repeated traces differ in bits. Inspect the per-pass digests in $results/run.json"
    exit 2
}
