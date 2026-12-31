# Tests one NVIDIA card before Ampere, such as a Tesla P40, with moenet's kernels. Needs no model files and no network.
# Theoretically supported on Windows, but untested: no such card has run this here yet.
#   powershell -ExecutionPolicy Bypass -File test.ps1 -Bin FOLDER [-Device 0]
# FOLDER is the output folder of build.ps1 -Legacy. Device counts the cards that moenet's self-test lists.
# Everything goes into result.txt, which has no computer names, addresses, user names, serial numbers or folder names.
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [string]$WarpCheck,              # output folder of build.ps1 -Legacy -CheckWarps
    [ValidateRange(0, 63)][int]$Device = 0,
    [ValidateRange(50, 90)][int]$MaxC = 77, # stop above this temperature. The card has no fan of its own
    [ValidateRange(0, 256)][int]$Threads = 0,
    [string]$Out = 'result.txt'
)
$ErrorActionPreference = 'Stop'
$Bin = (Resolve-Path -LiteralPath $Bin).ProviderPath
if ($WarpCheck) { $WarpCheck = (Resolve-Path -LiteralPath $WarpCheck).ProviderPath }
$smi = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
if (-not (Test-Path -LiteralPath $smi)) { throw "nvidia-smi is missing. Install NVIDIA's driver, branch 580." }
Set-Content -LiteralPath $Out -Value 'moenet legacy CUDA test' -Encoding ASCII
$script:failed = $false
function Say([string]$Text) { Write-Host $Text; Add-Content -LiteralPath $Out -Value $Text -Encoding ASCII }
# The hottest card counts, because the numbers of nvidia-smi and of the self-test can differ.
function Get-Hottest {
    $values = & $smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ }
    if ($values) { return ($values | Measure-Object -Maximum).Maximum }
    return 0
}
function Invoke-Test([string]$Title, [string]$Folder, [string[]]$Arguments) {
    while (($t = Get-Hottest) -ge 62) { Write-Host "waiting until the card is below 62 C, now $t"; Start-Sleep 10 }
    Say ''
    Say "== ${Title}: moenet-native-check $($Arguments -join ' ')"
    $all = @('--backend', 'cuda', '--device', "$Device") + $Arguments
    if ($Threads) { $all += '--threads', "$Threads" }
    $log = [IO.Path]::GetTempFileName(); $errors = [IO.Path]::GetTempFileName()
    $begin = Get-Date; $top = 0; $stopped = $false
    $job = Start-Process -FilePath (Join-Path $Folder 'moenet-native-check.exe') -ArgumentList $all -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $errors
    $null = $job.Handle # keeps the exit code readable in PowerShell 5.1
    while (-not $job.HasExited) {
        $t = Get-Hottest
        if ($t -gt $top) { $top = $t }
        if ($t -gt $MaxC) { $stopped = $true; Say "STOPPED at $t C. The card needs more air"; Stop-Process -Id $job.Id -Force -ErrorAction SilentlyContinue }
        Start-Sleep 2
    }
    $job.WaitForExit()
    foreach ($line in @(Get-Content -LiteralPath $log) + @(Get-Content -LiteralPath $errors)) { if ($null -ne $line) { Say $line.Replace($Folder, '.') } }
    Remove-Item -LiteralPath $log, $errors
    Say "-- exit code $($job.ExitCode), $([int]((Get-Date) - $begin).TotalSeconds) s, hottest $top C"
    if ($job.ExitCode -ne 0) { $script:failed = $true }
    return $stopped
}
Say "system: Windows $([Environment]::OSVersion.Version)"
Say "processor: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name), $([Environment]::ProcessorCount) threads"
# driver_model: TCC, WDDM or MCDM
$fields = 'index,name,driver_version,driver_model.current,driver_model.pending,memory.total,memory.free,ecc.mode.current,ecc.mode.pending,temperature.gpu,power.limit,pcie.link.gen.max,pcie.link.width.current,compute_mode'
Say $fields
& $smi "--query-gpu=$fields" --format=csv,noheader | ForEach-Object { Say $_ }
$tests = @(
    @('quick test', $Bin, @('--small', '--no-speed')),
    @('full test, the one that counts', $Bin, @()),
    @("full test with Flash's layer shapes", $Bin, @('--flash', '--no-speed'))
)
if ($WarpCheck) {
    $tests += , @('threads of a warp, quick', $WarpCheck, @('--small', '--no-speed'))
    $tests += , @('threads of a warp, full size', $WarpCheck, @('--no-speed'))
    $tests += , @('threads of a warp, Flash', $WarpCheck, @('--flash', '--no-speed'))
}
foreach ($path in 'dot', 'baseline') { $tests += , @("time per layer, $path", $Bin, @('--layer-time', '--path', $path)) }
foreach ($test in $tests) { if (Invoke-Test $test[0] $test[1] $test[2]) { break } }
Say ''
if ($script:failed) { Say 'AT LEAST ONE TEST FAILED' } else { Say 'ALL TESTS PASSED' }
Write-Host 'Please send result.txt, also after a failure.'
exit [int]$script:failed
