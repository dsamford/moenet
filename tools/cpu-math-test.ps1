# From the workspace root after the two native builds. Does not load any weights.
$ErrorActionPreference="Stop"
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$setup = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$build = 'call "'+$setup+'" >nul && cl.exe /nologo /std:c++17 /EHsc /fp:precise /O2 /arch:AVX2 /Fo.cache\cpu-math-test.obj /Fe.cache\cpu-math-test.exe tools\cpu-math-test.cpp'
& cmd.exe /d /c $build
if($LASTEXITCODE){throw 'Windows math check did not compile'}
$windows=& .\.cache\cpu-math-test.exe
if($LASTEXITCODE){throw 'Windows math check failed'}
$linux=wsl.exe -d Ubuntu-D --exec bash -lc 'ulimit -c 0; nice -n 15 g++ -std=c++17 -ffp-contract=off -O3 -mavx2 -mfma tools/cpu-math-test.cpp -o ~/.cache/moenet-phase0/cpu-math-test && ~/.cache/moenet-phase0/cpu-math-test'
if($LASTEXITCODE){throw 'WSL math check failed'}
Write-Output "Windows $windows"
Write-Output "WSL $linux"
if($windows -cne $linux -or $windows -cne 'values=138762 checksum=b8dcda8c7ccd0362'){throw 'Native math fixture mismatch'}
