# Builds moenet_sycl.dll with Intel's oneAPI compiler for Windows. UNTESTED: nobody has run this script or the library on
# Windows yet. Run it in the "Intel oneAPI command prompt", with ocloc installed for ahead-of-time code.
#   .\build.ps1 [-Out folder] [-Targets list]     -Targets spir64 builds without ocloc; kernels are then compiled on first use.
param(
    [string]$Out = "$PSScriptRoot\build",
    [string]$Targets = "spir64,intel_gpu_bmg_g21,intel_gpu_bmg_g31,intel_gpu_lnl_m,intel_gpu_dg2_g10,intel_gpu_dg2_g11,intel_gpu_dg2_g12,intel_gpu_dg1,intel_gpu_tgllp,intel_gpu_rkl,intel_gpu_adl_s,intel_gpu_adl_p,intel_gpu_adl_n"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $Out | Out-Null
# The same flags as build.sh, which explains them. -fPIC and -fvisibility do not exist on Windows.
& icpx -fsycl -O2 -std=c++17 -shared -Wall -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt `
    -fsycl-device-code-split=per_kernel -fsycl-range-rounding=disable "-fsycl-targets=$Targets" `
    "$PSScriptRoot\moenet_sycl.cpp" -o "$Out\moenet_sycl.dll"
if ($LASTEXITCODE) { throw "icpx failed" }
