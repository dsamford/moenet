#!/bin/sh
# Builds libmoenet_sycl.so with Intel's oneAPI compiler (tested with 2026.2).
#   ./build.sh [output directory]
#   MNB_SYCL_TARGETS   comma-separated -fsycl-targets. Default: portable code plus ahead-of-time code for Arc Alchemist,
#                      Battlemage, Lunar Lake and Xe-LP. "spir64" alone builds quickly; kernels are then compiled on first use.
# In a container:
#   docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/src" -w /src --entrypoint sh <oneAPI image with ocloc> \
#     -c '. /opt/intel/oneapi/setvars.sh >/dev/null; runtime/backend/sycl/build.sh out'
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
targets=${MNB_SYCL_TARGETS:-spir64,intel_gpu_bmg_g21,intel_gpu_bmg_g31,intel_gpu_lnl_m,intel_gpu_dg2_g10,intel_gpu_dg2_g11,intel_gpu_dg2_g12,intel_gpu_dg1,intel_gpu_tgllp,intel_gpu_rkl,intel_gpu_adl_s,intel_gpu_adl_p,intel_gpu_adl_n}
# Precise model: no reassociation, no flushing of subnormals.
# Division and square root must be correctly rounded, which is not SYCL's default.
flags="-fsycl -O2 -std=c++17 -fPIC -shared -fvisibility=hidden -Wall -Wdouble-promotion
  -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
  -fsycl-device-code-split=per_kernel -fsycl-range-rounding=disable"
# shellcheck disable=SC2086
icpx $flags ${MNB_SYCL_FLAGS:-} -fsycl-targets="$targets" "$here/moenet_sycl.cpp" -o "$out/libmoenet_sycl.so"
