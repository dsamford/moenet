#!/usr/bin/env bash
# Builds libmoenet_hip.so with the ROCm compiler into OUT (default: ../out).
# TARGETS: comma-separated GPU targets; default all that this backend covers.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$src/../out}
targets=${TARGETS:-gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1010,gfx1011,gfx1012,gfx1030,gfx1031,gfx1032,gfx1034,gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1200,gfx1201}
mkdir -p "$out"
flags=()
for t in ${targets//,/ }; do flags+=("--offload-arch=$t"); done
# Input codes need correctly rounded division and subnormals. Both are defaults; stated here so that they stay.
${HIPCC:-hipcc} -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -fPIC -shared -fvisibility=hidden \
    -fhip-fp32-correctly-rounded-divide-sqrt -fno-gpu-flush-denormals-to-zero ${JOBS:+-parallel-jobs=$JOBS} \
    "${flags[@]}" -o "$out/libmoenet_hip.so" "$src/moenet_hip.hip"
