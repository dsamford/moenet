#!/usr/bin/env bash
# Builds libmoenet_cuda.so and libmoenet_cuda_legacy.so (for cards before Ampere) for a release in fixed containers, so that
# the same source gives the same files on every machine. Needs Docker and no GPU. The worker and the self-test come from runtime/backend/build-linux.sh.
#   runtime/backend/cuda/build-linux.sh [OUTPUT_DIR]     default: .cache/linux-cuda
#   CPUS   limit for a shared machine
#   ONLY   cuda or cuda_legacy, default: both
# build.sh has the options for other targets. A release needs all of them, which is the default.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$here/../../../.cache/linux-cuda}
# NVIDIA's CUDA toolkit 13.2.0 on Ubuntu 24.04, fixed by its digest: compiler, host compiler and static runtime.
image=nvidia/cuda@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
# CUDA toolkit 12.9.2 on Ubuntu 24.04. CUDA 13 cannot build for Pascal and Volta, and there is no 12.x after 12.9.
legacy=nvidia/cuda@sha256:16656a1ef115bca9e1f820c6349876f1486d2b3c9a0e615773799fe402960dc5
[ -z "${MNB_CUDA_ARCH:-}${MNB_CUDA_PTX:-}${MNB_CUDA_INCLUDE:-}${MNB_CUDA_LEGACY:-}${MNB_CUDA_DEFINES:-}" ] || { echo "a release build takes no MNB_CUDA_ options" >&2; exit 1; }
build() { # library, image, 1 for the legacy one
    [ "${ONLY:-$1}" = "$1" ] || return 0
    MNB_CUDA_LEGACY=$3 MNB_CUDA_IMAGE=$2 MNB_CUDA_CPUS=${CPUS:-} MNB_CUDA_THREADS=${CPUS:-8} bash "$here/build.sh" "$out"
    sha256sum "$out/libmoenet_$1.so"
}
build cuda "$image" ''
build cuda_legacy "$legacy" 1
