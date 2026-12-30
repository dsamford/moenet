#!/usr/bin/env bash
# Builds libmoenet_cuda.so for a release in a fixed container, so that the same source gives the same file on every
# machine. Needs Docker and no GPU. The worker and the self-test come from runtime/backend/build-linux.sh.
#   runtime/backend/cuda/build-linux.sh [OUTPUT_DIR]     default: .cache/linux-cuda
#   CPUS   limit for a shared machine
# build.sh has the options for other targets. A release needs all of them, which is the default.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$here/../../../.cache/linux-cuda}
# NVIDIA's CUDA toolkit 13.2.0 on Ubuntu 24.04, fixed by its digest: compiler, host compiler and static runtime.
image=nvidia/cuda@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
[ -z "${MNB_CUDA_ARCH:-}${MNB_CUDA_PTX:-}${MNB_CUDA_INCLUDE:-}" ] || { echo "a release build takes no MNB_CUDA_ options" >&2; exit 1; }
MNB_CUDA_IMAGE=$image MNB_CUDA_CPUS=${CPUS:-} MNB_CUDA_THREADS=${CPUS:-8} bash "$here/build.sh" "$out"
sha256sum "$out/libmoenet_cuda.so"
