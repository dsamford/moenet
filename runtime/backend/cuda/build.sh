#!/bin/bash
# Builds libmoenet_cuda.so with nvcc from a CUDA toolkit container. No card is needed.
#   runtime/backend/cuda/build.sh OUTPUT_DIR
#   MNB_CUDA_LEGACY  1: libmoenet_cuda_legacy.so for the Tesla P40 and other cards before Ampere, from toolkit 12.9.2.
#                    CUDA 13 cannot build for them, and 12.9 is the last toolkit before it
#   MNB_CUDA_IMAGE   toolkit image, 13.x, or 12.x for the legacy library
#   MNB_CUDA_ARCH    code objects, default: all supported cards
#                    (120a, not 120: the FP4 instruction needs the architecture-specific target)
#   MNB_CUDA_PTX     PTX for cards without a code object, compiled by the driver (default 80; "none")
#   MNB_CUDA_DEFINES tests only: CHECK_WARPS TEST_NEWER, see warps.cuh and moenet_cuda.cu
#   MNB_CUDA_CPUS, MNB_CUDA_THREADS  limits for a shared machine
#   MNB_CUDA_INCLUDE folder of moenet_backend.h, tensors.hpp and expert-observer.hpp, default: runtime/backend
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?output folder}"
out=$(cd "$1" && pwd)
include=$(cd "${MNB_CUDA_INCLUDE:-$here/..}" && pwd)
name=libmoenet_cuda image=nvidia/cuda:13.2.0-devel-ubuntu24.04 arch="80 86 89 90 100 120a" ptx=80 gen=""
if [ "${MNB_CUDA_LEGACY:-}" = 1 ]; then
    name=libmoenet_cuda_legacy image=nvidia/cuda:12.9.2-devel-ubuntu24.04 arch=61 ptx=61 gen="-DMNB_CUDA_LEGACY -Wno-deprecated-gpu-targets"
fi
for d in ${MNB_CUDA_DEFINES:-}; do gen="$gen -DMNB_CUDA_$d"; done
for a in ${MNB_CUDA_ARCH:-$arch}; do gen="$gen -gencode arch=compute_$a,code=sm_$a"; done
ptx=${MNB_CUDA_PTX:-$ptx}
[ "$ptx" = none ] || gen="$gen -gencode arch=compute_$ptx,code=compute_$ptx"
# Correctly rounded division and kept denormals are part of the specification.
# They are nvcc's defaults, and are stated so that nothing can change them unseen.
docker run --rm --network none ${MNB_CUDA_CPUS:+--cpus "$MNB_CUDA_CPUS"} -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$here:/src/cuda:ro" -v "$include/moenet_backend.h:/src/moenet_backend.h:ro" -v "$include/tensors.hpp:/src/tensors.hpp:ro" \
  -v "$include/expert-observer.hpp:/src/expert-observer.hpp:ro" -v "$out:/out" \
  --entrypoint nvcc "${MNB_CUDA_IMAGE:-$image}" \
  -std=c++17 -O3 --threads "${MNB_CUDA_THREADS:-8}" --prec-div=true --prec-sqrt=true --ftz=false $gen \
  -Xcompiler -fPIC,-fvisibility=hidden,-Wall -shared /src/cuda/moenet_cuda.cu -o "/out/$name.so"
