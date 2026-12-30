#!/usr/bin/env bash
# Builds libmoenet_sycl.so in a fixed container, so that the same source gives the same file on every machine.
# Needs Docker and no GPU. The worker and the self-test come from runtime/backend/build-linux.sh.
#   runtime/backend/sycl/build-linux.sh [OUTPUT_DIR]     default: .cache/linux-sycl
#   CPUS              limit for a shared machine
#   MNB_SYCL_TARGETS  see build.sh. A release needs all of them, which is the default
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:-$src/../../.cache/linux-sycl}
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
# The Dockerfile copies nothing, so it needs no build context.
docker build -t moenet-sycl-build - < "$src/sycl/linux.Dockerfile"
docker run --rm --network none ${CPUS:+--cpus "$CPUS"} -u "$(id -u):$(id -g)" -e HOME=/tmp ${MNB_SYCL_TARGETS:+-e "MNB_SYCL_TARGETS=$MNB_SYCL_TARGETS"} \
    -v "$src:/src:ro" -v "$out:/out" moenet-sycl-build bash -c '
        set -e
        # Intel installs its runtime outside the search path, and its Level Zero adapter does not find libumf there.
        # Naming both folders and libumf here lets the library load without setvars.sh.
        one=/opt/intel/oneapi umf=/opt/intel/oneapi/umf/1.2/lib
        export MNB_SYCL_FLAGS="-Wl,-rpath,$one/compiler/$ONEAPI/lib:$umf -L$umf -Wl,--no-as-needed -l:libumf.so.1 -Wl,--as-needed"
        bash /src/sycl/build.sh /out
        strip --strip-unneeded /out/libmoenet_sycl.so
        cd /out && sha256sum libmoenet_sycl.so'
