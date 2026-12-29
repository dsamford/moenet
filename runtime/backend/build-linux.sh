#!/usr/bin/env bash
# Builds the native Linux worker, its HIP library, the CPU reference and the self-test in a fixed container, so that
# the same source gives the same files on every machine. Needs Docker and no GPU.
#   runtime/backend/build-linux.sh [OUTPUT_DIR]     default: .cache/linux-native
#   CPUS     limit for a shared machine
#   TARGETS  comma-separated GPU targets, default: all. A release needs all of them
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$src/../../.cache/linux-native}
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
# The Dockerfile copies nothing, so it needs no build context.
docker build -t moenet-native-build - < "$src/linux.Dockerfile"
docker run --rm --network none ${CPUS:+--cpus "$CPUS"} -u "$(id -u):$(id -g)" -e HOME=/tmp ${TARGETS:+-e "TARGETS=$TARGETS"} ${CPUS:+-e "JOBS=$CPUS"} \
    -v "$(dirname -- "$src"):/src:ro" -v "$out:/out" moenet-native-build bash -c '
        set -e
        bash /src/backend/build.sh /out
        # A runtime-only ROCm has no /opt/rocm/lib link, so name both places.
        export HIPCC_LINK_FLAGS_APPEND="-Wl,-rpath,/opt/rocm/lib:/opt/rocm/core-$ROCM/lib"
        # The compiler derives a symbol name from its options, the job count included. A fixed one keeps the file the same.
        export HIPCC_COMPILE_FLAGS_APPEND=-cuid=moenet
        bash /src/backend/hip/build.sh /out
        cd /out
        cp "/opt/rocm/core-$ROCM/share/doc/hip/LICENSE.md" LICENSE-hip
        chmod 644 LICENSE-hip
        strip --strip-unneeded moenet-segment-native moenet-native-check libmoenet_cpu.so libmoenet_hip.so
        sha256sum moenet-segment-native moenet-native-check libmoenet_cpu.so libmoenet_hip.so LICENSE-hip'
