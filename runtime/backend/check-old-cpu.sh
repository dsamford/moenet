#!/usr/bin/env bash
# Runs the Linux programs on an emulated x86-64 CPU without AVX (Nehalem, 2008). A native worker's
# host can be that old. Needs Docker and network access, but no GPU. Takes about 5 minutes.
#   runtime/backend/check-old-cpu.sh BIN_DIR     for example the bin folder of an unpacked release
set -euo pipefail
bin=$(cd -- "${1:?bin folder}" && pwd)
docker run --rm ${CPUS:+--cpus "$CPUS"} -v "$bin:/bin-under-test:ro" ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 bash -c '
    set -e
    (apt-get update && apt-get install -y --no-install-recommends qemu-user libvulkan1 libgomp1) >/dev/null 2>&1
    cd /bin-under-test
    failed=0
    try() { # expected exit code, text to find, command
        code=0; want=$1 text=$2; shift 2
        [ -e "$1" ] || { echo "MISSING $1"; failed=1; return; }
        out=$(qemu-x86_64 -cpu Nehalem "./$@" 2>&1) || code=$?
        if [ $code = $want ] && grep -q "$text" <<<"$out"; then echo "ok      $*"
        else echo "FAILED  $* (exit $code)"; tail -n 3 <<<"$out"; failed=1; fi
    }
    # The Vulkan worker is not listed: llama.cpp needs AVX2.
    try 2 moenet-vulkan-info-v1 moenet-vulkan-info
    try 0 moenet-native-info-v1 moenet-segment-native --devices
    try 0 "^PASSED: 0 of" moenet-native-check --backend cpu --small --no-speed
    if [ -e node ]; then try 0 "^v" node --version; fi
    exit $failed'
