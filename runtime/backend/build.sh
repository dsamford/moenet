#!/usr/bin/env bash
# Builds the CPU reference, the worker and the self-test into OUT (default: ./out).
# Device libraries have their own build scripts and go into the same folder.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$src/out}
mkdir -p "$out"
if [ "$(uname -s)" = Darwin ]; then
    # Apple Silicon with the Command Line Tools. Their compiler has no OpenMP, so the reference
    # starts its own threads. The linker signs each file for this machine.
    # Found by its full path, the compiler doesn't look for the SDK itself.
    export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
    cxx=${CXX:-$(xcrun -f clang++)}
    flags=(-std=c++17 -arch arm64 "-mmacosx-version-min=${MACOSX_DEPLOYMENT_TARGET:-14.0}" -Wall -Wextra)
    # Some installations keep outdated C++ headers next to the compiler. The SDK has the right ones.
    if ! echo '#include <vector>' | "$cxx" "${flags[@]}" -x c++ -fsyntax-only - 2>/dev/null; then
        flags+=(-nostdinc++ -isystem "$SDKROOT/usr/include/c++/v1")
    fi
    "$cxx" "${flags[@]}" -O3 -ffp-contract=off -dynamiclib -fvisibility=hidden -install_name @rpath/libmoenet_cpu.dylib \
        -o "$out/libmoenet_cpu.dylib" "$src/cpu/moenet_cpu.cpp" & cpu=$!
    "$cxx" "${flags[@]}" -O2 -o "$out/moenet-segment-native" "$src/host/segment.cpp" & segment=$!
    "$cxx" "${flags[@]}" -O2 -o "$out/moenet-native-check" "$src/host/check.cpp" & check=$!
    wait $cpu; wait $segment; wait $check
    exit
fi
cxx=${CXX:-g++}
# Contraction stays off, so that the reference does not depend on the compiler. It runs on every
# x86-64 CPU: computers built around graphics cards often have none with AVX2.
$cxx -std=c++17 -O3 -march=x86-64 -ffp-contract=off -fopenmp -Wall -Wextra -shared -fPIC -fvisibility=hidden \
    -o "$out/libmoenet_cpu.so" "$src/cpu/moenet_cpu.cpp" & cpu=$!
$cxx -std=c++17 -O2 -Wall -Wextra -pthread -o "$out/moenet-segment-native" "$src/host/segment.cpp" -ldl & segment=$!
$cxx -std=c++17 -O2 -Wall -Wextra -pthread -o "$out/moenet-native-check" "$src/host/check.cpp" -ldl & check=$!
wait $cpu; wait $segment; wait $check
