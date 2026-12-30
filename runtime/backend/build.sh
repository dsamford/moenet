#!/usr/bin/env bash
# Builds the CPU reference, the worker and the self-test into OUT (default: ./out).
# Device libraries have their own build scripts and go into the same folder.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$src/out}
cxx=${CXX:-g++}
mkdir -p "$out"
# Contraction stays off, so that the reference does not depend on the compiler. It runs on every
# x86-64 CPU: computers built around graphics cards often have none with AVX2.
$cxx -std=c++17 -O3 -march=x86-64 -ffp-contract=off -fopenmp -Wall -Wextra -shared -fPIC -fvisibility=hidden \
    -o "$out/libmoenet_cpu.so" "$src/cpu/moenet_cpu.cpp" & cpu=$!
$cxx -std=c++17 -O2 -Wall -Wextra -o "$out/moenet-segment-native" "$src/host/segment.cpp" -ldl & segment=$!
$cxx -std=c++17 -O2 -Wall -Wextra -o "$out/moenet-native-check" "$src/host/check.cpp" -ldl & check=$!
wait $cpu; wait $segment; wait $check
