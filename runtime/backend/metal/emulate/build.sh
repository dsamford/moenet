#!/bin/sh
# Builds the Metal backend with emulated kernels, as OUT/libmoenet_metal.so, for tests on Linux (x86-64, clang 18 or later).
# It shows whether the arithmetic and the logic are right, never whether Metal compiles or runs the shaders correctly.
#   emulate/build.sh [output directory]
# Also builds OUT/tensor-test, which runs the products of tensor.metal alone.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$here/build}
mkdir -p "$out"
cxx=${CXX:-clang++}
flags="-Wall -Wextra -Wno-unused-parameter -Wno-unknown-attributes -Wno-ignored-attributes"
# The shaders again with real address spaces: a pointer into the wrong memory is an error.
"$cxx" -std=c++20 $flags -DMNB_SPACES -fsyntax-only "$here/emulate/engine.cpp"
"$cxx" -std=c++20 -O2 -march=x86-64-v3 -ffp-contract=off -fPIC -fvisibility=hidden $flags -c "$here/emulate/engine.cpp" -o "$out/engine.o"
"$cxx" -std=c++17 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -c "$here/backend.cpp" -o "$out/backend.o"
"$cxx" -shared -pthread "$out/engine.o" "$out/backend.o" -o "$out/libmoenet_metal.so"
"$cxx" -std=c++17 -O1 -pthread -Wall -Wextra "$here/emulate/tensor_test.cpp" "$out/engine.o" -o "$out/tensor-test"
rm -f "$out/engine.o" "$out/backend.o"
