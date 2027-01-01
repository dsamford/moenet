#!/bin/sh
# Builds OUT/libapple_emulated.so for tests on Linux (x86-64, clang 18 or
# later). Then build the engine or the driver against it:
#   RUSTFLAGS="--cfg apple_emulated -L OUT -C link-arg=-Wl,-rpath,OUT" cargo ... --features metal
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?output folder}
mkdir -p "$out"
cp "$here/msl.hpp" "$out/msl.hpp"
"${CXX:-clang++}" -std=c++20 -O2 -fPIC -shared -pthread -fcf-protection=none -Wall -Wextra -Wno-unused-parameter \
    -DAPPLE_MSL="\"$out/msl.hpp\"" -DAPPLE_BUILD="\"$(cat "$here/apple.cpp" "$here/msl.hpp" | sha256sum | cut -c1-16)\"" \
    "$here/apple.cpp" -ldl -Wl,-z,defs -o "$out/libapple_emulated.so"
