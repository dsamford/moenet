#!/bin/sh
# Builds libmoenet_metal.dylib on macOS 14 or later with the Command Line Tools (no Xcode needed).
#   ./build.sh [output directory]
# The shaders go into the library as text. macOS compiles them when the device is opened.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
cxx=${CXX:-$(xcrun -f clang++)}
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in params.h common.metal baseline.metal simd.metal tensor.metal; do
    printf 'const char text_%s[] = R"MNBSHADER(\n' "${name%.*}"
    cat "$here/$name"
    printf ')MNBSHADER";\n'
done > "$tmp/shaders.inc"
# Some installations of the Command Line Tools keep outdated C++ headers beside the compiler: use the SDK's.
headers="$SDKROOT/usr/include/c++/v1"
flags="-O2 -fPIC -fvisibility=hidden -Wall -Wextra -mmacosx-version-min=14.0"
if [ -d "$headers" ]; then flags="$flags -nostdinc++ -isystem $headers"; fi
# shellcheck disable=SC2086
"$cxx" -std=c++17 $flags -c "$here/backend.cpp" -o "$tmp/backend.o"
# shellcheck disable=SC2086
"$cxx" -std=c++17 $flags -fobjc-arc -I"$tmp" -c "$here/engine_metal.mm" -o "$tmp/engine.o"
"$cxx" -dynamiclib -mmacosx-version-min=14.0 -install_name @rpath/libmoenet_metal.dylib "$tmp/backend.o" "$tmp/engine.o" \
    -framework Metal -framework Foundation -o "$out/libmoenet_metal.dylib"
echo "built $out/libmoenet_metal.dylib"
