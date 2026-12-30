#!/usr/bin/env bash
# Builds everything that a Mac worker runs into OUT (default: .cache/macos-native), where the
# launcher looks for it. Needs Apple Silicon and the Command Line Tools, no Xcode and no sudo.
# Afterwards it lists the GPU and compares it with the CPU reference on a small generated model.
#   NODE=1  also download the official Node.js into .cache/node, checked by SHA-256
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$src/../.." && pwd)
out=${1:-$root/.cache/macos-native}
if [ "$(uname -s) $(uname -m)" != "Darwin arm64" ]; then
    echo "Run this on a Mac with Apple Silicon, in a terminal that does not use Rosetta" >&2; exit 1
fi
if ! xcode-select -p >/dev/null 2>&1; then
    echo "Install the Command Line Tools first: xcode-select --install" >&2; exit 1
fi

if [ "${NODE:-0}" = 1 ]; then
    name=node-v22.23.2-darwin-arm64
    sum=61130f394c1630d211dd50aecc4353d379480f36d3ac913cd85dbba1aed585c6
    mkdir -p "$root/.cache"
    archive=$root/.cache/$name.tar.gz
    [ -f "$archive" ] || { curl -fL --retry 3 -o "$archive.part" "https://nodejs.org/dist/v22.23.2/$name.tar.gz" && mv "$archive.part" "$archive"; }
    if ! echo "$sum  $archive" | shasum -a 256 -c - >/dev/null; then
        echo "Wrong SHA-256 for $archive. Delete it and try again" >&2; exit 1
    fi
    rm -rf "$root/.cache/node"
    mkdir "$root/.cache/node"
    tar -xzf "$archive" -C "$root/.cache/node" --strip-components 1 "$name/bin/node" "$name/LICENSE"
    echo "Node.js: $root/.cache/node/bin/node"
fi

# Build next to the old files, so that a failed build changes nothing.
temp=$out.new
rm -rf "$temp"
mkdir -p "$temp"
bash "$src/build.sh" "$temp"
bash "$src/metal/build.sh" "$temp"
for file in moenet-segment-native moenet-native-check libmoenet_cpu.dylib libmoenet_metal.dylib; do
    [ -f "$temp/$file" ] || { echo "Missing $file" >&2; exit 1; }
done
rm -rf "$out"
mv "$temp" "$out"
(cd "$out" && shasum -a 256 moenet-segment-native moenet-native-check libmoenet_cpu.dylib libmoenet_metal.dylib)
"$out/moenet-segment-native" --devices
"$out/moenet-native-check" --backend metal --small --no-speed
