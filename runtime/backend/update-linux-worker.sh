#!/usr/bin/env bash
# Refresh just the native protocol executable of a Linux source installation.
# Keep the ABI-compatible GPU libraries, inference cache and enrollment intact.
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo 'This worker runs on Linux.' >&2; exit 1; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
bin="$HOME/.cache/moenet-phase0-vulkan/build/bin"
if [[ ! -d "$bin" ]]; then
    echo "No source installation in $bin. See docs/native-backends.md." >&2
    exit 1
fi
# The candidate must be on the same filesystem, beside the GPU libraries.
tmp=$(mktemp "$bin/.moenet-segment-native.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -o "$tmp" "$here/host/segment.cpp" -ldl
chmod 755 "$tmp"
"$tmp" --devices
mv -fT -- "$tmp" "$bin/moenet-segment-native"
sha256sum "$bin/moenet-segment-native"
echo 'Restart the Node worker from the updated source checkout.'
