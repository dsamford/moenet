#!/bin/sh
# Builds the native worker's parts for Apple GPUs, runs the self-test on every path and packs the output, for testers.
#   sh runtime/backend/metal/check-mac.sh [--quick] [output directory]
# Needs macOS 14 or later, an M1 or newer, the Command Line Tools (xcode-select --install) and about 1 GB on the disk.
# --quick runs only the small test, for a first look. A device counts as tested only after the full run.
# The archive contains the chip's name, the versions of macOS and the tools, and the test's output. No serial numbers,
# user or host names; paths inside your home folder are shortened to ~.
set -u
here=$(cd "$(dirname "$0")" && pwd)
quick=
if [ "${1:-}" = --quick ]; then quick=1; shift; fi
out=${1:-$here/build}
mkdir -p "$out/log"
out=$(cd "$out" && pwd)
log=$out/log
rm -f "$log"/*.txt
clean() { sed "s|$HOME|~|g"; }
failed=0

{
    sysctl -n machdep.cpu.brand_string hw.memsize hw.pagesize
    sw_vers
    clang++ --version | sed '/InstalledDir/d'
    xcrun --show-sdk-version
    git -C "$here" rev-parse HEAD 2>/dev/null
    git -C "$here" status --short -- . 2>/dev/null
} 2>&1 | clean > "$log/system.txt"

echo "building ..."
if ! { bash "$here/../build.sh" "$out" && sh "$here/build.sh" "$out"; } > "$log/build.raw" 2>&1; then failed=1; fi
clean < "$log/build.raw" > "$log/build.txt"
rm -f "$log/build.raw"
if [ $failed = 1 ]; then
    echo "the build failed:"
    tail -20 "$log/build.txt"
else
    "$out/moenet-segment-native" --devices 2>&1 | clean > "$log/devices.txt"
    cat "$log/devices.txt"
    # The CPU reference against itself shows that the host programs work here.
    set -- "cpu:baseline" "metal:baseline" "metal:simd" "metal:matrix"
    for test in "$@"; do
        backend=${test%%:*}
        path=${test#*:}
        for size in small full; do
            if [ $size = full ] && { [ -n "$quick" ] || [ "$backend" = cpu ]; }; then continue; fi
            file=$log/$backend-$path-$size.txt
            args="--backend $backend"
            if [ "$backend" = metal ]; then args="$args --path $path"; fi
            if [ $size = small ]; then args="$args --small --no-speed"; fi
            echo "$test, $size test ..."
            # shellcheck disable=SC2086
            "$out/moenet-native-check" $args > "$file.raw" 2>&1
            code=$?
            clean < "$file.raw" > "$file"
            rm -f "$file.raw"
            echo "exit code $code" >> "$file"
            tail -2 "$file"
            if [ $code != 0 ]; then failed=1; break; fi  # the full test would only repeat it
        done
    done
fi
shasum -a 256 "$out"/libmoenet_* "$out"/moenet-* 2>/dev/null | sed 's|  .*/|  |' > "$log/hashes.txt"
tar -czf "$out/metal-check.tar.gz" -C "$log" .
echo
if [ $failed = 0 ]; then echo "all tests passed"; else echo "NOT everything passed"; fi
echo "please send us $out/metal-check.tar.gz"
exit $failed
