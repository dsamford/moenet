#!/bin/sh
# Builds the native worker's parts for Apple GPUs, runs the self-test on every path and packs the output, for testers.
#   sh runtime/backend/metal/check-mac.sh [--quick] [output directory]
# Needs macOS 14 or later, an M1 or newer, the Command Line Tools (xcode-select --install) and about 1 GB on the disk.
# --quick runs only the small test, for a first look. A device counts as tested only after the full run.
# The archive contains the chip's name, the versions of macOS and the tools, and the test's output. No serial numbers,
# user or host names; paths inside your home folder are shortened to ~.
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
quick=
if [ "${1:-}" = --quick ]; then quick=1; shift; fi
out=${1:-$here/build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
# Collect only this invocation's files. Never clear or archive a pre-existing
# log folder, which might contain unrelated private data.
scratch=$(mktemp -d "$out/.moenet-check.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
log=$scratch/log
mkdir "$log"
clean() { sed "s|$HOME|~|g"; }
failed=0

{
    sysctl -n machdep.cpu.brand_string hw.memsize hw.pagesize
    sw_vers
    clang++ --version | sed '/InstalledDir/d'
    xcrun --show-sdk-version
    git -C "$here" rev-parse HEAD 2>/dev/null
    git -C "$here" status --short --untracked-files=no -- .. 2>/dev/null
} 2>&1 | clean > "$log/system.txt"

echo "building ..."
if ! { bash "$here/../build.sh" "$out" && sh "$here/build.sh" "$out"; } > "$log/build.raw" 2>&1; then failed=1; fi
clean < "$log/build.raw" > "$log/build.txt"
rm -f "$log/build.raw"
if [ $failed = 1 ]; then
    echo "the build failed:"
    tail -20 "$log/build.txt"
else
    if ! "$out/moenet-segment-native" --devices > "$scratch/devices.raw" 2>&1; then failed=1; fi
    clean < "$scratch/devices.raw" > "$log/devices.txt"
    cat "$log/devices.txt"
    # The CPU reference against itself shows that the host programs work here.
    # Without --path the checker tests every path this device offers.
    # Forcing matrix produces a false failure on Macs without Metal 4. A missing path is printed with its reason.
    # The full test ends with a table of times for all paths.
    for backend in cpu metal; do
        for size in small full; do
            if [ $size = full ] && { [ -n "$quick" ] || [ "$backend" = cpu ]; }; then continue; fi
            file=$log/$backend-$size.txt
            args="--backend $backend"
            if [ $size = small ]; then args="$args --small --no-speed"; fi
            echo "$backend, $size test ..."
            # shellcheck disable=SC2086
            code=0
            "$out/moenet-native-check" $args > "$file.raw" 2>&1 || code=$?
            clean < "$file.raw" > "$file"
            rm -f "$file.raw"
            echo "exit code $code" >> "$file"
            grep "NOT offered" "$file" || true
            tail -2 "$file"
            if [ $code != 0 ]; then failed=1; break; fi  # the full test would only repeat it
        done
    done
fi
if [ "$failed" = 0 ]; then
    (cd "$out" && shasum -a 256 moenet-segment-native moenet-native-check libmoenet_cpu.dylib libmoenet_metal.dylib) > "$log/hashes.txt"
fi
tar -czf "$scratch/metal-check.tar.gz" -C "$log" .
mv -f "$scratch/metal-check.tar.gz" "$out/metal-check.tar.gz"
echo
if [ $failed = 0 ]; then echo "all tests passed"; else echo "NOT everything passed"; fi
echo "please send us $out/metal-check.tar.gz"
exit $failed
