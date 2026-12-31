#!/bin/sh
# Shows what keeping the GPU awake brings on this Mac and what it costs, in about 12 minutes. Writes one text file, for testers.
#   sh runtime/backend/metal/check-idle.sh [output directory]
# Needs the same as check-mac.sh and no administrator rights. It changes no setting and sends nothing. Leave the Mac alone
# meanwhile, on mains power. The file holds the chip's name, the version of macOS, times and watts: no names or serial numbers.
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
report=$out/metal-idle.txt
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
trap 'exit 1' INT TERM

echo "building ..."
if ! { bash "$here/../build.sh" "$out" && sh "$here/build.sh" "$out"; } > "$out/idle-build.txt" 2>&1; then
    tail -20 "$out/idle-build.txt"
    exit 1
fi
check="$out/moenet-native-check --backend metal"
# The sensor of the whole Mac, in mW, updated about once a minute. Only laptops have it. ioreg also knows serial numbers, so
# nothing but this figure may be kept.
watts() { ioreg -rn AppleSmartBattery | tr ',' '\n' | sed -n 's/.*"SystemPowerIn"=\([0-9]*\).*/\1/p' | head -1; }
gpu() { ioreg -r -c IOAccelerator -d 1 | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p' | head -1; }
# Every path is timed and the fastest used, whichever --path names. Exit code 3: nothing but the times was asked for.
measure() {
    code=0
    options="kernels=measure;awake=$1"
    shift
    # shellcheck disable=SC2086
    $check --path simd --options "$options" "$@" > "$out/idle-run.txt" 2>&1 || code=$?
    if [ $code != 3 ]; then tail -5 "$out/idle-run.txt"; fi
}

{
    sysctl -n machdep.cpu.brand_string
    sw_vers -productVersion
    git -C "$here" rev-parse HEAD 2>/dev/null || true
    pmset -g batt | head -1
    echo "small self-test, all paths, GPU kept awake:"
    # shellcheck disable=SC2086
    $check --small --no-speed 2>&1 | tail -1
    for awake in 1 0; do
        echo "awake=$awake"
        measure $awake --segment-only
        grep -E "^MOENET_GPU_KERNELS|^  rows  back|^ +(1|2|4|8|16) +[0-9.]+ +[0-9.]+ +[0-9.]+$" "$out/idle-run.txt" || true
    done
    for awake in 0 1 1 0; do
        measure $awake --pauses 90 &
        run=$!
        list=
        sleep 25
        while kill -0 $run 2>/dev/null; do list="$list $(watts)"; sleep 5; done
        wait $run || true
        echo "awake=$awake: $(grep '^4 rows after' "$out/idle-run.txt" || echo 'no times')"
        echo "  whole Mac, mW:${list:- not readable}"
    done
    sleep 2
    echo "GPU use in percent after the program has ended: $(gpu) $(sleep 1; gpu) $(sleep 1; gpu)"
} 2>&1 | tee "$out/idle-raw.txt"
sed "s|$HOME|~|g" "$out/idle-raw.txt" > "$report"
rm -f "$out/idle-raw.txt" "$out/idle-run.txt" "$out/idle-build.txt"
echo
echo "please send us $report"
