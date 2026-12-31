#!/bin/sh
# Shows that the GPU is only kept awake on mains power, in about 4 minutes. Somebody has to unplug a MacBook once and plug it
# in again; the script says when. For testers.
#   sh runtime/backend/metal/check-power.sh [output directory] [--stand-in]
# --stand-in: nobody touches the cable. A small library answers the question for the power source instead of macOS.
# Needs the same as check-mac.sh and no administrator rights. It changes no setting and sends nothing. The file holds the
# chip's name, the version of macOS, the power source and times: no names or serial numbers.
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
out=$here/build
pretend=
for a in "$@"; do if [ "$a" = --stand-in ]; then pretend=yes; else out=$a; fi; done
mkdir -p "$out"
out=$(cd "$out" && pwd)
report=$out/metal-power.txt
state=$out/power-stand-in.txt
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
trap 'exit 1' INT TERM

echo "building ..."
if ! { bash "$here/../build.sh" "$out" && sh "$here/build.sh" "$out"; } > "$out/power-build.txt" 2>&1; then
    tail -20 "$out/power-build.txt"
    exit 1
fi
insert=
if [ $pretend ]; then
    cat > "$out/power-stand-in.c" <<'C'
#include <IOKit/ps/IOPowerSources.h>
#include <stdio.h>
#include <stdlib.h>
static CFStringRef source(CFTypeRef sources) {
    (void) sources;
    const char *path = getenv("MOENET_POWER_STAND_IN");
    FILE *f = path ? fopen(path, "r") : NULL;
    const int c = f ? fgetc(f) : 'A';
    if (f) fclose(f);
    return c == 'B' ? CFSTR(kIOPMBatteryPowerKey) : CFSTR(kIOPMACPowerKey);
}
__attribute__((used, section("__DATA,__interpose"))) static const struct { const void *now, *before; } swap = {
    (const void *) source, (const void *) IOPSGetProvidingPowerSourceType};
C
    cc -dynamiclib -o "$out/power-stand-in.dylib" "$out/power-stand-in.c" -framework IOKit -framework CoreFoundation
    insert=$out/power-stand-in.dylib
    echo "AC Power" > "$state"
fi
power() { if [ $pretend ]; then cat "$state"; else pmset -g ps | sed -n "1s/.*'\(.*\)'.*/\1/p"; fi; }
if [ "$(power)" != "AC Power" ]; then echo "Please plug the Mac in first."; exit 1; fi

{
    sysctl -n machdep.cpu.brand_string
    sw_vers -productVersion
    git -C "$here" rev-parse HEAD 2>/dev/null || true
    if [ $pretend ]; then echo "stand-in for the power source"; fi
    # Exit code 3: nothing but the times was asked for.
    { env ${insert:+DYLD_INSERT_LIBRARIES="$insert"} MOENET_POWER_STAND_IN="$state" "$out/moenet-native-check" --backend metal \
        --path simd --options kernels=measure --pauses 200 2>&1 || [ $? = 3 ]; } | while IFS= read -r line; do
        case $line in
        *" s  median of"*)
            at=$(echo "$line" | awk '{print $1}')
            echo "$(date +%T) $(power) |$line"
            if [ "$at" -ge 60 ] && [ -z "${unplug:-}" ]; then
                unplug=yes
                if [ $pretend ]; then echo "Battery Power" > "$state"; else echo ">>> UNPLUG the power cable now"; fi
            fi
            if [ "$at" -ge 125 ] && [ -z "${replug:-}" ]; then
                replug=yes
                if [ $pretend ]; then echo "AC Power" > "$state"; else echo ">>> PLUG the power cable IN again"; fi
            fi ;;
        MOENET_GPU_KEEP_AWAKE*|"4 rows after"*|*rror*) echo "$(date +%T) $(power) | $line" ;;
        esac
    done
} 2>&1 | tee "$out/power-raw.txt"
# The lines must say: mains, then "off, battery", then "on". The first times after each change don't count.
awk '
BEGIN { phase = 0 }
/MOENET_GPU_KEEP_AWAKE/ { said = said (/off, battery/ ? "off " : (/ on$/ ? "on " : "other ")); phase++; skip = 1; next }
/ s  median of/ { if (skip) { skip = 0; next } sum[phase] += $(NF-1); n[phase]++ }
END {
    for (i = 0; i <= phase; i++) if (n[i]) printf "%s: %.1f ms per batch, %d values\n", (i == 0 ? "mains" : (i == 1 ? "battery" : (i == 2 ? "mains again" : "later"))), sum[i] / n[i], n[i]
    if (said == "off on " && n[0] && n[1] && n[2]) print "PASSED: off on battery, on again on mains power"
    else print "NOT SEEN: expected one change to battery and one back, got: " said
}' "$out/power-raw.txt" | tee -a "$out/power-raw.txt"
sed "s|$HOME|~|g" "$out/power-raw.txt" > "$report"
rm -f "$out/power-raw.txt" "$out/power-build.txt" "$state"
echo
echo "please send us $report"
