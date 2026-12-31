#!/usr/bin/env bash
# Tests one NVIDIA card before Ampere, such as a Tesla P40, with moenet's kernels. Needs no model files and no network.
#   ./test.sh [DEVICE]       DEVICE counts the cards that moenet's self-test lists, default 0
# Everything goes into result.txt, which has no host names, addresses, user names, serial numbers or folder names.
#   MAX_C      stop above this temperature, default 77. The card has no fan of its own
#   THREADS    processor threads for the reference, default: all
set -uo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
card=${1:-0} limit=${MAX_C:-77} out=$PWD/result.txt log=$PWD/.part.txt failed=0
case $card in ''|*[!0-9]*) echo "Expected a device number" >&2; exit 2;; esac
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is missing. Install NVIDIA's driver, branch 580" >&2; exit 2; }
PATH=$PATH:/usr/sbin:/sbin ldconfig -p 2>/dev/null | grep -q 'libgomp\.so\.1' || { echo "libgomp is missing. On Ubuntu or Debian: sudo apt install libgomp1" >&2; exit 2; }
say() { printf '%s\n' "$*" | tee -a "$out"; }
: > "$out"
say "moenet legacy CUDA test, $(cat "$here/VERSION" 2>/dev/null || echo 'unknown version')"
say "system: $(uname -sr), $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}"), glibc $(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2)"
say "processor: $(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -1), $(nproc) threads"
fields=index,name,driver_version,memory.total,memory.free,ecc.mode.current,ecc.mode.pending,temperature.gpu,power.limit,pcie.link.gen.max,pcie.link.width.current,compute_mode
say "$fields"
nvidia-smi --query-gpu=$fields --format=csv,noheader | tee -a "$out"
# The hottest card counts, because the numbers of nvidia-smi and of the self-test can differ.
hottest() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1; }
run() { # title, program, arguments
    local title=$1 folder=$2 job t top=0 begin=$SECONDS code; shift 2
    until t=$(hottest); [ -z "$t" ] || ! [ "$t" -ge 62 ] 2>/dev/null; do echo "waiting until the card is below 62 C, now $t"; sleep 10; done
    say ""; say "== $title: moenet-native-check $*"
    "$here/$folder/moenet-native-check" --backend cuda --device "$card" ${THREADS:+--threads "$THREADS"} "$@" > "$log" 2>&1 & job=$!
    while kill -0 $job 2>/dev/null; do
        t=$(hottest); case $t in ''|*[!0-9]*) t=0;; esac
        [ "$t" -gt "$top" ] && top=$t
        if [ "$t" -gt "$limit" ]; then kill $job; say "STOPPED at $t C. The card needs more air"; fi
        sleep 2
    done
    wait $job; code=$?
    sed "s|$here|.|g" "$log" | tee -a "$out"; rm -f "$log"
    say "-- exit code $code, $((SECONDS - begin)) s, hottest $top C"
    if [ $code != 0 ]; then failed=1; [ "$top" -gt "$limit" ] && finish; fi
}
finish() {
    say ""
    if [ $failed = 0 ]; then say "ALL TESTS PASSED"; else say "AT LEAST ONE TEST FAILED"; fi
    echo "Please send $(basename "$out") from this folder, also after a failure."
    exit $failed
}
run "quick test" bin --small --no-speed
run "full test, the one that counts" bin
run "full test with Flash's layer shapes" bin --flash --no-speed
if [ -d "$here/warp-check" ]; then
    run "threads of a warp, quick" warp-check --small --no-speed
    run "threads of a warp, full size" warp-check --no-speed
    run "threads of a warp, Flash" warp-check --flash --no-speed
fi
for path in dot baseline; do run "time per layer, $path" bin --layer-time --path $path; done
finish
