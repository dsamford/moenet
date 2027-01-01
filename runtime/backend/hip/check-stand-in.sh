#!/usr/bin/env bash
# Runs the kernels on the CPU, with an unreadable page next to every buffer (see stand-in/hip/hip_runtime.h). A changed
# kernel has to pass this before it runs on a card: there, a wrong address is a page fault, and a card that hangs can stop
# all the others.
#   ./check-stand-in.sh FOLDER   FOLDER holds moenet-native-check and libmoenet_cpu.so from ../build.sh
# Needs the clang of ROCm (or CXX=clang++, 18 or newer) and a CPU with AVX2, but no card and no ROCm runtime.
# FLASH=1 checks the kernels of Mistral 5 Flash as well. STAND_IN_THREADS=N limits the load.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
dir=$(cd -- "${1:?folder with moenet-native-check}" && pwd)
cxx=${CXX:-$(ls -d /opt/rocm/lib/llvm/bin/clang++ /opt/rocm/*/lib/llvm/bin/clang++ 2>/dev/null | head -n 1 || true)}
[[ $cxx ]] || { echo 'No clang found. Set CXX.' >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# The attention of the small model is split only with less work memory. Indexes outside an array of a kernel end it too.
"$cxx" -x c++ -std=c++17 -O2 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wno-unknown-attributes -Wno-pass-failed \
    -fsanitize=bounds -fsanitize-trap=bounds -fPIC -shared -fvisibility=hidden -pthread \
    -DMNB_ATTENTION_BYTES=65536 -I"$here/stand-in" -o "$work/libmoenet_hip.so" "$here/moenet_hip.hip"
cp -- "$dir/moenet-native-check" "$dir/libmoenet_cpu.so" "$work"
cd -- "$work"
failed=0
one() {
    echo "== $*"
    local code=0
    env "$1" ./moenet-native-check --backend hip --small --no-speed --no-long "${@:2}" > log 2>&1 || code=$?
    grep -E 'FAIL|PASS|stand-in:' log || tail -n 5 log
    if [[ $code != 0 ]]; then echo "   ended with $code"; failed=1; fi
}
for model in "" ${FLASH:+--flash}; do
    for side in end start; do one STAND_IN_SIDE=$side --path matrix --rows 512 $model; done
    # Some kernels work on eight rows at a time. Only a size that isn't a multiple of eight has rows past the end.
    one STAND_IN_SIDE=end --path matrix --rows 20 $model
    for path in dot dot-wave baseline; do one STAND_IN_SIDE=end --path $path --rows 32 $model; done
done
exit $failed
