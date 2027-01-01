#!/bin/sh
# Runs the matrix kernels on a CPU device, with unreadable pages around every buffer, at every batch size that has code of
# its own. A changed kernel has to pass this before it runs on a card: there, a wrong address resets the engine.
#   ./check-stand-in.sh FOLDER [LIBRARY]   FOLDER holds moenet-native-check and libmoenet_cpu.so from ../../build.sh.
#                                          LIBRARY is a libmoenet_sycl.so already built with -DMSY_STAND_IN.
# Needs Intel's compiler and its OpenCL runtime for CPUs. Pass FLASH=1 to check the kernels of Mistral 5 Flash as well.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dir=$(cd "$1" && pwd)
lib=$(mktemp -d)
trap 'rm -rf "$lib"' EXIT
if [ $# -gt 1 ]; then cp "$2" "$lib"
else MNB_SYCL_TARGETS=spir64 MNB_SYCL_FLAGS="${MNB_SYCL_FLAGS:-} -DMSY_STAND_IN" "$here/../build.sh" "$lib"
fi
cp "$dir/moenet-native-check" "$dir/libmoenet_cpu.so" "$lib"
cd "$lib"
failed=0
one() {
    echo "== tiles of $STAND_IN_WIDTH outputs: $*"
    ./moenet-native-check --backend sycl --path matrix --small --no-speed "$@" > log 2>&1 && code=0 || code=$?
    grep -E "FAIL|PASS" log || tail -5 log
    [ $code = 0 ] || { echo "   ended with $code"; failed=1; }
}
for STAND_IN_WIDTH in 16 8; do
    export STAND_IN_WIDTH
    for model in "" ${FLASH:+--flash}; do
        one $model
        for rows in 48 64 128 512 2048; do one $model --rows $rows; done
        one $model --rows 64 --options sort_from=1
        one $model --rows 64 --options scores=1
    done
done
exit $failed
