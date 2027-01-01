#!/bin/sh
# The Metal driver's own tests with every setting of the emulated runtime.
# Run it in rust-port after build.sh, with the same RUSTFLAGS.
set -eu
log=$(mktemp) power=$(mktemp)
trap 'rm -f "$log" "$power"' EXIT
check() { # NAME ARGUMENT... , with settings in $with
    name=$1
    shift
    if env ${with:-} cargo test --quiet --offline --locked --manifest-path accelerator/Cargo.toml --test apple_driver -- "$@" >"$log" 2>&1; then
        echo "ok      $name"
    else
        echo "FAILED  $name"
        grep -v '^GPU\|matrix' "$log" | tail -20
        exit 1
    fi
}
with= check default
with="APPLE_EMULATED_SIDE=start" check "unreadable page in front"
with="APPLE_EMULATED_FAMILY=9" check "Apple9"
with="APPLE_EMULATED_FAMILY=9 APPLE_EMULATED_NO_TENSORS=1" check "Apple9 without tensors"
with="APPLE_EMULATED_FAMILY=9 APPLE_EMULATED_TILE16=1" check "Apple9 with 16-row tensors"
with="APPLE_EMULATED_FAMILY=9 APPLE_EMULATED_MACOS=14.0.0" check "Apple9 with macOS 14"
with="APPLE_EMULATED_MACOS=14.0.0" check "macOS 14"
with="APPLE_EMULATED_NO_TENSORS=1" check "Apple10 without tensors"
with="APPLE_EMULATED_TILE16=1" check "Apple10 with 16-row tensors"
with="APPLE_EMULATED_NO_RESIDENCY=1" check "no residency set"
with="MOENET_GPU_KEEP_AWAKE=0" check "no keep-awake"
for n in 1 2 30 60; do
    with="MOENET_GPU_KEEP_AWAKE=0 APPLE_EMULATED_FAIL=$n" check "command buffer $n fails" --ignored a_failed
done
pauses() { # SETTING POWER LINE
    echo "$2" >"$power"
    with="APPLE_EMULATED_TRACE=1 APPLE_EMULATED_POWER=$power MOENET_GPU_KEEP_AWAKE=$1" check "pauses, keep-awake '$1', $2" --ignored --nocapture pauses_with
    jobs=$(grep -c 'launch moenet_count' "$log" || true)
    said=$(grep '^MOENET_GPU_KEEP_AWAKE' "$log" || true)
    if [ "$said" != "$3" ] || { [ "$1$2" = mains ] || [ "$1$2" = 1battery ]; } && [ "$jobs" -eq 0 ]; then
        echo "FAILED  $jobs jobs, said '$said'"
        exit 1
    fi
    if { [ -n "$3" ] || [ "$1" = 0 ]; } && [ "$jobs" -ne 0 ]; then
        echo "FAILED  $jobs jobs where none may run"
        exit 1
    fi
}
pauses "" mains ""
pauses "" battery "MOENET_GPU_KEEP_AWAKE off, battery"
pauses "" hot "MOENET_GPU_KEEP_AWAKE off, hot"
pauses "" low "MOENET_GPU_KEEP_AWAKE off, Low Power Mode"
pauses 1 battery ""
pauses 1 hot "MOENET_GPU_KEEP_AWAKE off, hot"
pauses 0 mains ""
