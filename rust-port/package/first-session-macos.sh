#!/bin/sh
# The first session on a Mac: tests the GPU and the network program. Stops at
# the first failure. Everything stays in one folder, nothing is installed and
# no setting is changed.
#
#   ~/moenet-test/bin             from `build-macos.sh --tests`, built here or copied with scp
#   ~/moenet-test/moenet          or this checkout, which is then built first. That needs Rust
#   ~/moenet-test/models          for part 2: spine.gguf, layer-01.gguf and layer-02.gguf of Nano mxfp4-q8 (6.8 GB)
#   ~/moenet-test/mx-reference    optional: results of an RTX 5090, for the size of a difference
#
#   sh ~/moenet-test/bin/first-session-macos.sh [1|2]
#
# Part 1 tests the programs, the driver and single products, without a model.
# Part 2 computes blocks of the model and adds to the same log. Without a
# number both run. Part 2 needs 16 GB of free memory. Connect mains power,
# leave the lid open and close large programs. Ctrl-C stops it in order. The
# log is ~/moenet-test/first-session.log, without names, addresses or serial
# numbers.
#   HEAT_SECONDS   length of the last test, default 600
#   LONG_ROWS      rows of the longer block test, default 401
#   STOP_ROWS      rows of the run that is stopped, default 4096
set -eu
umask 077
# shellcheck disable=SC2046 # one name per line
unset $(env | sed -n 's/^\(MOENET_[A-Za-z0-9_]*\)=.*/\1/p')
part=${1:-all}
case $part in 1 | 2 | all) ;; *) echo "Usage: $0 [1|2]" >&2; exit 2 ;; esac
base=$HOME/moenet-test
here=$(cd -- "$(dirname -- "$0")" && pwd)
bin=$base/bin
log=$base/first-session.log
work=$base/first-session-work
mark=$work/made-by-first-session-macos
mkdir -p "$base"
if [ -e "$work" ]; then
    [ -f "$mark" ] || { echo "$work contains something else. Move it away first" >&2; exit 1; }
    rm -rf "$work"
fi
mkdir "$work"
: > "$mark"
[ "$part" = 2 ] || : > "$log"

host=$(uname -n)
clean() { sed -e "s|$HOME|~|g" -e "s|$host|HOST|g" -e "s|${host%%.*}|HOST|g"; }
say() { printf '%s\n' "$*" | clean | tee -a "$log"; }
fail() { say "STOPPED: $*"; say "Please send $log"; exit 1; }
child='' awake=''
# The GPU finishes its batch first. Nothing is killed.
interrupted() {
    trap '' INT TERM
    [ -z "$child" ] || { kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; }
    fail 'you interrupted it'
}
finish() { [ -z "$awake" ] || kill "$awake" 2>/dev/null || :; rm -rf "$work"; }
trap interrupted INT TERM
trap finish EXIT
# attempt PROGRAM ARGS: its output goes to $work/out, its status is returned.
attempt() {
    "$@" > "$work/out" 2>&1 < /dev/null &
    child=$!
    status=0
    wait "$child" || status=$?
    child=''
    return "$status"
}
show() { tail -n "$1" "$work/out" | clean | tee -a "$log"; }
# must NAME LINES PROGRAM ARGS: with the last LINES of its output in the log.
must() {
    name=$1 lines=$2
    shift 2
    say "== $name"
    attempt "$@" || { show 40; fail "$name"; }
    show "$lines"
}
state() { say "time $(date -u +%H:%M:%S) UTC, $(pmset -g batt | head -n 1), $(memory_pressure -Q 2>/dev/null | tail -n 1)"; }

say "== part $part, macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) >> 30)) GiB"
state
pmset -g batt | head -n 1 | grep -q 'AC Power' || fail 'connect mains power first'
caffeinate -i -w $$ &
awake=$!

programs='moenet-gpu moenet-net moenet-check apple_driver block_check expert_fixture'
if [ ! -e "$bin/SHA256SUMS" ]; then
    [ -f "$here/build-macos.sh" ] || fail "no programs in $bin"
    case $here in "$base"/*) ;; *) fail "put the checkout into $base first" ;; esac
    must 'build' 16 sh "$here/build-macos.sh" --tests "$bin"
fi
say '== programs'
for file in $programs vectors.json; do
    grep -q "  $file\$" "$bin/SHA256SUMS" || fail "$file is missing in $bin/SHA256SUMS. Build with --tests"
done
(cd "$bin" && shasum -a 256 -c SHA256SUMS) > "$work/out" 2>&1 || { show 20; fail "the programs in $bin are damaged or from two versions"; }
clean < "$bin/VERSION.txt" | tee -a "$log"
# macOS starts no arm64 program without a signature. Ad hoc is enough.
for file in $programs; do
    codesign --verify "$bin/$file" > "$work/out" 2>&1 || { show 3; fail "$file has no valid signature"; }
    # A browser leaves this mark, scp doesn't. Gatekeeper then refuses the program.
    if xattr -p com.apple.quarantine "$bin/$file" > /dev/null 2>&1; then fail "$file came through a browser. Copy it with scp"; fi
done
say 'ok  files and signatures'

must 'GPU' 20 "$bin/moenet-gpu" probe metal 0
probe=$(grep '^{' "$work/out")
product=$(printf '%s\n' "$probe" | sed -n 's/.*"product":"\([^"]*\)".*/\1/p')
case $probe in *'"pci":"metal:0"'*) ;; *) fail 'the GPU has another name than metal:0' ;; esac
case $probe in *'"free":null'*) fail 'no figure for the free memory' ;; esac
case $probe in
    *'"matrix":["simdgroup-f32",64,128]'* | *'"matrix":["tensor-int8",64,32]'*) ;;
    *) fail 'unexpected matrix kernels' ;;
esac

# Settings of MOENET_APPLE with the engine's own path. `auto` is the default.
settings='off,direct off,matrix simd,matrix auto,matrix'
forms() {
    line=$(grep '^rust_apple' "$work/out" | tr '\n' ' ')
    say "$1: ${line:-this engine has no Apple kernels, so the setting does nothing}"
}

part_1() {
    # Without the test that runs for minutes: the screen could stand still.
    must 'driver' 20 "$bin/apple_driver" --test-threads 1
    for name in measure_pairs measure_calls measure_pauses; do
        must "driver, $name" 20 "$bin/apple_driver" --ignored --exact --nocapture "$name"
    done
    must 'driver, measure_pauses without keep-awake' 20 \
        env MOENET_GPU_KEEP_AWAKE=0 "$bin/apple_driver" --ignored --exact --nocapture measure_pauses

    must 'network program, without GPU' 20 "$bin/moenet-check"
    grep -q '^ALL PASSED' "$work/out" || fail 'network program'

    say '== 18 pinned products'
    # Other bytes than on an RTX 5090 are no failure by themselves, because
    # makers round differently. Part 2 judges the size of the errors.
    pins=$work/pins
    { tr -d ' \n' < "$bin/vectors.json"; echo; } | sed 's/},{/}\
{/g; s/"vectors":\[/&\
/' | sed -n 's/.*"family":"\([a-z]*\)","dtype":"\([a-z0-9_]*\)","rows":\([0-9]*\),"used":\([0-9]*\),"experts":\([0-9]*\),.*/\1 \2 \3 \4 \5/p' > "$pins"
    [ "$(wc -l < "$pins" | tr -d ' ')" = 18 ] || fail 'cannot read the list of products'
    while read -r family type rows used experts <&3; do
        "$bin/expert_fixture" "$family" "$type" "$rows" "$used" "$experts" "$work/$family-$type-$rows-$used-$experts" ||
            fail 'cannot write the inputs'
    done 3< "$pins"
    for setting in $settings; do
        apple=${setting%,*} path=${setting#*,} exact=0 other=0
        while read -r family type rows used experts <&3; do
            name="$family $type $rows $used $experts, $apple $path"
            rm -f "$work/product.f32"
            set -- check metal "$family" "$path" "$rows" "$used" "$experts" 5 \
                "$work/$family-$type-$rows-$used-$experts" "$work/product.f32" 0 "$type"
            if [ "$type" = mxfp4 ] && [ -d "$base/mx-reference" ]; then set -- "$@" --mx-reference "$base/mx-reference"; fi
            if attempt env "MOENET_APPLE=$apple" "$bin/moenet-gpu" "$@" && grep -q '"status":"exact"' "$work/out"; then
                exact=$((exact + 1))
            elif grep -Eq '"status":"numerical-only"|operator result differs from the pinned fork' "$work/out"; then
                other=$((other + 1))
                say "other bytes: $name, $(sed -n 's/^mx_reference,//p' "$work/out")"
                # One input on the edge between two 8-bit values gives up to 2e-4.
                sed -n 's/^mx_reference,.*max_relative_l2=//p' "$work/out" | awk '$1 > 1e-3 { exit 1 }' || fail "$name: too large an error"
            else
                show 20
                fail "$name"
            fi
        done 3< "$pins"
        forms "$apple $path"
        say "$apple $path: $exact of 18 with the same bytes, $other with other bytes"
    done
    say 'PART 1 DONE'
}

# plan FILE SHA256 FIRST END ROWS TILE PATH [INPUT]
plan() {
    tokens=$(awk -v n="$5" 'BEGIN { for (i = 0; i < n; i++) printf "%s%d", i ? "," : "", 1000 + i }')
    input=''
    [ $# -lt 8 ] || input=",\"input\":{\"file\":\"$8\",\"sha256\":\"$(shasum -a 256 "$8" | cut -c1-64)\"}"
    printf '{"family":"nano","capacity":4096,"tile":%s,"tokens":[%s],"shards":[{"file":"%s","sha256":"%s"}],"stages":[{"first":%s,"end":%s,"device":{"backend":"metal","index":0,"product":"%s","pci":"metal:0","path":"%s","budget_mib":8000}}]%s}\n' \
        "$6" "$tokens" "$1" "$2" "$3" "$4" "$product" "$7" "$input"
}
sum() {
    [ -f "$base/models/$1" ] || fail "missing models/$1"
    [ "$(shasum -a 256 "$base/models/$1" | cut -c1-64)" = "$2" ] || fail "models/$1 is damaged or another version"
    say "ok  $1"
}
# heat REPEATS: times in $work/times. The engine compares every result with the first.
heat() {
    rm -f "$work/product.f32"
    attempt "$bin/moenet-gpu" check metal nano matrix 16 10 10 "$1" "$work/input.bin" "$work/product.f32" 0 q8_0 ||
        grep -q 'operator result differs from the pinned fork' "$work/out" || return 1
    sed -n 's/^warm_ns,[0-9]*,\([0-9]*\)$/\1/p' "$work/out" > "$work/times"
}

part_2() {
    say '== model files'
    spine=1f5b1087a38a7139bd85948dc1ac61262482dc343913855effdb3635eb94f7bc
    layer1=208f26c8b842ba06abe8cd919af8b1aefe44e4c144d0059b50cbb306e8e38b5c
    layer2=9c67931f2f0dbba7fa2e2a0ccf11b4292e3933a3a13c77c373d2cd6ed30a1893
    sum spine.gguf "$spine"
    sum layer-01.gguf "$layer1"
    sum layer-02.gguf "$layer2"

    # Short batches as in an answer, long ones as in a prompt.
    for block in 3 4; do
        file=layer-0$((block - 2)).gguf
        if [ "$block" = 3 ]; then pin=$layer1; else pin=$layer2; fi
        for shape in '33 1 4' "${LONG_ROWS:-401} 16 64 128"; do
            rows=${shape%% *}
            rm -f "$work/x" "$work/y"
            must "block $block, $rows rows on the processor" 1 \
                "$bin/block_check" reference "$base/models/$file" "$block" $((block + 1)) "$rows" "$work/x" "$work/y"
            # `all` also joins the products of a mixer. `turn` turns around how
            # many launches the recurrence takes: one from 64 rows on, else
            # three, which was never measured.
            for setting in $settings all,matrix turn,matrix; do
                path=${setting#*,}
                for tile in ${shape#* }; do
                    apple=${setting%,*} kernels=${setting%,*} limit=64
                    if [ "$apple" = turn ]; then
                        # Block 3 has no recurrence.
                        [ "$block" = 4 ] || continue
                        kernels=auto apple=rnn-1 limit=1
                        [ "$tile" -lt 64 ] || apple=rnn-3 limit=0
                    fi
                    # The general kernels without matrix units are slow.
                    if [ "$path" = direct ] && [ "$tile" -lt 16 ]; then continue; fi
                    rm -f "$work/z"
                    plan "$base/models/$file" "$pin" "$block" $((block + 1)) "$rows" "$tile" "$path" "$work/x" > "$work/plan.json"
                    must "block $block, $rows rows in batches of $tile, $apple $path" 0 \
                        env "MOENET_APPLE=$kernels" "MOENET_APPLE_RECURRENCE_ROWS=$limit" \
                        "$bin/moenet-gpu" run "$work/plan.json" "$work/z"
                    forms "$apple $path"
                    # Only the first pass: the second repeats each batch's last rows.
                    sed -n 's/^segment_ns,0,[0-9]*,\([0-9]*\)$/\1/p' "$work/out" | awk '{ printf "%.2f\n", $1 / 1e6 }' > "$work/times"
                    say "ms per batch: $(tr '\n' ' ' < "$work/times")"
                    # The last batch is short and the first one warms up.
                    ms=$(awk '{ t[NR] = $1 } END { n = NR > 1 ? NR - 1 : NR; for (i = n > 1 ? 2 : 1; i <= n; i++) print t[i] }' "$work/times" |
                        sort -n | awk '{ t[NR] = $1 } END { print t[int((NR + 1) / 2)] }')
                    printf '%-5s %-7s %5s %5s %10s\n' "$apple" "$path" "$block" "$tile" "$ms" >> "$work/table"
                    must 'compared with the processor' 1 "$bin/block_check" judge "$work/x" "$work/y" "$work/z"
                    # The limits miss some errors, so the settings of one GPU
                    # also have to give the same bytes.
                    [ "$path" = matrix ] || continue
                    if [ "$apple" = off ]; then
                        mv "$work/z" "$work/same-$tile"
                    else
                        cmp "$work/same-$tile" "$work/z" > "$work/out" 2>&1 || { show 1; fail "$apple gives other bytes than off"; }
                        say 'ok  the same bytes as with off'
                    fi
                done
            done
        done
    done
    rm -f "$work/x" "$work/y" "$work/z" "$work"/same-*

    # The controller's own test, as before a Mac joins a coordinator.
    cat > "$work/offer.json" << OFFER
{"engine":{"file":"$bin/moenet-gpu","sha256":"$(shasum -a 256 "$bin/moenet-gpu" | cut -c1-64)"},
 "model":{"file":"$base/models/layer-01.gguf","sha256":"$layer1"},
 "device":{"backend":"metal","index":0,"product":"$product","pci":"metal:0","budget_mib":8000},
 "capacity":4096,"available_mib":1024,"states_mib":256,"chats_mib":256}
OFFER
    must 'self-test of the GPU before its first use' 10 "$bin/moenet-net" selftest --state "$work/state" --offer "$work/offer.json"

    plan "$base/models/spine.gguf" "$spine" 0 3 "${STOP_ROWS:-4096}" 64 auto > "$work/stop.json"
    must 'stop the engine while the GPU works' 10 "$bin/moenet-check" card "$bin/moenet-gpu" "$work/stop.json" 5

    say '== speed while the Mac gets warm'
    state
    "$bin/expert_fixture" nano q8_0 16 10 10 "$work/input.bin" || fail 'cannot write the input'
    seconds=${HEAT_SECONDS:-600}
    # The engine prints the times only if the bytes are the pinned ones.
    heat 200 || { show 20; fail 'repeated products'; }
    if [ -s "$work/times" ]; then
        began=$(date +%s)
        repeats=$(sort -n "$work/times" | awk '{ t[NR] = $1 } END { n = int(30e9 / t[int((NR + 1) / 2)]); if (n > 100000) n = 100000; if (n < 200) n = 200; print n }')
        while [ $(($(date +%s) - began)) -lt "$seconds" ]; do
            heat "$repeats" || { show 20; fail 'repeated products'; }
            say "after $(($(date +%s) - began)) s: $(sort -n "$work/times" | awk '{ t[NR] = $1 } END { printf "%d products, middle %.3f ms, slowest tenth from %.3f ms", NR, t[int((NR + 1) / 2)] / 1e6, t[int(NR * 0.9)] / 1e6 }')"
        done
    else
        say 'skipped, because this product has other bytes here'
    fi
    state
    say "$(pmset -g therm | tr '\n' ' ')"
    say '== middle time of a batch'
    { printf '%-5s %-7s %5s %5s %10s\n' apple path block rows ms; cat "$work/table"; } | tee -a "$log"
    say 'PART 2 DONE'
}

[ "$part" = 2 ] || part_1
[ "$part" = 1 ] || part_2
say 'ALL STEPS DONE'
say "Please send $log"
