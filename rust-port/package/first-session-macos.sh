#!/bin/sh
# The first session on a Mac: builds the programs, then tests the GPU and the
# network program. Stops at the first failure. Everything stays in one folder,
# nothing is installed and no setting is changed.
#
#   ~/moenet-test/moenet          this checkout
#   ~/moenet-test/models          spine.gguf, layer-01.gguf and layer-02.gguf of Nano mxfp4-q8 (6.8 GB)
#   ~/moenet-test/mx-reference    optional: results of an RTX 5090, for the size of a difference
#
#   sh ~/moenet-test/moenet/rust-port/package/first-session-macos.sh
#
# It takes a bit more than an hour and needs 16 GB of free memory and 15 GB of disk.
# Connect mains power, leave the lid open and close large programs. Ctrl-C
# stops it in order. The log is ~/moenet-test/first-session.log, without
# names, addresses or serial numbers.
#   HEAT_SECONDS   length of the last test, default 600
set -eu
umask 077
# shellcheck disable=SC2046 # one name per line
unset $(env | sed -n 's/^\(MOENET_[A-Za-z0-9_]*\)=.*/\1/p')
base=$HOME/moenet-test
here=$(cd -- "$(dirname -- "$0")" && pwd)
port=$(cd -- "$here/.." && pwd)
bin=$base/bin
log=$base/first-session.log
work=$base/work
case $port in "$base"/*) ;; *) echo "Put the checkout into $base first" >&2; exit 1 ;; esac
rm -rf "$work"
mkdir -p "$work"
: > "$log"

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
# must NAME LINES PROGRAM ARGS: with the last LINES of its output in the log.
must() {
    name=$1 lines=$2
    shift 2
    say "== $name"
    if attempt "$@"; then
        tail -n "$lines" "$work/out" | clean | tee -a "$log"
    else
        tail -n 40 "$work/out" | clean | tee -a "$log"
        fail "$name"
    fi
}
state() { say "time $(date -u +%H:%M:%S) UTC, $(pmset -g batt | head -n 1), $(memory_pressure -Q 2>/dev/null | tail -n 1)"; }

say "macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) >> 30)) GiB"
state
pmset -g batt | head -n 1 | grep -q 'AC Power' || fail 'connect mains power first'
caffeinate -i -w $$ &
awake=$!

say '== model files'
sum() {
    [ -f "$base/models/$1" ] || fail "missing models/$1"
    [ "$(shasum -a 256 "$base/models/$1" | cut -c1-64)" = "$2" ] || fail "models/$1 is damaged or another version"
    say "ok  $1"
}
spine=1f5b1087a38a7139bd85948dc1ac61262482dc343913855effdb3635eb94f7bc
layer1=208f26c8b842ba06abe8cd919af8b1aefe44e4c144d0059b50cbb306e8e38b5c
layer2=9c67931f2f0dbba7fa2e2a0ccf11b4292e3933a3a13c77c373d2cd6ed30a1893
sum spine.gguf "$spine"
sum layer-01.gguf "$layer1"
sum layer-02.gguf "$layer2"

must 'build' 12 sh "$here/build-macos.sh" "$bin"
target=$port/../.cache/macos-build
must 'build the test programs' 1 cargo +1.97.1 build --release --locked --target aarch64-apple-darwin \
    --target-dir "$target" --manifest-path "$port/Cargo.toml" --example block_check --example expert_fixture
tools=$target/aarch64-apple-darwin/release/examples

must 'GPU' 20 "$bin/moenet-gpu" probe metal 0
probe=$(grep '^{' "$work/out")
product=$(printf '%s\n' "$probe" | sed -n 's/.*"product":"\([^"]*\)".*/\1/p')
case $probe in *'"pci":"metal:0"'*) ;; *) fail 'the GPU has another name than metal:0' ;; esac
case $probe in *'"free":null'*) fail 'no figure for the free memory' ;; esac
case $probe in
    *'"matrix":["simdgroup-f32",64,128]'* | *'"matrix":["tensor-int8",64,32]'*) ;;
    *) fail 'unexpected matrix kernels' ;;
esac

must 'network program, without GPU' 20 "$bin/moenet-check"
grep -q '^ALL PASSED' "$work/out" || fail 'network program'

say '== 18 pinned products, with both kinds of kernels'
# Other bytes than on an RTX 5090 are no failure by themselves, because makers
# round differently. The block test below judges the size of the errors.
pins=$work/pins
{ tr -d ' \n' < "$port/tests/native/vectors.json"; echo; } | sed 's/},{/}\
{/g; s/"vectors":\[/&\
/' | sed -n 's/.*"family":"\([a-z]*\)","dtype":"\([a-z0-9_]*\)","rows":\([0-9]*\),"used":\([0-9]*\),"experts":\([0-9]*\),.*/\1 \2 \3 \4 \5/p' > "$pins"
[ "$(wc -l < "$pins" | tr -d ' ')" = 18 ] || fail 'cannot read the list of products'
exact=0 other=0
while read -r family type rows used experts <&3; do
    input=$work/input.bin
    rm -f "$input"
    "$tools/expert_fixture" "$family" "$type" "$rows" "$used" "$experts" "$input" || fail 'cannot write the input'
    for path in direct matrix; do
        name="$family $type $rows $used $experts $path"
        rm -f "$work/product.f32"
        set -- check metal "$family" "$path" "$rows" "$used" "$experts" 5 "$input" "$work/product.f32" 0 "$type"
        if [ "$type" = mxfp4 ] && [ -d "$base/mx-reference" ]; then set -- "$@" --mx-reference "$base/mx-reference"; fi
        if attempt "$bin/moenet-gpu" "$@" && grep -q '"status":"exact"' "$work/out"; then
            exact=$((exact + 1))
        elif grep -Eq '"status":"numerical-only"|operator result differs from the pinned fork' "$work/out"; then
            other=$((other + 1))
            say "other bytes: $name, $(sed -n 's/^mx_reference,//p' "$work/out")"
            # One input on the edge between two 8-bit values gives up to 2e-4.
            sed -n 's/^mx_reference,.*max_relative_l2=//p' "$work/out" | awk '$1 > 1e-3 { exit 1 }' || fail "$name: too large an error"
        else
            tail -n 20 "$work/out" | clean | tee -a "$log"
            fail "$name"
        fi
    done
done 3< "$pins"
rm -f "$work/input.bin" "$work/product.f32"
say "$exact of 36 with the same bytes, $other with other bytes"

# plan FILE SHA256 FIRST END ROWS TILE PATH [INPUT]
plan() {
    tokens=$(awk -v n="$5" 'BEGIN { for (i = 0; i < n; i++) printf "%s%d", i ? "," : "", 1000 + i }')
    input=''
    [ $# -lt 8 ] || input=",\"input\":{\"file\":\"$8\",\"sha256\":\"$(shasum -a 256 "$8" | cut -c1-64)\"}"
    printf '{"family":"nano","capacity":4096,"tile":%s,"tokens":[%s],"shards":[{"file":"%s","sha256":"%s"}],"stages":[{"first":%s,"end":%s,"device":{"backend":"metal","index":0,"product":"%s","pci":"metal:0","path":"%s","budget_mib":8000}}]%s}\n' \
        "$6" "$tokens" "$1" "$2" "$3" "$4" "$product" "$7" "$input"
}
# Batches of 16 and 1 rows, then of 128 and 17.
for block in 3 4; do
    file=layer-0$((block - 2)).gguf
    if [ "$block" = 3 ]; then pin=$layer1; else pin=$layer2; fi
    for shape in '17 16' '145 128'; do
        rows=${shape% *} tile=${shape#* }
        rm -f "$work/x" "$work/y"
        must "block $block, $rows rows on the processor" 1 "$tools/block_check" reference "$base/models/$file" "$block" $((block + 1)) "$rows" "$work/x" "$work/y"
        for path in matrix direct; do
            rm -f "$work/z"
            plan "$base/models/$file" "$pin" "$block" $((block + 1)) "$rows" "$tile" "$path" "$work/x" > "$work/plan.json"
            must "block $block, $rows rows in batches of $tile, $path" 0 "$bin/moenet-gpu" run "$work/plan.json" "$work/z"
            # The second pass takes back each batch's last rows and repeats them.
            sed -n 's/^segment_ns,0,\([0-9]*\),\([0-9]*\)$/\1 \2/p' "$work/out" |
                awk '{ printf "batch at row %d: %.1f ms\n", $1, $2 / 1e6 }' | tee -a "$log"
            must 'compared with the processor' 1 "$tools/block_check" judge "$work/x" "$work/y" "$work/z"
        done
    done
done
rm -f "$work/y" "$work/z"

say '== which kernels are faster'
# Middle times of whole batches. "one by one" has the general kernels, "joined"
# one launch for a mixer's products. The recurrence takes one launch from 64
# rows on, which is a guess: the last two columns have it always and never.
say 'block, rows: one by one, default, joined, recurrence in one launch, in three (ms)'
# speed FILE KERNELS ROWS: appends the times of the whole batches to $work/FILE.
speed() {
    attempt env "MOENET_APPLE=$2" "MOENET_APPLE_RECURRENCE_ROWS=$3" "$bin/moenet-gpu" run "$work/plan.json" "$work/z" ||
        { tail -n 20 "$work/out" | clean | tee -a "$log"; fail 'kernels compared'; }
    rm -f "$work/z"
    sed -n 's/^segment_ns,[01],[0-9]*,\([0-9]*\)$/\1/p' "$work/out" >> "$work/$1"
    sed -n 's/^pass_sha256,0,//p' "$work/out" >> "$work/sums"
}
for block in 3 4; do
    file=layer-0$((block - 2)).gguf
    if [ "$block" = 3 ]; then pin=$layer1; else pin=$layer2; fi
    for tile in 1 4 16 64 128; do
        rows=$((tile * 8))
        [ "$rows" -le 128 ] || rows=128
        # A row of activations has 36,864 bytes. Fewer rows are a prefix.
        head -c $((rows * 36864)) "$work/x" > "$work/part"
        plan "$base/models/$file" "$pin" "$block" $((block + 1)) "$rows" "$tile" matrix "$work/part" > "$work/plan.json"
        rm -f "$work"/t? "$work/sums"
        for round in 1 2 3; do
            speed t1 off 64
            speed t2 auto 64
            speed t3 all 64
            speed t4 auto 1
            speed t5 auto 0
        done
        [ "$(sort -u "$work/sums" | wc -l | tr -d ' ')" = 1 ] || say "block $block, $tile rows: the kernels give different bytes"
        line=''
        for t in 1 2 3 4 5; do
            line="$line $(sort -n "$work/t$t" | awk '{ t[NR] = $1 } END { printf "%.2f", t[int((NR + 1) / 2)] / 1e6 }')"
        done
        say "$block, $tile:$line"
    done
done
rm -f "$work/x" "$work/part"

# The controller's own test, as before a Mac joins a coordinator.
cat > "$work/offer.json" << OFFER
{"engine":{"file":"$bin/moenet-gpu","sha256":"$(shasum -a 256 "$bin/moenet-gpu" | cut -c1-64)"},
 "model":{"file":"$base/models/layer-01.gguf","sha256":"$layer1"},
 "device":{"backend":"metal","index":0,"product":"$product","pci":"metal:0","budget_mib":8000},
 "capacity":4096,"available_mib":1024,"states_mib":256,"chats_mib":256}
OFFER
must 'self-test of the GPU before its first use' 10 "$bin/moenet-net" selftest --state "$work/state" --offer "$work/offer.json"

plan "$base/models/spine.gguf" "$spine" 0 3 4096 64 auto > "$work/stop.json"
must 'stop the engine while the GPU works' 10 "$bin/moenet-check" card "$bin/moenet-gpu" "$work/stop.json" 5

say '== speed while the Mac gets warm'
state
"$tools/expert_fixture" nano mxfp4 16 10 10 "$work/input.bin"
seconds=${HEAT_SECONDS:-600}
# heat REPEATS: times in $work/times. The engine compares every result with the first.
heat() {
    rm -f "$work/product.f32"
    attempt "$bin/moenet-gpu" check metal nano matrix 16 10 10 "$1" "$work/input.bin" "$work/product.f32" 0 mxfp4 ||
        grep -q 'operator result differs from the pinned fork' "$work/out" || return 1
    sed -n 's/^warm_ns,[0-9]*,\([0-9]*\)$/\1/p' "$work/out" > "$work/times"
}
# One product after the other for the whole time. The engine prints the times
# only if the bytes are the pinned ones.
heat 200 || { tail -n 20 "$work/out" | clean | tee -a "$log"; fail 'repeated products'; }
if [ -s "$work/times" ]; then
    began=$(date +%s) round=0
    repeats=$(sort -n "$work/times" | awk '{ t[NR] = $1 } END { n = int(30e9 / t[int((NR + 1) / 2)]); if (n > 100000) n = 100000; if (n < 200) n = 200; print n }')
    while [ $(($(date +%s) - began)) -lt "$seconds" ]; do
        heat "$repeats" || { tail -n 20 "$work/out" | clean | tee -a "$log"; fail 'repeated products'; }
        round=$((round + 1))
        say "after $(($(date +%s) - began)) s: $(sort -n "$work/times" | awk '{ t[NR] = $1 } END { printf "%d products, middle %.3f ms, slowest tenth from %.3f ms", NR, t[int((NR + 1) / 2)] / 1e6, t[int(NR * 0.9)] / 1e6 }')"
    done
else
    say 'skipped, because this product has other bytes here'
fi
state
say "$(pmset -g therm | tr '\n' ' ')"
say 'ALL STEPS DONE'
say "Please send $log"
