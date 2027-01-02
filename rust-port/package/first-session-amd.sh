#!/bin/sh
# The first session on an AMD card without matrix units, such as an Instinct
# MI50 (gfx906). Stops at the first failure. Everything stays in one folder,
# nothing is installed and no setting of the card is changed.
#
#   first-session-amd.sh BIN BASE [1|2|3|4]
#
#   BIN            folder with moenet-gpu, moenet-check and block_check,
#                  built for this card with the feature `qualification`
#   BASE/models    for part 2: spine.gguf (3.1 GB), for part 3: segment-0.gguf
#                  (12.8 GB), both of Nano mxfp4-q8. For part 4: Mistral's Nano
#                  as one file, NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (53.4 GB)
#
# Part 1 needs no model: known answers, the card's memory, times by row count.
# Part 2 compares blocks without routed experts with the processor, part 3
# routed blocks, alone, seven together and with paged experts. Part 4 writes
# a short answer with the whole model on one card. Without a number, 1 runs.
#
# The log is BASE/first-session.log, without names, addresses, paths or serial
# numbers. Ctrl-C stops in order. Never use kill -9 while the card computes.
#   ROCR_VISIBLE_DEVICES   the card, if there are several: GPU- and its unique_id in
#                 /sys/class/drm/renderD*/device. AMD's runtime opens all others, too
#   DEVICE        or the number of the HIP device, default 0
#   MAX_C         stops between two steps above this junction or memory temperature, default 90
#   SLOTS         experts per layer on the card when the others wait in system
#                 memory. By default part 3 takes what fits, at most 250, and
#                 in part 4 the program decides
#   BUDGET_MIB    use no more of the card, to test a larger one like a smaller one
#   LONG_ROWS     rows of the longer block tests, default 401
#   STOP_ROWS     rows of the run that is stopped, default 4096
#   STORE         page-locked memory for paged experts in MiB, default auto, 0 for none
set -eu
umask 077
# shellcheck disable=SC2046 # one name per line
unset $(env | sed -n 's/^\(MOENET_[A-Za-z0-9_]*\)=.*/\1/p')
export HSA_USE_SVM=0 HSA_USERPTR_FOR_PAGED_MEM=0
[ $# -ge 2 ] || { echo "Usage: $0 BIN BASE [1|2|3|4]" >&2; exit 2; }
bin=$(cd -- "$1" && pwd) base=$(cd -- "$2" && pwd) part=${3:-1}
case $part in 1 | 2 | 3 | 4) ;; *) echo "Usage: $0 BIN BASE [1|2|3|4]" >&2; exit 2 ;; esac
long=${LONG_ROWS:-401}
device=${DEVICE:-0} most=${MAX_C:-90} slots=${SLOTS:-} store=${STORE:-auto}
log=$base/first-session.log
work=$base/first-session-work
mark=$work/made-by-first-session-amd
if [ -e "$work" ]; then
    [ -f "$mark" ] || { echo "$work contains something else. Move it away first" >&2; exit 1; }
    rm -rf "$work"
fi
mkdir "$work"
: > "$mark"
[ "$part" != 1 ] || : > "$log"

host=$(uname -n)
clean() { sed -e "s|$base|BASE|g" -e "s|$bin|BIN|g" -e "s|${HOME:-/nowhere}|~|g" -e "s|$host|HOST|g"; }
say() { printf '%s\n' "$*" | clean | tee -a "$log"; }
fail() { say "STOPPED: $*"; exit 1; }
child=''
# The card finishes its batch first. Nothing is killed.
interrupted() {
    trap '' INT TERM
    [ -z "$child" ] || { kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; }
    fail 'you interrupted it'
}
trap interrupted INT TERM
trap 'rm -rf "$work"' EXIT
# attempt PROGRAM ARGS: its output goes to $work/out, its status is returned.
attempt() {
    "$@" > "$work/out" 2>&1 < /dev/null &
    child=$!
    status=0
    wait "$child" || status=$?
    child=''
    return "$status"
}
show() { tail -n "$1" "$work/out" | cut -c1-600 | clean | tee -a "$log"; }
# must NAME LINES PROGRAM ARGS: with the last LINES of its output in the log.
must() {
    name=$1 lines=$2
    shift 2
    say "== $name"
    attempt "$@" || { show 40; fail "$name"; }
    show "$lines"
}
hash() { sha256sum "$1" | cut -c1-64; }

# AMD's runtime has to open every card that the kernel lists for this process,
# and only then chooses. Docker hides the others, rootless Podman can't.
listed=0 usable=0 wanted=''
id=${ROCR_VISIBLE_DEVICES:-}
for node in /sys/class/kfd/kfd/topology/nodes/*; do
    gpu=$(cat "$node/gpu_id" 2>/dev/null) || continue
    [ "${gpu:-0}" != 0 ] || continue
    listed=$((listed + 1))
    minor=$(sed -n 's/^drm_render_minor //p' "$node/properties")
    [ ! -r "/dev/dri/renderD$minor" ] || [ ! -w "/dev/dri/renderD$minor" ] || usable=$((usable + 1))
    dev=/sys/class/drm/renderD$minor/device
    [ "$id" != "GPU-$(cat "$dev/unique_id" 2>/dev/null)" ] || wanted=$(basename "$(readlink -f "$dev")")
done
[ "$usable" = "$listed" ] || fail "AMD's runtime sees $listed AMD cards but may open only $usable. Pass the render nodes of all AMD cards into the container, with a group that may open them, and choose the card with ROCR_VISIBLE_DEVICES"
case $id in
GPU-*) [ -n "$wanted" ] || [ "$listed" = 0 ] || fail 'ROCR_VISIBLE_DEVICES names none of the AMD cards here, or more than one' ;;
'') [ "$listed" -le 1 ] || [ -n "${DEVICE:-}${HIP_VISIBLE_DEVICES:-}" ] ||
    fail "$listed AMD cards are visible. Choose one with ROCR_VISIBLE_DEVICES" ;;
esac

must 'card' 3 "$bin/moenet-gpu" probe hip "$device"
probe=$(grep '^{' "$work/out")
field() { printf '%s\n' "$probe" | sed -n "s/.*\"$1\":\"\([^\"]*\)\".*/\1/p"; }
product=$(field product) pci=$(field pci)
[ -z "$wanted" ] || [ "$wanted" = "$pci" ] || fail 'the opened card is not the one that ROCR_VISIBLE_DEVICES names'
case $probe in *'"matrix":null'*) ;; *) fail 'this card has matrix units, the script is for cards without' ;; esac
free=$(printf '%s\n' "$probe" | sed -n 's/.*"free":\([0-9]*\).*/\1/p')
[ -n "$free" ] || fail 'no figure for the free memory'
# The engine keeps 2 GiB free beside its budget.
budget=$(((free >> 20) - 2100))
[ "${BUDGET_MIB:-$budget}" -ge "$budget" ] || budget=$BUDGET_MIB
# Whole Nano takes 89.25 MiB per slot of all layers. The rest is 6.4 GiB
# for a prompt that goes through layer by layer, less otherwise. On a card of
# 16 GB, 182 MiB beside that were too few for AMD's runtime: leave 1 GiB.
if [ -z "$slots" ]; then
    slots=$(((budget - 7450) / 90))
    [ "$slots" -le 250 ] || slots=250
    [ "$slots" -ge 16 ] || slots=16
fi
[ "$budget" -ge 6000 ] || fail 'less than 8 GiB of the card are free. Close other programs on it'
card=/sys/bus/pci/devices/$pci
# The slowest link between the card and the processor. The card itself can
# report the link to the switch on its own board instead of the slot.
slowest() {
    at=$(readlink -f "$card") || return 0
    while [ -r "$at/current_link_speed" ]; do
        echo "$(cat "$at/current_link_speed") x$(cat "$at/current_link_width")"
        at=${at%/*}
    done | awk '{ w = $NF; sub(/x/, "", w); v = $1 * w } NR == 1 || v < least { least = v; line = $0 } END { if (NR) print "slowest link " line }'
}
state() {
    link=$(slowest)
    line="time $(date -u +%H:%M:%S) UTC"
    for t in "$card"/hwmon/hwmon*/temp[123]_input; do
        [ -r "$t" ] || continue
        c=$(($(cat "$t") / 1000))
        line="$line, $(cat "${t%_input}_label" 2>/dev/null || echo card) $c C"
        case $t in *temp1_input) ;; *) [ "$c" -le "$most" ] || { say "$line"; fail "hotter than $most C. Check the cooling"; } ;; esac
    done
    [ -z "$link" ] || line="$line, $link"
    f=$card/ras/umc_err_count
    [ ! -r "$f" ] || line="$line, memory errors $(tr '\n' ' ' < "$f")"
    say "$line"
}
state

# keep STORE: the plan's words for the page-locked store
keep() {
    case $1 in
    0) ;;
    auto) printf ',"expert_store_mib":"auto"' ;;
    *) printf ',"expert_store_mib":%s' "$1" ;;
    esac
}
# plan FILE SHA256 FIRST END ROWS TILE INPUT [SLOTS]
plan() {
    tokens=$(awk -v n="$5" 'BEGIN { for (i = 0; i < n; i++) printf "%s%d", i ? "," : "", 1000 + i }')
    paged=''
    [ $# -lt 8 ] || paged=",\"expert_slots\":$8$(keep "$store")"
    printf '{"family":"nano","capacity":4096,"tile":%s,"tokens":[%s],"shards":[{"file":"%s","sha256":"%s"}],"stages":[{"first":%s,"end":%s,"device":{"backend":"hip","index":%s,"product":"%s","pci":"%s","path":"direct","budget_mib":%s}%s}],"input":{"file":"%s","sha256":"%s"}}\n' \
        "$6" "$tokens" "$1" "$2" "$3" "$4" "$device" "$product" "$pci" "$budget" "$paged" "$7" "$(hash "$7")"
}
model() {
    file=$base/models/$1
    [ -f "$file" ] || fail "missing models/$1"
    say "checking models/$1"
    [ "$(hash "$file")" = "$2" ] || fail "models/$1 is damaged or another version"
    pin=$2
}
# middle: milliseconds per batch, without the first and the last batch.
middle() {
    sed -n 's/^segment_ns,0,[0-9]*,\([0-9]*\)$/\1/p' "$work/out" |
        awk '{ t[NR] = $1 / 1e6 } END { n = NR > 1 ? NR - 1 : NR; for (i = n > 1 ? 2 : 1; i <= n; i++) print t[i] }' |
        sort -n | awk '{ t[NR] = $1 } END { printf "%.2f", t[int((NR + 1) / 2)] }'
}
# blocks NAME FIRST END ROWS TILE KERNELS [SLOTS]: the result in $work/z
blocks() {
    what="$1, $4 rows in batches of $5, kernels $6"
    plan "$file" "$pin" "$2" "$3" "$4" "$5" "$work/x" ${7:+"$7"} > "$work/plan.json"
    rm -f "$work/z"
    attempt env "MOENET_DOT=$6" "$bin/moenet-gpu" run "$work/plan.json" "$work/z" || { show 30; fail "$what"; }
    say "$what: $(middle) ms per batch, result $(hash "$work/z" | cut -c1-16)"
}
# Both kernel sets against the processor, and the same bytes from both.
compare() {
    rm -f "$work/x" "$work/y"
    attempt "$bin/block_check" reference "$file" "$1" "$2" "$3" "$work/x" "$work/y" || { show 10; fail 'the processor'"'"'s result'; }
    for tile in $4; do
        for kernels in off all; do
            # The general kernels read all weights again for every row.
            [ "$kernels" = all ] || [ "$tile" -le 64 ] || continue
            blocks "blocks $1 to $(($2 - 1))" "$1" "$2" "$3" "$tile" "$kernels"
            attempt "$bin/block_check" judge "$work/x" "$work/y" "$work/z" || { show 3; fail 'differs from the processor'; }
            show 1
            if [ "$kernels" = off ]; then
                mv "$work/z" "$work/general"
            elif [ "$tile" -le 64 ]; then
                cmp "$work/general" "$work/z" > /dev/null || fail 'the two sets of kernels give different bytes'
            fi
        done
        state
    done
}

part_1() {
    must 'network program, without the card' 2 "$bin/moenet-check"
    must 'known answers, memory and times' 40 "$bin/moenet-gpu" dots "$device" speed
    grep -q '^ALL PASSED' "$work/out" || fail 'known answers'
}
part_2() {
    model spine.gguf 1f5b1087a38a7139bd85948dc1ac61262482dc343913855effdb3635eb94f7bc
    compare 1 3 33 '1 4'
    compare 1 3 "$long" '16 64 256'
    # Stops in the middle of the work have to end in order, too.
    plan "$file" "$pin" 0 3 "${STOP_ROWS:-4096}" 64 "$work/x" | sed 's/,"input":.*/}/' > "$work/stop.json"
    must 'stop the engine while the card works' 10 "$bin/moenet-check" card "$bin/moenet-gpu" "$work/stop.json" 5
}
part_3() {
    model segment-0.gguf 485210d53cf21062fd256421896885d0f191f7172bea26a400b37b3336dac5fe
    for block in 3 4; do
        compare "$block" $((block + 1)) 33 '1 4'
        compare "$block" $((block + 1)) "$long" '16 64 256'
    done
    say '== seven routed layers together'
    if [ "$budget" -ge 12600 ]; then
        for tile in 1 4 16 256; do
            for turn in first second; do
                blocks "$turn start, blocks 3 to 11" 3 12 "$long" "$tile" all
                [ "$turn" = second ] || mv "$work/z" "$work/first"
            done
            cmp "$work/first" "$work/z" > /dev/null || fail 'the same program gave two different results'
            state
        done
    else
        say "skipped, $budget MiB are too few"
    fi
    say '== paged experts, from the file and from page-locked memory'
    kept=$store
    for tile in 1 16 256; do
        blocks 'blocks 3 and 4, all on the card' 3 5 "$long" "$tile" all
        mv "$work/z" "$work/first"
        for store in 0 $kept; do
            blocks "blocks 3 and 4, $slots experts per layer on the card, store $store" 3 5 "$long" "$tile" all "$slots"
            cmp "$work/first" "$work/z" > /dev/null || fail 'paged experts give different bytes'
            grep '^expert' "$work/out" | cut -c1-300 | clean | tee -a "$log"
        done
        state
    done
}
# ask NAME PROMPT CAP [SLOTS [ROWS]]: without SLOTS, the program decides how to
# page the experts. With ROWS, that many go through a layer at a time.
# an answer of the whole model, its report in $work/answer
ask() {
    paged=
    [ $# -lt 4 ] || paged=",\"expert_slots\":$4$(keep "$store")${5:+,\"pass_rows\":$5}"
    printf '{"plan":{"family":"nano","capacity":4096,"tile":64,"tokens":[],"logits":true,"shards":[{"file":"%s","sha256":"%s"}],"stages":[{"first":0,"end":40,"device":{"backend":"hip","index":%s,"product":"%s","pci":"%s","path":"direct","budget_mib":%s}%s}]},%s,"cap":%s,"return_completion":true}\n' \
        "$file" "$pin" "$device" "$product" "$pci" "$budget" "$paged" "$2" "$3" > "$work/plan.json"
    rm -f "$work/answer"
    say "== whole Nano, $1"
    attempt "$bin/moenet-gpu" generate "$work/plan.json" "$work/answer" || { show 40; fail "whole Nano, $1"; }
    grep -E '^(experts_paged|stage_memory)' "$work/out" | clean | tee -a "$log"
    grep -E '^(expert_cache|expert_source|expert_store)' "$work/out" | tail -n 3 | cut -c1-300 | clean | tee -a "$log"
    for key in prompt_tokens generated prefill_ms decode_ns token_sha256 text; do
        say "$key $(tr -d '\n' < "$work/answer" | sed -n "s/.*\"$key\": *\(\"[^\"]*\"\|[0-9]*\).*/\1/p")"
    done
    state
}
tokens() { tr -d ' \n' < "$work/answer" | sed -n 's/.*"token_sha256":"\([0-9a-f]*\)".*/\1/p'; }
same() { { [ -n "$1" ] && [ "$1" = "$(tokens)" ]; } || fail "$2"; }
part_4() {
    # 44.6 GiB of experts and 8 GiB that stay free.
    room=$(awk '$1 == "MemAvailable:" { print int($2 / 1048576) }' /proc/meminfo)
    [ "$room" -ge 53 ] || fail "part 4 needs 53 GiB of available system memory, this PC has $room"
    model NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347
    numbers='"prompt":"Here are the numbers from 1 to 40: 1, 2, 3, 4, 5, 6, 7, 8, 9,"'
    text="\"prompt_ids\":[$(awk 'BEGIN { for (i = 0; i < 1000; i++) printf "%s%d", i ? "," : "", 1000 + i }')]"
    # Any setting of the experts turns the automatic choice off.
    own= rows=
    if [ -n "${SLOTS:-}${STORE:-}" ]; then own=$slots rows=2048; fi
    ask 'numbers, first start' "$numbers" 64 $own
    a=$(tokens)
    ask 'numbers, second start' "$numbers" 64 $own
    same "$a" 'two starts gave different tokens'
    ask '1,000 tokens, layer by layer' "$text" 16 $own $rows
    a=$(tokens)
    [ -n "$own" ] || own=$(sed -n 's/^experts_paged,automatic,slots,\([0-9]*\),.*/\1/p' "$work/out")
    ask '1,000 tokens, batch by batch' "$text" 16 "${own:-$slots}"
    same "$a" 'layer by layer gave different tokens'
}
"part_$part"
state
say "PART $part DONE"
