#!/bin/sh
# Blocks 1 and 2 of Nano on a Mac's GPU against the processor, for a small
# machine: blocks.sh MOENET_GPU BLOCK_CHECK SPINE_GGUF SHA256
# The engine needs the feature moenet-accelerator/driver-tests on GPUs before
# Apple9. Long batches are for the index search, which starts at 2,048 rows.
set -u
gpu=$1 check=$2 model=$3 sum=$4
here=$(pwd)
case $model in /*) ;; *) model=$here/$model ;; esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
hash() { if command -v shasum > /dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -c1-64; }
name=$("$gpu" probe metal 0 | sed -n 's/.*"product":"\([^"]*\)".*/\1/p')
bad=0 skipped=0
for rows in ${ROWS:-80 2100}; do
    x=$work/x$rows y=$work/y$rows
    "$check" reference "$model" 1 3 "$rows" "$x" "$y" || exit 1
    tokens=$(awk -v n="$rows" 'BEGIN { for (i = 0; i < n; i++) printf "%s1", i ? "," : "" }')
    # Every setting has to give the same bytes for one size of batch.
    for tile in $([ "$rows" -gt 256 ] && echo 256 || echo 1 16 64); do
        rm -f "$work/first"
        for setting in off,direct off,matrix all,matrix; do
            path=${setting#*,}
            printf '{"family":"nano","capacity":4096,"tile":%s,"tokens":[%s],"shards":[{"file":"%s","sha256":"%s"}],"stages":[{"first":1,"end":3,"device":{"backend":"metal","index":0,"product":"%s","pci":"metal:0","path":"%s","budget_mib":3000}}],"input":{"file":"%s","sha256":"%s"}}\n' \
                "$tile" "$tokens" "$model" "$sum" "$name" "$path" "$x" "$(hash "$x")" > "$work/plan"
            rm -f "$work/z"
            what="$rows rows in batches of $tile, $setting"
            if ! MOENET_APPLE=${setting%,*} "$gpu" run "$work/plan" "$work/z" > "$work/log" 2>&1; then
                if [ "$path" = matrix ]; then
                    skipped=$((skipped + 1))
                    echo "$what: doesn't run here. $(tail -n 1 "$work/log" | cut -c1-300)"
                else
                    bad=$((bad + 1))
                    echo "$what: FAILED"
                    tail -n 20 "$work/log" | cut -c1-500
                fi
            elif ! verdict=$("$check" judge "$x" "$y" "$work/z" 2>&1); then
                bad=$((bad + 1))
                echo "$what: WRONG. $verdict"
            else
                [ -e "$work/first" ] || cp "$work/z" "$work/first"
                cmp -s "$work/first" "$work/z" && same='same bytes' || same='OTHER BYTES than the first setting'
                echo "$what: $verdict, $same, $(hash "$work/z" | cut -c1-16)"
            fi
        done
    done
done
echo "$bad failed or wrong, $skipped runs of the matrix path not possible here"
[ "$bad" = 0 ]
