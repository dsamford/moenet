#!/usr/bin/env bash
# WSL workers 1 and 3 have identical payloads in both layouts.
# Keep one copy of each in a temporary RAM filesystem. No VHDX expansion.
set -eu
if [[ ${1:-} == --release ]]; then
    # Remove only the staged filenames. Never follow links or remove
    # another directory if given the wrong variable.
    work=$2
    [[ "$work" =~ ^/dev/shm/moenet-paired\.[a-zA-Z0-9]{8}$ ]]
    [[ "$(realpath -- "$work")" == "$work" && -O "$work" ]]
    for layout in chain4 compact4; do
        dir="$work/$layout"
        [[ -d "$dir" && ! -L "$dir" && -O "$dir" ]]
        for name in segment-1.gguf segment-3.gguf manifest.json MISTRAL-LICENSE.md; do
            if [[ -f "$dir/$name" && ! -L "$dir/$name" ]]; then unlink "$dir/$name"; fi
        done
        rmdir "$dir"
    done
    rmdir "$work"
    exit
fi
source_dir=$1
work=$(mktemp -d /dev/shm/moenet-paired.XXXXXXXX)
printf '%s\n' "$work"
for layout in chain4 compact4; do
    mkdir "$work/$layout"
    cp "$source_dir/$layout/manifest.json" "$source_dir/$layout/MISTRAL-LICENSE.md" "$work/$layout/"
done
for i in 1 3; do
    name=segment-$i.gguf
    cp "$source_dir/chain4/$name" "$work/chain4/$name"
    ln "$work/chain4/$name" "$work/compact4/$name"
done
