#!/usr/bin/env bash
# In the container, without internet. Writes /out/SYSTEM.
set -euo pipefail
cd /src/rust-port
export CUDA_PATH=/opt/cuda MOENET_CUDA_AOT=1 MOENET_PTXAS_SM61=/opt/cuda-12.9/ptxas ROCM_PATH=/opt/rocm/core-$ROCM MOENET_PTX_CACHE=/target/nvptx SOURCE_DATE_EPOCH=0
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc
maps="--remap-path-prefix=/src=moenet --remap-path-prefix=/target=target --remap-path-prefix=/cargo=cargo --remap-path-prefix=/opt/rustup=rustup -Cstrip=symbols"
for system in $SYSTEMS; do
    case $system in
        windows-x64) target=x86_64-pc-windows-gnu suffix=.exe features=$FEATURES_WINDOWS
            # Without the time of the build.
            export RUSTFLAGS="$maps -Clink-arg=-Wl,--no-insert-timestamp" ;;
        linux-x64) target=x86_64-unknown-linux-gnu suffix='' features=$FEATURES_LINUX
            export RUSTFLAGS="$maps" ;;
        *) echo "unknown system $system" >&2; exit 1 ;;
    esac
    build() { cargo +1.97.1 "$@" --release --locked --offline --target "$target" --target-dir /target; }
    build build --manifest-path controller/Cargo.toml
    # The path of the test program has a hash in its name, so ask Cargo.
    check=$(build test --manifest-path controller/Cargo.toml --test check --no-run --message-format json |
        python3 -c 'import json,sys; print([m["executable"] for m in map(json.loads, sys.stdin) if m.get("executable") and m["target"]["name"] == "check"][0])')
    build build --manifest-path device/Cargo.toml --features "$features" --bin moenet-gpu
    to=/out/$system
    rm -rf "$to"
    mkdir "$to"
    cp "/target/$target/release/moenet-net$suffix" "/target/$target/release/moenet-gpu$suffix" "$to/"
    cp "$check" "$to/moenet-check$suffix"
    if [[ $system = linux-x64 && ${TESTS:-0} = 1 ]]; then
        build build --example block_check
        cp "/target/$target/release/examples/block_check" package/first-session-amd.sh package/first-session-nvidia.sh "$to/"
    fi
    cp "package/$system.md" "$to/START.md"
    cp /src/LICENSE "$to/LICENSE"
    python3 package/licences.py "$target" "$features" > "$to/LICENCES-OTHERS.txt"
    printf 'moenet %s\nsystem %s\nengine features %s\n' "$COMMIT" "$system" "$features" > "$to/VERSION.txt"
    chmod 644 "$to"/*
    chmod 755 "$to"/moenet-*
    [[ ! -e $to/block_check ]] || chmod 755 "$to/block_check" "$to"/first-session-*.sh
    (cd "$to" && sha256sum -- * > /tmp/sums && mv /tmp/sums SHA256SUMS && chmod 644 SHA256SUMS && cat SHA256SUMS)
done
