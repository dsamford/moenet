#!/bin/sh
# Builds the programs on the Mac that will run them. Needs Apple Silicon, the
# Command Line Tools and Rust 1.97.1. Installs nothing and needs no
# administrator rights. Cargo downloads the locked crates once.
#   sh rust-port/package/build-macos.sh [OUTPUT_DIR]     default: .cache/macos
# OUTPUT_DIR must be new or an earlier output of this script.
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/../.." && pwd)
fail() { echo "$1" >&2; exit 1; }
[ "$(uname -s) $(uname -m)" = 'Darwin arm64' ] ||
    fail 'Run this on a Mac with Apple Silicon, in a terminal that does not use Rosetta'
xcode-select -p >/dev/null 2>&1 || fail 'Install the Command Line Tools first: xcode-select --install'
command -v rustup >/dev/null 2>&1 || fail 'Install rustup first: https://rustup.rs'
rustup run 1.97.1 rustc --version >/dev/null 2>&1 ||
    fail 'Install this version of Rust first: rustup toolchain install 1.97.1 --profile minimal'

out=${1:-$root/.cache/macos}
if [ -e "$out" ] && [ ! -f "$out/VERSION.txt" ]; then
    [ -d "$out" ] && [ -z "$(ls -A "$out")" ] || fail "$out contains something else. Choose another folder"
fi
mkdir -p "$out"
out=$(cd -- "$out" && pwd)
commit=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)
[ -z "$(git -C "$root" status --porcelain -- rust-port 2>/dev/null)" ] || commit="$commit with changes"

target=$root/.cache/macos-build
build() {
    command=$1 crate=$2
    shift 2
    cargo +1.97.1 "$command" --release --locked --target aarch64-apple-darwin --target-dir "$target" \
        --manifest-path "$root/rust-port/$crate/Cargo.toml" "$@"
}
build build controller
build build device --features metal,qualification --bin moenet-gpu
# The path of the test program has a hash in its name, so ask Cargo.
check=$(build test controller --test check --no-run --message-format json |
    sed -n '/"name":"check"/s/.*"executable":"\([^"]*\)".*/\1/p')
[ -f "$check" ] || fail 'Cargo named no test program'

# Under new names first, so that a program that still runs keeps its file.
built=$target/aarch64-apple-darwin/release
for file in moenet-net moenet-gpu; do cp "$built/$file" "$out/$file.new"; done
cp "$check" "$out/moenet-check.new"
for file in moenet-net moenet-gpu moenet-check; do mv -f "$out/$file.new" "$out/$file"; done
printf 'moenet %s\nsystem macos-arm64\nengine features metal,qualification\nmacOS %s, SDK %s\n' \
    "$commit" "$(sw_vers -productVersion)" "$(xcrun --sdk macosx --show-sdk-version)" > "$out/VERSION.txt"
cd "$out"
shasum -a 256 moenet-net moenet-gpu moenet-check VERSION.txt > SHA256SUMS
cat VERSION.txt SHA256SUMS
./moenet-gpu version
./moenet-gpu probe metal 0
