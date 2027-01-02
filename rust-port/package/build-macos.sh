#!/bin/sh
# Builds the programs on the Mac that will run them. Needs Apple Silicon, the
# Command Line Tools and Rust 1.97.1. Installs nothing and needs no
# administrator rights. Cargo downloads the locked crates once.
#   sh rust-port/package/build-macos.sh [--tests] [OUTPUT_DIR]     default: .cache/macos
# OUTPUT_DIR must be new or an earlier output of this script. With --tests it
# also gets what first-session-macos.sh needs, so that another Mac can run it
# without Rust. The linker gives each program the ad-hoc signature that macOS
# asks for.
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

tests=
[ "${1:-}" != --tests ] || { tests=yes; shift; }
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
# The path of a test program has a hash in its name, so ask Cargo.
test_program() {
    name=$1 crate=$2
    shift 2
    file=$(build test "$crate" --test "$name" --no-run --message-format json "$@" |
        sed -n "/\"name\":\"$name\"/s/.*\"executable\":\"\([^\"]*\)\".*/\1/p")
    [ -f "$file" ] || fail "Cargo named no test program $name"
    echo "$file"
}
# Under a new name first, so that a program that still runs keeps its file.
put() { cp "$1" "$out/$2.new"; mv -f "$out/$2.new" "$out/$2"; }
built=$target/aarch64-apple-darwin/release
check=$(test_program check controller)
put "$check" moenet-check
files='moenet-net moenet-gpu moenet-check VERSION.txt'
for file in moenet-net moenet-gpu; do put "$built/$file" "$file"; done
if [ -n "$tests" ]; then
    build build . --example block_check --example expert_fixture
    driver=$(test_program apple_driver accelerator --features driver-tests)
    put "$driver" apple_driver
    for file in block_check expert_fixture; do put "$built/examples/$file" "$file"; done
    put "$root/rust-port/tests/native/vectors.json" vectors.json
    put "$here/first-session-macos.sh" first-session-macos.sh
    files="$files apple_driver block_check expert_fixture vectors.json first-session-macos.sh"
fi
printf 'moenet %s\nsystem macos-arm64\nengine features metal,qualification\nmacOS %s, SDK %s\n' \
    "$commit" "$(sw_vers -productVersion)" "$(xcrun --sdk macosx --show-sdk-version)" > "$out/VERSION.txt"
cd "$out"
# shellcheck disable=SC2086 # names without spaces
shasum -a 256 $files > SHA256SUMS
cat VERSION.txt SHA256SUMS
./moenet-gpu version
# The first session tests the GPU itself, perhaps on another Mac.
[ -n "$tests" ] || ./moenet-gpu probe metal 0
