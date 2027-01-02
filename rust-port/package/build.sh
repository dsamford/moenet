#!/usr/bin/env bash
# Builds one folder per system, so that an owner needs no compiler. The same
# source gives the same files. Needs Docker, no card, and the internet once
# for the tools and the locked crates.
#   rust-port/package/build.sh [OUTPUT_DIR]     default: .cache/packages
#   COMMIT     the source isn't in Git, but is this commit
#   CPUS       limit for a shared machine
#   SYSTEMS    default: "windows-x64 linux-x64"
#   FEATURES_WINDOWS, FEATURES_LINUX   of the engine
#   TARGETS    AMD chips, default: gfx1201
#   TESTS=1    adds first-session-amd.sh, first-session-nvidia.sh and what they need
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source=$(cd -- "$here/../.." && pwd)
mkdir -p "${1:-$source/.cache/packages}"
out=$(cd -- "${1:-$source/.cache/packages}" && pwd)
commit=${COMMIT:-$(git -C "$source" rev-parse HEAD)}
if [[ -z ${COMMIT:-} && -n $(git -C "$source" status --porcelain -- rust-port) ]]; then
    echo 'Commit your changes first: a package names its commit' >&2; exit 1
fi
cache=${CACHE:-$source/.cache/package-build}
mkdir -p "$cache/cargo" "$cache/target"
# The commit itself, whatever changes in the working folder meanwhile.
if [[ -z ${COMMIT:-} ]]; then
    rm -rf "$cache/source"
    mkdir "$cache/source"
    git -C "$source" archive "$commit" | tar -x -C "$cache/source"
    source=$cache/source
fi
docker build -t moenet-native-build - < "$source/runtime/backend/linux.Dockerfile"
docker build -t moenet-rust-package - < "$here/Dockerfile"
inside() {
    docker run --rm --network "$1" ${CPUS:+--cpus "$CPUS"} -u "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
        -e HOME=/tmp -e COMMIT="$commit" ${CPUS:+-e CARGO_BUILD_JOBS="$CPUS"} \
        -e SYSTEMS="${SYSTEMS:-windows-x64 linux-x64}" -e FEATURES_WINDOWS="${FEATURES_WINDOWS:-cuda,qualification}" \
        -e FEATURES_LINUX="${FEATURES_LINUX:-hip,cuda,qualification}" -e MOENET_HIP_TARGET="${TARGETS:-gfx1201}" -e TESTS="${TESTS:-0}" \
        -v "$source:/src:ro" -e CARGO_HOME=/cargo -v "$cache/cargo:/cargo" -v "$cache/target:/target" -v "$out:/out" \
        moenet-rust-package bash "/src/rust-port/package/$2"
}
inside bridge fetch.sh
inside none inside.sh
