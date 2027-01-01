#!/usr/bin/env bash
# In the container, with internet: only the crates that the lock files name.
set -euo pipefail
cd /src/rust-port
for p in controller device; do cargo +1.97.1 fetch -q --locked --manifest-path "$p/Cargo.toml"; done
core=$(rustc +nightly-2026-08-12 --print sysroot)/lib/rustlib/src/rust/library
cargo +nightly-2026-08-12 fetch -q --locked --manifest-path "$core/Cargo.toml"
