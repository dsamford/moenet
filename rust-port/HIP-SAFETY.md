# HIP peer safety and R9700 retest

For the Linux agents, keep **`"transfer":"staged"` on every session link**, including existing requests on `51a3d8b`. Do not interrupt those jobs. Rebuild the new commit into a separate directory. Test direct DMA separately with no model and only when both cards and their shared fabric are available. An isolated copy pass alone does not qualify sessions.

## Expected behavior

* For helpers, expert packet exchange, column splits, MTP helpers and stage-to-stage residuals, an omitted transfer mode or `"auto"` skips direct probing and uses staging whenever either endpoint uses HIP. Other backend policies are unchanged. The device's `path` field controls kernel selection independently.
* The only plan opt-in is `"transfer":"peer"` on that link. An unavailable required path is fatal. A failed submission, damaged marker, event error, unsuccessful drain or failed host copy stops the request. Never retry the same request on stale buffers. Stop using that worker and keep the affected pair out of rotation pending operator review.
* Before submitting a peer event, the [HIP driver](accelerator/src/hip.rs) links the two queues. Copies remain asynchronous. A host boundary or either owner's release checks all queues still connected through outstanding work. Host submission is single-threaded. A successful drain retires the links. A failed submission remains a request failure even if quiescence is confirmed.
* [Stream polling](accelerator/src/hip/fence.rs) uses one monotonic deadline for the entire pending group. Only `hipErrorNotReady` (600) is retried. On timeout, cancellation or an ambiguous completion error all affected queues become unusable. Cleanup deliberately retains their allocations, code images, streams and HIP library handles until process exit. It cannot safely free memory that another device may still read. There is no GPU reset.
* `MOENET_HIP_TIMEOUT_MS` defaults to 30000. Set a canonical integer from 1 through 600000 before starting the process. This is a per-drain deadline, not a model loading or request time limit. SIGTERM, SIGINT and SIGHUP set a stop flag on Unix. The worker checks it during polling, at work boundaries and when waiting on draft pipes.
* The standalone device workers and the explicit HIP hardware test opt into a [watchdog](accelerator/src/hip/watch.rs). If the HIP call itself stops returning, the watchdog can abort the affected process after the configured interval plus 2 seconds of grace, or after about 2 seconds following observed cancellation during an active call. It checks every 25 ms, subject to OS scheduling. A controller waiting for the next request does not arm the timer. Keep an independent process timeout and treat a crash dump as sensitive. Embedders must explicitly opt into this process-level behavior.
* The application cannot repair an unresponsive kernel driver or guarantee that the OS releases VRAM. Do not reset shared cards or retry a hung pair unattended. Driver-reported outcomes cannot rule out silent data corruption. Compare actual bytes and answer hashes as well as return codes.

## CPU checks, then a reserved pair

Use the exact published SHA in a clean Linux worktree. From the repository root, with Rust 1.97.1, Node 22+ and a trusted ROCm installation, record the driver, runtime, compiler, device identities, load and worker hash. These first commands run CPU tests and build the native worker. They do not run an ignored hardware test.

```bash
set -euo pipefail
rev=$(git rev-parse HEAD)
test -z "$(git status --porcelain)"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" MOENET_HIP_TARGET=gfx1201
export MOENET_HIP_TIMEOUT_MS=30000
mkdir -p .cache results/local
export CARGO_TARGET_DIR="$(mktemp -d "$PWD/.cache/hip-safety.XXXXXXXX")"
a=rust-port/accelerator/Cargo.toml
d=rust-port/device/Cargo.toml
cargo +1.97.1 test --release --locked --manifest-path "$a" --lib
cargo +1.97.1 test --release --locked --manifest-path "$d" --features hip,qualification --bins
cargo +1.97.1 build --release --locked --manifest-path "$d" --features hip,qualification --bin moenet-gpu
cargo +1.97.1 test --release --locked --manifest-path "$a" --test peer_hardware --no-run
node --test rust-port/tests/peer.test.mjs rust-port/tests/native/round-audit.test.mjs
worker="$CARGO_TARGET_DIR/release/moenet-gpu"
echo "$rev"
sha256sum "$worker"
```

The mock tests inject forward and reverse fence failures, a failed copy, a delayed fault, a never-ready stream, cancellation, both drop orders and a blocked child. The [Verus model](hip_peer_bounds.rs) proves the release and publication rules given a complete group and accurate status observations. Driver behavior, the runtime's graph traversal, scheduling and signal delivery are outside that proof. A lab mock runtime must implement `hipStreamQuery`. No mock runtime belongs on the physical test path.

**Only after the operator reserves the pair**, set the two GPU ordinals and confirm the probed PCI addresses. Find the one matching image produced by the build. This one-shot test intentionally opts into direct transfer and compares bytes in both directions, including offsets, tails, source reuse and source drop. It uses roughly 17 MB of traffic without weights.

```bash
: "${MOENET_TEST_GPU_0:?set first reserved ordinal}"
: "${MOENET_TEST_GPU_1:?set second reserved ordinal}"
export MOENET_TEST_GPU_0 MOENET_TEST_GPU_1
test "$MOENET_TEST_GPU_0" != "$MOENET_TEST_GPU_1"
"$worker" probe hip "$MOENET_TEST_GPU_0"
"$worker" probe hip "$MOENET_TEST_GPU_1"
mapfile -t images < <(find "$CARGO_TARGET_DIR/release/build" -name hip-gfx1201.hsaco -type f)
test "${#images[@]}" = 1
export MOENET_TEST_GPU_DIR="$(dirname "${images[0]}")"
ulimit -c 0
timeout --kill-after=5s 120s cargo +1.97.1 test --release --locked --manifest-path "$a" \
  --test peer_hardware -- --exact hip_peer --ignored --test-threads=1 --nocapture
```

Require exactly one test passed. On a timeout, failure or anomalous card behavior, stop. Preserve sanitized logs and the first error and notify the operator. Do not force a real card hang to exercise fault cases.

For ordinary [Nano and Flash runs](NATIVE-ROUND.md), compare explicit staged, omitted and auto on the same inputs. Check `stage_exchange`, `column_parallel` and `expert_exchange` per link. Active HIP links must show staged bytes and zero direct bytes. Compare control tokens, retained logits and rollback with `round-audit.mjs`. Keep quality results separate from the no-model test.

Driver references include AMD's [HIP stream semantics](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_management.html) and the [ROCm 7.1.1 implementation](https://github.com/ROCm/clr/blob/rocm-7.1.1/hipamd/src/hip_stream.cpp).
