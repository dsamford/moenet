# HIP peer safety and R9700 retest

For the Linux agents, keep **`"transfer":"staged"` on every session link**, including existing requests on `51a3d8b`. Do not interrupt those jobs. Rebuild the new commit into a separate directory. Test direct DMA separately with no model and only when both cards and their shared fabric are available. An isolated copy pass alone does not qualify sessions.

## Expected behavior

* For helpers, expert packet exchange, column splits, MTP helpers and stage-to-stage residuals, an omitted transfer mode or `"auto"` skips direct probing and uses staging whenever either endpoint uses HIP. Other backend policies are unchanged. The device's `path` field controls kernel selection independently.
* The only plan opt-in is `"transfer":"peer"` on that link. An unavailable required path is fatal. A failed submission, damaged marker, event error, unsuccessful drain or failed host copy stops the request. Never retry the same request on stale buffers. Stop using that worker and keep the affected pair out of rotation pending operator review.
* **Every direct copy has a synchronous verification boundary.** The [HIP driver](accelerator/src/hip.rs) resolves the verifier before DMA, links both queues before the first event and orders the producer event, consumer wait, DMA, comparison and reverse dependency. The host drains the entire linked group before reading status. Neither GPU can consume the result or overwrite the source through this API until the check passes. A failed submission still fails the request after a clean drain.
* The [comparison kernel](device/amd_verify.cl) on the destination independently reads the mapped source and compares every byte, including unaligned offsets and short tails. Each workgroup combines byte differences with bitwise OR. The [Rust verifier](accelerator/src/hip/verify.rs) accepts only a fresh nonzero stamp from every group. Missing kernel, stale or absent status, mismatched bytes or a failed read stop both endpoints. This adds a second peer read, a kernel and an 8–2,048 byte status read per copy. Measure overhead separately. Equal old and new payloads are indistinguishable. The check assumes the source, comparator and status path are reliable.
* [Stream polling](accelerator/src/hip/fence.rs) uses one monotonic deadline for the pending group. Only `hipErrorNotReady` (600) is retried. A timeout or ambiguous completion error quarantines all affected queues. Cleanup retains allocations, code images, streams and HIP library handles until process exit to avoid freeing memory a device may still read. There is no GPU reset.
* `MOENET_HIP_COPY` is `pinned` by default: blocking copies of up to 256 KiB go through one page-locked buffer, 256 KiB of host memory per opened card (logged as `hip_copy,pinned,device,N,locked_host_bytes,262144`). The buffer is taken out for each copy and put back only after HIP reported success. The copied bytes are erased from it before that. After a failed copy it is never used, erased or freed again, because the card may still use it, so up to 256 KiB of the failed request stay in memory until the process ends. `direct` hands HIP the caller's memory as before.
* `MOENET_HIP_TIMEOUT_MS` defaults to 30000. Set a canonical integer from 1 through 600000 before starting the process. This bounds each drain. On Unix, SIGTERM, SIGINT and SIGHUP tell the worker to stop accepting work. An active drain gets the smaller of its remaining time and 20 seconds from observed cancellation. A confirmed idle group can be released. The cancelled request still fails. The worker also checks the flag at work boundaries and when waiting on draft pipes.
* The standalone device workers and the explicit HIP hardware test opt into a [watchdog](accelerator/src/hip/watch.rs). For a stuck driver call the hard deadline is the earlier of the original interval plus 2 seconds and 22 seconds from observed cancellation. The watchdog checks every 25 ms, subject to OS scheduling, and can abort the affected process. A controller waiting for the next request does not arm the timer. Keep an independent process timeout with enough shutdown grace and treat a crash dump as sensitive. Embedders must explicitly opt into this process-level behavior.
* The application cannot repair an unresponsive kernel driver or guarantee that the OS releases VRAM. Do not reset shared cards or retry a hung pair unattended. Compare actual bytes and answer hashes as well as return codes.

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

The [CPU fault tests](accelerator/src/hip/faults.rs) suppress each of six otherwise successful sends in turn. All six must fail before returning stale data. They also corrupt a tail bit at nine sizes, skip or replay status, omit the verifier image, fail fences or copies and inject delayed errors in both drop orders. The queue tests include 500 ms of healthy work after a stop, a never-ready stream and a stuck child. External simulators must support `hipStreamQuery` and implement the private `peer_verify` launch with an independent byte comparison. Keep simulators off the physical test path.

The [Verus model](hip_peer_bounds.rs) covers byte-to-lane assignment, stamp acceptance, cancellation, release and publication given a complete group and accurate observations. The proof excludes actual kernel execution, driver behavior, graph traversal, scheduling and signal delivery.

**Only after the operator reserves the pair**, set the two GPU ordinals and confirm the probed PCI addresses. Find the one matching image produced by the build. This one-shot test intentionally opts into direct transfer and compares bytes in both directions, including offsets, tails, source reuse and source drop. It copies roughly 17 MB without weights. Verification reads the same payload across the link a second time.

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
timeout --kill-after=35s 120s cargo +1.97.1 test --release --locked --manifest-path "$a" \
  --test peer_hardware -- --exact hip_peer --ignored --test-threads=1 --nocapture
```

Require exactly one test passed. On a timeout, failure or anomalous card behavior, stop. Preserve sanitized logs and the first error and notify the operator. Do not force a real card hang to exercise fault cases.

For ordinary [Nano and Flash runs](NATIVE-ROUND.md), compare explicit staged, omitted and auto on the same inputs. Check `stage_exchange`, `column_parallel` and `expert_exchange` per link. Active HIP links must show staged bytes and zero direct bytes. Compare control tokens, retained logits and rollback with `round-audit.mjs`. Keep quality results separate from the no-model test.

## Driver contract

The destination needs directional peer access to the source allocation. [AMD documents the mapping and peer DMA APIs for ROCm 10.1](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/peer_to_peer_device_memory_access.html). A recorded event on a nondefault stream tracks preceding work. Releasing the event handle alone gives no completion guarantee. [AMD HIP event management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html). The driver uses stream waits for dependencies and separately polls both streams for completion. [AMD HIP stream management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html).

Static Linux checks against ROCm package `10.1.0-3` found HIP 7.16.26385, all 27 required runtime exports in `libamdhip64.so.7`, `hipErrorNotReady = 600` and event flags `hipEventReleaseToSystem | hipEventDisableTiming = 0x80000002` in `hip_runtime_api.h`. The reserved-pair run still needs to establish visibility and correct execution on the installed driver and hardware.
