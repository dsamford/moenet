# Distributed Nano verification

Use the Rust `moenet-gpu generate` coordinator and the Rust `prefill` worker, both built with `qualification` and the relevant GPU feature. The coordinator retains the target embedding, initial and final blocks, vocabulary head, sampler and one local drafter. A peer can own any contiguous subset of the 28 routed groups, including intervening blocks. Each interval gets a separate pinned [TLS link](transport/README.md). No inference library is loaded through an adapter.

## Before reserving cards

From the root of a clean checkout on Linux, use a fresh target directory, Rust 1.97.1, Node 22+ and OpenSSL. These commands compile a HIP worker and run CPU checks. The last command selects one test by exact name. Do not run the entire ignored suite on an occupied host.

```bash
set -euo pipefail
mkdir -p .cache
export CARGO_TARGET_DIR="$(mktemp -d "$PWD/.cache/df-link.XXXXXXXX")"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" MOENET_HIP_TARGET=gfx1201
t=rust-port/transport/Cargo.toml
d=rust-port/device/Cargo.toml
cargo +1.97.1 build --release --locked --manifest-path "$t"
cargo +1.97.1 test --release --locked --manifest-path "$t"
cargo +1.97.1 build --release --locked --manifest-path "$d" --features hip,qualification --bin moenet-gpu
cargo +1.97.1 test --release --locked --manifest-path "$d" --features hip,qualification --bins
link="$CARGO_TARGET_DIR/release/moenet-transport"
worker="$CARGO_TARGET_DIR/release/moenet-gpu"
node rust-port/transport/tests/loopback.mjs "$link" .
tests=$(find "$CARGO_TARGET_DIR/release/deps" -maxdepth 1 -type f -executable -name 'moenet_gpu-????????????????')
test -x "$tests"
node rust-port/tests/native/distributed-dflash2.mjs . "$link" "$tests"
sha256sum "$worker" "$link"
```

The loopback uses disposable identities, the actual dialer, TLS listener and Rust worker queue. It substitutes deterministic residuals and features for GPU execution. The fixture bounds its input to six frames of 64 + 4 + 4 total rows, checks every retained feature and exercises a two-row rewind. The transport suite separately tests launching and draining a process, losing a link, failed authentication, idle liveness and failures after stdout closes. These tests do not qualify the model or a WAN.

## Configure one remote interval

1. Start with the [adaptive worker admission](ADAPTIVE-PREFILL.md). Set `family` to `nano`, `rows` to 16, `rollback` to 7 and `capacity` to the same power of two as the coordinator, from 4096 to 1048576. Use `stage.first=3` and `stage.end=38` to run the entire middle remotely. Another cut must be a Nano routed block ID. End is exclusive. Disable local slots, border exchange, stream marks and cross-batch rewind. Declare the exact `prompt_tokens` including BOS for joined prompt execution. Zero disables joining. A short tail or verification never joins. Use `prefillWindowRows=2048` with truthful site offers. Include the returned feature count in `offer_with_readouts` when computing the worker's available window.
2. Add `"dflash2_target_sha256":"<SHA-256 of complete Nano target GGUF>"` to that worker admission. For a complete GGUF this must match its checked artifact pin. With `layer_files=true`, every file and the exact worker plan are pinned, and the worker checks the contiguous block spans. The operator must establish the parent GGUF digest from the approved extraction manifest. The worker cannot reconstruct the full parent hash from a subset. Prefer a full GGUF for the first comparison.
3. Configure [pinned prefill](transport/README.md#pinned-prefill) with `moenet-prefill/2` and the same worker admission SHA-256 on both sites. Set opposite leaf pins and DNS names. On the remote listener configure `worker` with the local executable, its hash and absolute admission path. On the coordinator omit `worker`. Run the listener on the worker site. Give its admission deadline enough time for local model initialization. Use a fresh listener per interval and request. Keep all local plans, paths and certificates private.
4. Start with an audited [generation request](NATIVE-ROUND.md) and its [Nano DFlash2 weights](DFLASH2.md). Set `plan.tile=16`. Keep logical stages covering [0,40), for example one stage [0,40). The coordinator still authenticates a complete GGUF for model metadata, globals and its own blocks. It skips allocation, upload and execution of the offloaded layers and their state. Do not assign those blocks to a local expert helper. Add the following at the request root alongside `plan`, `prompt` and `draft`.

```json
{
  "pipeline": 16,
  "remote": [{
    "first": 3, "end": 38,
    "endpoint": {
      "transport": {"file": "/opt/moenet/moenet-transport", "sha256": "<local transport SHA-256>"},
      "link": {"file": "/private/dial.json", "sha256": "<local dial plan SHA-256>"},
      "timeout_ms": 180000
    }
  }]
}
```

List disjoint intervals in ascending order, each inside one logical stage. Each local stage must retain at least one block. Each endpoint timeout bounds the readiness reply including remote loading, each complete response and shutdown. TLS heartbeats cannot extend a stalled inference deadline. Traffic is bounded by the smaller of the coordinator pipeline and the worker offer. `MOENET_COORDINATOR_ROWS=128` or `256` widens local prompt work with a large enough pipeline. Transport frames stay at most 16 rows.

## Accuracy checks

First compare local greedy without drafting, distributed greedy, then distributed DFlash2 with three guesses. Repeat with a fixed sampling seed. Run each request with `MOENET_PREFIX_CHECK` set to the exact tokenized prompt length. Use the [round audit](tests/native/round-audit.mjs) on matching plan/result/stderr triples. Compare every prefix checkpoint, decode logit and emitted token digest. Require nonzero rewinds on a varied prompt. Check the first two cuts independently, then together, including cuts that return zero or only some readouts. Start on loopback, then a controlled link, then an authorized WAN trial. Keep cold and warm performance trials separate from the prefix audit.

`result.remote` reports each range, mask, depth, frames, total submitted rows, rewound rows, discarded final suffix, retained inputs and readout payload bytes. Require `rows = retained + rewound + discarded` and `retained = prompt_tokens + generated - 1` on each peer. The total rejected rows must equal the target speculation report. MTP and no-draft controls on this link still receive and validate the same feature traffic, then discard it. Flash retains its existing MTP path. This Nano feature contract does not describe a Flash drafter.

## Wire and rollback contract

All application fields are little-endian. The transport strips the outer version 2 envelope. The existing 24-byte RDG3 readiness has bit 24 set in addition to tile 16 and rollback 7. A 64-byte extension contains eight u32 fields `DFR1, first, end, mask, 3072, prompt_tokens, depth, 0` and the raw 32-byte target digest. The coordinator checks all of them, including a nonzero state size and the routed group count.

Each MSG1 or MSG2 request carries three FP32 residual streams of width 3072. Each response echoes its header and returns the updated residuals, then eight u32 fields `TAP1, sequence, position, rows, first, end, mask, 3072`. The payload contains one block of FP32 rows per selected bit in training order 3, 12, 22, 32. The final normalized readout stays local. All four remote taps cost 49,152 additional bytes per token. The maximum reply is 1,376,304 bytes. [Verified helpers](remote_bounds.rs) compute the masks, header packing and sizes used by the Rust implementation. [Additional proofs](remote_frame_bounds.rs) cover the placement of retained features and the rewind model. They assume correctly decoded data and do not prove TLS, GPU math or progress.

Every guess remains subject to the target decision. A rejected suffix never enters the next committed draft state. The next absolute position rewinds the worker by at most seven inputs. An unused final suffix is counted and retired with the one-shot listener. Truncated frames, invalid masks, nonfinite values, unexpected positions, missing replies and failed transport exit invalidate the request. Do not resume a partial session.
