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
tests=$(cargo +1.97.1 test --release --locked --manifest-path "$d" --features hip,qualification \
  --bin moenet-gpu --no-run --message-format=json | node -e '
  const events = require("node:fs").readFileSync(0, "utf8").trim().split("\n").map(JSON.parse);
  const tests = events.filter(x => x.reason === "compiler-artifact" && x.profile.test &&
    x.target.name === "moenet-gpu" && x.executable);
  if (tests.length !== 1) throw Error("Expected one GPU test binary");
  console.log(tests[0].executable);
')
test -x "$tests"
node rust-port/tests/native/distributed-dflash2.mjs . "$link" "$tests"
sha256sum "$worker" "$link"
```

The loopback uses disposable identities, the actual dialer, TLS listener and Rust worker queue. It substitutes deterministic residuals and features for GPU execution. Four fresh sessions cover FP32, residual-only, INT8 features and INT8 features plus residuals. Each sends four 16-row prompt frames followed by two four-row rounds with a two-row rewind. At depth two the test holds the second reply until frame three arrives. The transport suite separately tests launching and draining a process, losing a link, failed authentication, idle liveness and failures after stdout closes. These tests do not qualify the model or a WAN.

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

List disjoint intervals in ascending order, each inside one logical stage. Each local stage must retain at least one block. Each endpoint timeout bounds the readiness reply including remote loading, each complete response and shutdown. TLS heartbeats cannot extend a stalled inference deadline. Traffic is bounded by the smaller of the coordinator pipeline and the worker offer. Without `pipeline` the worker's offer alone counts. Prompts run [as a pipeline](SERVICE.md#layers-on-other-machines) unless it is 1. `MOENET_COORDINATOR_ROWS=128` or `256` widens local prompt work with a large enough pipeline. Transport frames stay at most 16 rows.

Within a coordinator chunk the sender replaces each validated reply with at most one new frame. A stalled, truncated or out-of-order response cannot release credit. Each chunk covers at most 256 rows, so even a deeper window has at most 16 frames in flight. All replies retire in order before the next chunk or speculative round starts.

## Selecting a link format

For this Nano MXFP4 path, set the same fields on the **worker admission** and the corresponding **coordinator remote entry**. Recompute the admission and dial plan pins. Never infer a site's location from the loopback address of a launcher. An omitted network uses the exact local profile. The WAN profile follows [Moenet's internet policy](../docs/more-machines.md) for two compatible MXFP4 endpoints. The pinned handshake rejects mismatches. Use explicit float32 for an older peer. The distributed worker does not add IQ2 or Flash DFlash2 support.

| Settings | Residual bytes in each direction per row | Four feature vectors per row | Intended check |
|---|---:|---:|---|
| Omitted or `"network":"lan"` | 36,864 | 49,152 | Exact control |
| `"feature_format":"int8"` | 36,864 | 13,824 | Isolate drafter inputs |
| `"network":"wan"` | 10,368 | 13,824 | Compress both directions |
| `"network":"wan","feature_format":"float32"` | 10,368 | 49,152 | Isolate residual rounding |

Explicit `link_format` and `feature_format` independently take `float32` or `int8` and override their defaults. The features-only setting preserves target residual bytes. The draft can choose different guesses. Compressing residuals changes the target's inputs too. Judge quality separately. Neither setting modifies the drafter's weights or the checkpoint. With the full middle interval the combined payload drops from 122,880 to 34,560 bytes per processed row, including both residual directions, before the 64 bytes of application headers per frame and TLS overhead. Discarded rows also travel.

INT8 uses [the fork's block format](../runtime/wan/link-format.mjs). For every 32 channels of one stream, use a binary32 maximum absolute value divided by 127. Round the binary32 quotient to nearest integer with even ties. A subnormal scale produces a zero block. Within each frame the wire holds all signed codes in row, stream, channel order, then all little-endian scales. Each tap is a separate one-stream body with its own scales. The Rust decoder rejects invalid codes, scales, noncanonical zero blocks and truncated data. The [fork fixtures](tests/native/int8-wire.test.mjs) and Rust tests check both encoded and decoded bytes. Precision conversion happens in the Rust link layer. Inference stays on the native GPU.

For a reserved host with room for **both** target processes and the drafter, exercise the actual link with disposable certificates and no external listener. Supply a private single-stage generation request with a DFlash2 drafter, logits and a short cap, plus a private pinned worker admission. The harness takes the remote interval and both formats from that admission. Use absolute checkpoint paths and a fresh results directory. Run modes separately and retain the logs privately.

```bash
node rust-port/tests/native/dflash2-card-link.mjs . "$link" "$worker" REQUEST.json ADMISSION.json results/local/NEW_ID
```

For the matched comparison, use a greedy request with `return_completion` and logits enabled. Supply the exact tokenized prompt length as `prompt_tokens`, the full middle interval, and a prompt with at least one rewind. Use the same request, worker and transport for all three runs. The offline check requires identical target prefix, logits and tokens between FP32 and feature-only INT8. It reports the first token difference for full INT8.

```bash
node rust-port/tests/native/dflash2-compare-links.mjs REQUEST.json LAN.json LAN_DIR FEATURES.json FEATURES_DIR WAN.json WAN_DIR
```

## Real RTX 5090 loopback checks

Two processes on **one** RTX 5090 ran the original Nano MXFP4 target, Q8_0 head and pinned BF16 DFlash2 drafter using the Rust launcher and disposable mutual TLS on localhost. The worker owned [3,38), the coordinator owned the remaining blocks and drafter. The test used 64 expert slots per routed block, 4,096 capacity, a 58-token prompt, greedy generation capped at 24, three guesses, 16-row frames and negotiated depth five. Each arm used the final one-row fusion policy. All three admitted exactly four taps and processed 92 rows in 13 frames. Each retained 81 inputs, rewound 11 and accepted 14 of 25 proposed tokens in nine rounds.

| Residuals | Features | Application payload | Reduction | Target vs FP32 | Host busy |
|---|---|---:|---:|---|---:|
| FP32 | FP32 | 11,304,960 bytes | Control | Matched the archived prompt checkpoint and 24-token prefix | 98.69% |
| FP32 | INT8 | 8,054,784 bytes | 28.75% | Identical prefix, decode logit digest and all tokens | 99.28% |
| INT8 | INT8 | 3,179,520 bytes | 71.875% | Different prefix and decode logits, token 8 of 24 changed | 96.66% |

These totals include both directions and rewound rows. Add 832 application header bytes per run before TLS. The features-only setting cuts the four tap bodies by 71.875%. Treat this as a one-prompt functional check. It neither evaluates answer quality nor predicts internet throughput. Target rounding changed the output on this input. Keep a float32 control for every new model and device. The first full-INT8 smoke run produced the same tokens but omitted prefix auditing and used the earlier full-fusion setting. It is excluded from the table.

The Windows CUDA worker SHA-256 was `c7e69738d43a9645e0c0d9fa9fe2e2856e713e9f71bdf4cd98d4365292d4be90`. The Rust transport SHA-256 was `e6f7b50cdbc836cd75882979c75bb00b9ee0856d9b12844435aa54dafc921ccd`. See [build and test context](KERNEL-FUSION.md). The local audit is `results/local/rust-f27/dflash2-matched.json`.

## Residual-only MTP and no-draft controls

By default every Nano peer returns its trained readouts, including when the coordinator discards them for a control. To measure MTP or a no-draft control without this cost, set `"residual_only":true` in **both** the worker admission and the matching coordinator `remote[i]` object alongside `first` and `end`. Keep `dflash2_target_sha256` and all other pins. Recompute the admission digest on both TLS links and update the coordinator's dial plan digest. Use a fresh listener.

This setting skips capture of the intermediate state vectors and their transfer to the coordinator. It preserves the residual payload and checked TAP1 header. On an FP32 link with the full middle interval it saves 49,152 bytes per row, or 768 MiB for a 16,384-token prompt. Record the explicit setting when comparing throughput. An active DFlash2 drafter rejects this setting on any interval, including intervals with no trained tap. DFlash2 verification always returns all features. A prompt tile that the drafter doesn't read may come back without them. No automatic downgrade occurs.

## Accuracy checks

On the FP32 control first compare local greedy without drafting, distributed greedy, then distributed DFlash2 with three guesses. Repeat with a fixed sampling seed. Run each request with `MOENET_PREFIX_CHECK` set to the exact tokenized prompt length. Use the [round audit](tests/native/round-audit.mjs) on matching plan/result/stderr triples. Compare every prefix checkpoint, decode logit and emitted token digest. Require nonzero rewinds on a varied prompt. Check the first two cuts independently, then together, including cuts that return zero or only some readouts. Start on loopback, then a controlled link, then an authorized WAN trial. Keep cold and warm performance trials separate from the prefix audit.

`result.remote` reports each range, mode, mask, depth, frames, total submitted rows, rewound rows, discarded final suffix, retained inputs and readout payload bytes. Require `rows = retained + rewound + discarded` and `retained = prompt_tokens + generated - 1` on each peer. The total rejected rows must equal the target speculation report. `feature_bytes` counts only the rows that came back with features. In residual-only mode both `tap_mask` and `feature_bytes` must be zero. Flash retains its existing MTP path. This Nano feature contract does not describe a Flash drafter.

## Wire and rollback contract

All application fields are little-endian. The transport strips the outer version 2 envelope. The existing 24-byte RDG3 readiness has bit 24 set in addition to tile 16 and rollback 7. A 64-byte extension contains eight u32 fields `DFR1, first, end, mask, 3072, prompt_tokens, depth, mode` and the raw 32-byte target digest. The mode bits select residual-only (1), INT8 taps (2) and INT8 residuals (4). Zero retains the original protocol. Residual-only requires a zero mask and forbids the INT8 tap flag (value 2). The coordinator checks all of them, including a nonzero state size and the routed group count. Session version 2 adds the worker's offer after the digest, four u32 fields: `SES2`, the largest tile in rows, the number of states, and the number of 1,024-row chunks for waiting conversations.

Control messages travel between the frames and share their rising sequence numbers. Each has four u32 fields: `CTL1`, sequence, operation with the state's slot in the upper 24 bits, and a value. Operations are 1 (the next frames are one tile of this many rows; slot 1 instead of 0 means a plain tile, whose replies have mask 0 and no features), 2 (save the state at this position in the slot), 3 (restore it), 4 (clear the slot), 5 (keep the first rows of the conversation on the card under this number, at most one new chunk), 6 (bring that many rows of a waiting conversation back; the state that belongs to them must follow) and 7 (forget it). None has a reply. Inside a tile every frame has 16 rows except a shorter last one. The worker accepts at most four copies of a state between two frames.

Each MSG1 or MSG2 request carries three FP32 residual streams of width 3072. Packed frames use MF1 or MF2 followed by byte 2. Each response echoes its header and returns the updated residuals, then eight u32 fields `TAP1, sequence, position, rows, first, end, mask, 3072`. INT8 readouts replace TAP1 with TAP8. The payload contains one block of encoded rows per selected bit in training order 3, 12, 22, 32. The final normalized readout stays local. All four remote FP32 taps cost 49,152 additional bytes per token. The maximum reply is 1,376,304 bytes. [Verified helpers](remote_bounds.rs) compute the masks, header packing and sizes used by the Rust implementation. [Additional proofs](remote_frame_bounds.rs) cover the placement of retained features and the rewind model. They assume correctly decoded data and do not prove TLS, GPU math or progress.

Every guess remains subject to the target decision. A rejected suffix never enters the next committed draft state. The next absolute position rewinds the worker by at most seven inputs. An unused final suffix is counted and retired with the one-shot listener. Truncated frames, invalid masks, nonfinite values, unexpected positions, missing replies and failed transport exit invalidate the request. Do not resume a partial session.
