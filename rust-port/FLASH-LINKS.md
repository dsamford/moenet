# Distributed Flash qualification

The Flash target executes all 52 blocks. The coordinator owns blocks 0–2, 50–51,
sampling, the output head and any MTP draft. Remote stages cover ordered spans
of the 36 routed units between blocks 3 and 50. Unit boundaries include the
intervening dense blocks. A worker can take the first routed unit even when the
coordinator holds only the borders. DFlash2 readouts apply to Nano.

Use the [controller configuration](controller/README.md) and the
[service contract](SERVICE.md). The controller and workers must report session
version 2 and `flash_remote: 1`. Verify all three ordered MXFP4 file hashes on
each site. Keep local paths, credentials, prompts and output IDs in private
test storage.

## Link settings

| Link | Default residuals | Flash attention | Purpose |
| --- | --- | --- | --- |
| LAN | FP32 | exact | Compare against the local exact control |
| Internet | INT8 | exact | Default deployment candidate |
| Internet with explicit `"link_format":"float32"` | FP32 | exact | Separate network effects from quantization |

Set the override beside `serve` in the session plan. For a direct engine test,
set the same format and network on both peers. Use `residual_only: true`.
INT8 is lossy. Keep exact attention across the entire chain if any hop
uses INT8, including separately packed Nano draft features. Never pair INT8
with precise attention. The Nano quality result applies only to Nano.

Each 16-row frame carries three streams of 5,632 channels. Each row takes
67,584 bytes in FP32 or 19,008 bytes with 32-value INT8 groups and FP32
scales. Count another 16 bytes per request and 48 per reply. The worker
prices the expanded rows in its host queue and may reduce its GPU tile.
On some cards the tile width can change the last bits of a result, for
Nano too. Compare runs only at the same effective tile.
The Flash controller allows 600 seconds for the first worker readiness
record so cold file verification does not consume the frame timeout.
After startup the session's response timeout applies.

## Repeatable checks

1. Build the same revision on every site. Capture source, local patch, binary
   hashes, card, backend, kernel path, power limit, driver, CPU load and GPU
   occupancy. Use the owner's normal card self-test. The controller keeps
   worker file paths, GPU selection and budgets local to the worker.
2. Run a local exact control with greedy sampling and then MTP depth 3. Use
   the same prompt IDs, cap, tile, attention and draft on each comparison.
   Repeat over FP32 with one worker and then two. Include the border-only
   coordinator and a cut near block 50. Compare token IDs, audited prefix
   digests, decode logits and rollback counters. Stop on any unexpected
   difference and keep the first differing row and block private for diagnosis.
3. Run those requests twice with internet defaults. Require stable output
   within the INT8 condition. Record first divergence from FP32 separately.
   Exercise forced rollback, reset, two interleaved conversations, a worker
   replacement and an explicit FP32 override. Keep 16-row frames. Confirm
   the negotiated tile, window and attention in the service response.
4. Increase prompt length through 4K, 16K, 32K and 128K, crossing position
   65,536. Check `reach` before a full-window run. Test the real route and
   the shaped 42 ms / 265 Mbit/s route separately. Alternate run order.
   Record startup, prefill, decode, traffic in both directions, VRAM, host
   memory and per-worker participation. Keep busy runs separate.
5. Run the [Rust calibration pilot](pilot/README.md) on the coordinator.
   Use separate run folders for local, FP32 and WAN INT8. Check the advertised
   family, session and remote count, call `check` before `run`, and join each
   call with its controller report. Preserve the full allowance for every
   turn. Keep synthetic sink tests out of quality scores. Qualify Flash
   on its own paired data before making claims about answer quality.

## Isolated fixtures

From the Rust port directory, these checks require disposable loopback
identities. Use a release build of the transport and GPU test binary with
the qualification feature. The first two commands use synthetic computation.
The last two launch real GPU processes. Check the combined memory budget
and use new private directories for each run.

```sh
node tests/native/distributed-dflash2.mjs .. TRANSPORT GPU_TEST_BINARY
ONLY='Flash with two assigned workers' node controller/tests/loopback.mjs NET
node tests/native/dflash2-card-link.mjs .. TRANSPORT GPU REQUEST FP32_ADMISSION EXACT_DIR
node tests/native/flash-service-link.mjs .. TRANSPORT GPU REQUEST WAN_ADMISSION WAN_DIR EXACT_DIR/result.json
```

The controller fixture needs Node 24.8 or later. The real-card service
fixture uses MTP, a 64-token generation cap and an eight-frame pipeline.
Use the same Flash request in both fixtures, a text prompt, a fixed tile,
logits, and an empty initial token list. The FP32 worker admission must name
the exact tokenized prompt length. For WAN, omit the format, specify
`network: "wan"` and let the fixture clear the fixed prompt length.
The real-card fixtures use the standalone TLS launcher. They do not exercise
enrolment or measure a real WAN.
