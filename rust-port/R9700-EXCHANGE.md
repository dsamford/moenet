# R9700 mapped-host exchange trial

Proposed follow-up for the two-card lab, in a separate Rust-only PR. This revision leaves [Part::copy](device/src/split.rs) on its existing staged or explicitly requested peer path. The mapped path below has no runtime switch yet. Keep production and model qualification on staged transfers.

## What to measure

The lab's `51a3d8b` Nano split trace counted 320 staged copies per token. Its 58.5 ms out of roughly 72 ms includes waiting for earlier kernels. It is an upper bound on potential savings, not a measurement of PCIe latency. The whole-layer result of 25.2 ms with newer kernels is a separate control. Re-run both layouts at the same revision and power limit. Capture a no-timing run as well as a trace.

| Routed-block step | Current traffic | Potential change |
|---|---|---|
| Mixer output | Projection input out and a column slice back | Duplicate small state, exchange projected slices |
| Shared up, shared down, latent up | Three projection inputs and three column returns | Keep hidden partitions local. Recombine partial down projections and latent output |
| Routed experts | Latent out and individual products back | Each side reduces local products, then exchanges a 768-value row per token before normalization |
| Dispatch | Router readback and four small writes | Identical GPU routing on both devices would remove this control traffic |

These ten copies and five additional host operations explain the **reported** 25 drain points when each staged copy includes a read and a write. Count actual calls, grouped launch sizes, host stalls, device event intervals and in-flight depth on the new binary. A reduction in the number of waits says nothing by itself about elapsed time.

## A. No-model gate

* Reserve an idle pair. Log commit and local patch digest, ROCm and driver, exact PCI identities, NUMA placement, temperatures, clocks, power limits and CPU load. Use a new process per variant. Use the Rust HIP driver boundary only. Do not enable peer access, change deployment or reset a card.
* Check host mapping and system visibility for **both** devices. Allocate pinned mapped slots once. Resolve the device addresses independently. Use disjoint slots in each direction. Keep the source and destination leases alive through all consumer fences. Use producer completion with system visibility, consumer stream wait, then a reverse completion dependency before recycling a slot. Never busy-spin inside a kernel. Do not infer visibility or completion from enqueue success.
* Time 3,072, 6,144 and 12,288 bytes, plus offset, tail and guard cases. Fill every generation with a different deterministic payload including signed zero and arbitrary bits. Validate all returned bytes and canaries, including wraparound. Fail on any missing generation, failed operation or stale payload. Rehearse cancellation, missing completions and partial submission in simulation before the card run. Keep the [bounded queue and teardown rules](HIP-SAFETY.md).
* Measure one-way in both directions, sequential ping-pong and simultaneous two-way exchange separately. Acknowledge slot reuse, chain real dependencies and fence both streams at each measured trial boundary. Use one host monotonic clock for the pair. Never subtract timestamps from separate devices. Include producer, consumer and ordering costs. Keep setup, warm-up and bulk throughput separate. Report total time divided by completed **bidirectional exchange points**, with one simultaneous pair counting once. Also report host wait count and per-trial median and p95 across repeated quiet trials.
* Use the lab's proposed **about 20 microseconds per exchange** as a screening threshold. At 100 dependent exchanges per token, 20 microseconds costs about 2 ms. Report all sizes and directions. If the relevant payloads exceed that budget or the byte checks fail, stop before model integration and return the trace. No default changes.

## B. Preserve every bit

If A passes, add an explicit opt-in mapped path only for the current copies. Preserve fan-out, row cuts, weight formats, expert order and the FP32 accumulation sequence. Account for mapped bytes separately in [the transfer audit](tests/native/transfer-audit.mjs). The baseline must continue to report zero direct and mapped bytes. Keep slot lifetime and ordering explicit in a Verus model and test the host scheduler against it. Abort the request on a mismatch. Once a copy has been submitted, do not retry it through another route.

Compare staged and mapped on the same cards, first at 1, 4, 8 and 16 rows. Cover warm reuse, both directions and rollback. Then use [the full round audit](NATIVE-ROUND.md) for 16,384 + 1,024, including a varied prompt, greedy and seeded output, without drafting and with three guesses. Require identical prefix logits, decode logits, accepted tokens and final cursor. Time uninstrumented runs separately. Compare against the unchanged fork and whole-layer control using the same weights and drafters. Record the number of waits that remain for routing and host-visible results.

## C. Separate numerical experiment

Try merging exchanges with the current column split first. A six-point schedule is a hypothesis until a dependency trace demonstrates it. The three-point design duplicates residual state, normalization and routing and changes the FP32 reduction tree. The latent exchange has to precede its normalization. Shared and latent-up projections can only join at the final feed-forward output. Dense and mixer-only blocks have different boundaries.

Keep this as a separate experimental mode, with explicit per-device VRAM accounting, deterministic reduction order, repeatability and paired quality results. Matching repeat runs cannot establish bit-exact equality to the original target. Keep the exact control available. Evaluate launch fusion on separate runs to distinguish the effects of reducing launches, reducing traffic and changing arithmetic.
