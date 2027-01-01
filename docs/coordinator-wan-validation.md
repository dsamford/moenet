# Windows to Linux coordinator validation

Use one immutable candidate for both sites. The goal is to distinguish prompt scheduling gains from changes in GPU placement, link quality or model arithmetic.

## Assemble once

1. Land the large-batch worker after its hardware checks. Refresh all native pins for the resulting source. Include the adaptive prefill branch, the shared coordinator interface and the Windows CUDA changes. Keep the AMD coordinator available separately until its own checks pass. The lab can run HIP workers without running a HIP coordinator.
2. Build on Windows and Linux at that commit. Record the full source ID, local patch status, toolchain, driver, backend and hashes of the decoder, libraries and workers. Test both builds. Run local CUDA checks and the lab's 42 ms simulation before reserving cards. Any code or pin change makes a new candidate.
3. Establish a quiet window for both operators. Check the GPU inventories, free VRAM, PCI bindings, active workers and existing enrollments. Verify local model and layer hashes before timing. Do not time a model sync, compilation or first load as a warm request. Keep raw data local.

## Nano control and comparisons

Start with the Windows 5090 and two Linux R9700s. Use the same 16,384-token prompt, 1,024 greedy outputs, fixed-4 MTP, native INT8 workers, INT8 WAN and 16-row frames. Keep LAN format, tail mode, expert overlap, link path and warm-up constant. Use Automatic placement, record its actual layer split and compare only like placements. Let the allocator choose again if memory changes. The coordinator and worker batch sizes are independent.

| Run | Pipeline | Local coordinator rows | Worker joining |
| --- | --- | ---: | --- |
| A | 16 | 16 | Negotiated |
| B | auto | 16 | Negotiated |
| C | auto | 128 | Same as B |
| D, optional | auto | 256 | Same as B |

Run A and B with equal warm-up. Release the resident session between settings so automatic depth is negotiated again. For a separate control with joining disabled, set `MOENET_GPU_JOIN_ROWS=16` at both sites before starting. Hold C and D while investigating the Vulkan output difference at token 515. The live Nano A/B check covered 16 coordinator rows only. Wider Vulkan batches can also require extra VRAM outside the current launch estimate. Record the actual negotiated depth, resident request number, joined width histogram, hold time, coordinator target microbatch and MTP widths. A smaller negotiated window must cause a clear refusal of an incompatible explicit width.

On `d64a58a`, automatic placement chose 10/9/9 with the calibrated `mxfp4-q8` profile. The first and resident requests reached 1,694 and 1,735 prompt tokens/s at depth 16, then 2,112 and 2,282 at automatic depth 128. Generation stayed near 42 tokens/s. All four runs matched on 1,024 generated tokens and 256 checkpoints, including their logit hashes. Windows CPU medians were 86–96% over the four requests. Treat this single sequence as evidence for that route.

Compare checkpoint decisions, generated token IDs, logit hashes, verification batches and rollback, including replay of identical prefixes on a discrepancy. Prefer equality on the same hardware and route. Record the first divergence and stop increasing width on unexplained mismatches. A forced replay and independent free generation answer different questions.

Report prompt and generation tokens/s separately, TTFT, ms per verification round, verified tokens per round, acceptance and recovery, VRAM including shared memory, CPU load, worker compute and queue time, link RTT, bandwidth and bytes in both directions. Record preflight probes separately from inference traffic. Compare both paired results and disclose interference or different placements. A single-host result is not a WAN measurement.

## Flash and recovery

First run the 5090 with the ten Linux GPUs in a single remote site using float32 and the approved Flash placement. A shared border requires two adjacent worker sites and a direct float32 link. The coordinator cannot be one of its endpoints. If the lab can partition its GPUs into two independently enrolled, disjoint worker groups, repeat the uncut control and the cut case on that same three-site route. This measures a real WAN coordinator hop and a local worker border. A WAN border requires a third physical host with qualified hardware, weights and an approved direct route. Keep the middle group and the exact layer boundary fixed. Compare output, logit hashes, rollback, border bytes and per-card memory. A relay fallback is a refusal for a shared border.

Schedule a separate, operator-approved worker disconnect during a disposable request. Verify bounded failure on all sites, counters saved, no orphaned GPU state, reconnect with the same enrollment, fresh automatic placement and a successful repeat from an empty sequence. Exclude this recovery run from throughput figures. Bring the MI50 and Mac into subsequent tests one at a time so route changes remain interpretable.
