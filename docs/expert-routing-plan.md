# Nano and Flash expert routing experiment

The current router remains authoritative. The immediate goal is to measure how often a different placement would need another card, how much memory it would free, and how much traffic it would add. The coordinator still places whole layers and, where supported, a suffix of Flash experts on another local HIP device. No experiment flag changes model decisions, migrates weights, or sends routing counters across sites.

## Counter interface for collaborators

Use the [native profile format](expert-stats-format.md) and [execution guide](expert-execution.md). There are two existing data sources.

1. The ordinary shared report carries worker processing, service and queue times by site, GPU and batch. Use `tools/expert-service.mjs` for all backends.
2. The optional native observer captures top-k IDs on CUDA and HIP, including speculative rows. The host writer aggregates them per local worker. Use `tools/expert-profile.mjs` for Nano and Flash. This plane stays private. Do not put IDs, pair lists, per-token traces, usernames, paths or addresses into shared reports.

When adding counters, extend the existing recorder if it already sees the event. Use one callback per routed block after the existing decode synchronization. Do not add a blocking read to each kernel or a second recording of the same selections on the helper. The unit of identity is model revision, native block number and logical expert ID. Native block numbers can differ from routed group numbers. Keep physical device assignments separate from logical counts.

| Source | What to extend | Units and limits |
| --- | --- | --- |
| `runtime/backend/expert-observer.hpp` | Optional device event and ID capture | Owner GPU clock, one bounded staging area per segment, no peer timestamps |
| `runtime/backend/host/expert-stats.hpp` | Exact aggregate counters | Per block, phase and row count. Snapshot is cumulative per process |
| `tools/expert-profile.mjs` | Validated summaries | Keep zero, unavailable and truncated data distinct |
| `tools/expert-pairs.mjs` | Pair support and placement | Per native block and phase across widths, only exported pairs |
| `tools/expert-stability.mjs` | Workload drift and held-out coverage | Compare two independent runs of the same model. Never sum lifetime snapshots |
| `tools/expert-service.mjs` | Per-device elapsed time | Keep queueing, service and backend execution separate |

The current writer adds four optional 512-entry histograms per block, phase and width. For a cutoff `k`, the helper would own IDs greater than or equal to `k`.

* `activationCounts` gives total products per expert. `batchPresence` counts batches selecting that ID at least once. Its sum equals `distinctExpertSum`.
* Sum `rowMaxCounts[k:]` for exact helper rows, `batchMaxCounts[k:]` for helper dispatches and `batchMinCounts[k:]` for batches entirely on the helper. Subtract the latter two counts to get mixed batches.
* These are exact replay counts for the recorded selections and the same batch boundaries. They do not predict a new prompt. Older profiles can supply bounds, or exact counts for the recorded split. Missing histograms must never be interpreted as zeros.
* Keep the 64 most frequent same-row pairs per block and phase. Inspect raw support alongside Jaccard similarity and lift. A missing pair may have fallen below the export threshold. Keep rejected speculative work in compute counters, separate from committed-token statistics.

## Placement and validation sequence

1. **Check the implementation.** Compare serial and concurrent segments, each with and without observation. Require identical outputs, logical expert counts, co-activation counts, reset and rejection recovery. Use separate uninstrumented timings in both execution orders. An overlap interval measures shared elapsed time on the device timeline, including waits.
2. **Estimate candidate cuts offline.** For each actual batch width and phase, sweep the Flash allocator's 32-expert increments. Compare freed MXFP4 weight bytes, helper calls, mixed batches and jobs. Model the current host-mediated copy path separately from hypothetical compact buffers. Nano cut estimates are hypothetical. The existing split implementation is Flash HIP only.
3. **Check transferability.** Select candidate hot experts on one workload. On another, compare the covered selections to the best equal-size set chosen with hindsight. Report sample counts, cutoff ties, divergence in bits and unmatched blocks. Synthetic replays are correctness tests. Use independent chat, code and document prompts for decisions.
4. **Prototype placement changes behind an explicit switch.** Retain contiguous layers for recurrent state and attention. Consider expert pools across blocks on the same machine first. Budget weight replicas, live KV/MTP, helper scratch, and transfer buffers against free memory or operator caps. Calibrate costs by measured kernels, card and shape. Include fan-out and the slowest required device in latency estimates. A rarely selected expert on a slow GPU can still stall most batches.
5. **Qualify before changing defaults.** Confirm the same logical selected IDs and reduction order, no extra replay after rollback, and no quality regression over varied prompts. Compare p50 and p95 with profiling disabled. Check allocation and link saturation under load and after device churn. Fail a request on lost in-flight state and replan between requests. Cross-site expert replication, new formats and live placement policy changes need separate review.

The commit contains the instrumentation, concurrent local execution and offline analysis. Automatic hot replicas, arbitrary cross-layer expert movement and cross-WAN expert dispatch remain future work.
