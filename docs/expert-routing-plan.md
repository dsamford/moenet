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
| `tools/expert-inspect.mjs` | Split estimates, working set, pair analysis and stability | Per native block and phase, preserving batch widths in JSON |
| `tools/expert-service.mjs` | Per-device elapsed time | Keep queueing, service and backend execution separate |

The current writer adds four optional 512-entry histograms per block, phase and width. For a cutoff `k`, the helper would own IDs greater than or equal to `k`.

* `activationCounts` gives total products per expert. `batchPresence` counts batches selecting that ID at least once. Its sum equals `distinctExpertSum`.
* Sum `rowMaxCounts[k:]` for exact helper rows, `batchMaxCounts[k:]` for helper dispatches and `batchMinCounts[k:]` for batches entirely on the helper. Subtract the latter two counts to get mixed batches.
* These are exact replay counts for the recorded selections and the same batch boundaries. They do not predict a new prompt. Older profiles can supply bounds, or exact counts for the recorded split. Missing histograms must never be interpreted as zeros.
* Keep the 64 most frequent same-row pairs per block and phase. Inspect raw support alongside Jaccard similarity and lift. A missing pair may have fallen below the export threshold. Keep rejected speculative work in compute counters, separate from committed-token statistics.

## Estimate a split locally

Use one private native snapshot per input from a real MXFP4 segment. The summaries contain demand information. Keep them private.

```sh
node tools/expert-inspect.mjs PROFILE.json --move 128
node tools/expert-inspect.mjs PROFILE.json --keep 32 --holdout OTHER.json --top 5 --json
node tools/expert-inspect.mjs PROFILE.json --move 64 --copy-gbps 100
```

Omit `--move` to sweep all 15 high-ID suffix sizes in units of 32. The owner keeps at least 32 experts. Counts refer to a specific block, phase and observed mix of widths. Changing these boundaries changes dispatch demand. JSON includes per-width counts, mixed batches and distinct helper touches. Older snapshots report conservative ranges using per-ID counts, available jobs per row and row width. Only the originally measured split can supply exact helper counts for those snapshots. The minimum job count with arbitrary IDs is the sum over the least selected experts at the same cardinality. It ignores hardware and layout constraints and uses hindsight.

The effective expert count is two raised to Shannon entropy in bits. A layer using many IDs with almost all traffic concentrated in a few of them will have a smaller effective count than its observed distinct count. `--keep` selects the hot-set budget. With a holdout, compare the fraction of selections captured by the first run's ranking on the second run against the second run's best ranking of the same size. Jensen-Shannon divergence ranges from zero for identical normalized distributions to one bit for disjoint support. Exclude repeated cumulative snapshots from comparisons and use the same model revision and representative inputs. A matching model family string alone cannot establish weight identity.

The pair view uses observed count, expected count under independence, lift, Jaccard and conditional frequency in both directions. It ranks the exported set by positive excess over expectation times `observed / (observed + 5)`. This heuristic discounts isolated coincidences. The input already favors common pairs. Top-k constraints and related rows violate statistical independence. A ranking is not a significance test.

### Memory and transfer estimates

For latent dimension D and expert hidden width W, the up and down matrices together occupy `2 × D × W × 17 / 32` MXFP4 bytes per expert. The two matrix products nominally cost `4 × D × W` operations per selection counting a multiply and add separately. This excludes routing, shared experts, activation functions and the projections into and out of latent space. `uniqueWeightBytesAcrossBatches` counts each touched ID once per batch. It describes a logical working set. Cache hits, rereads and memory layout determine actual memory traffic.

| Model | D | W | Bytes per expert | Operations per selection |
| --- | ---: | ---: | ---: | ---: |
| Nano | 768 | 4,096 | 3,342,336 | 12,582,912 |
| Flash | 1,536 | 7,168 | 11,698,176 | 44,040,192 |

For Flash, the current same-host HIP implementation reads the owner latents and selected IDs, expands both local and remote jobs, reads both sets of outputs and copies the merged result back to the owner. It stages 190,544 bytes per processed row even when the helper has no selected experts. The helper's share is 12,292 bytes per delegated job. Optional observation adds a separate 40-byte ID readback per row per observed block. These are host/device copies. They say nothing about WAN activation bytes. `--copy-gbps` is an assumed aggregate gigabits per second for a serialized transfer scenario. Overlap, simultaneous PCIe directions, synchronization and contention change elapsed time. No Nano HIP staging estimate is emitted because the live split path is Flash only.

## Placement and validation sequence

1. **Check the implementation.** Compare serial and concurrent segments, each with and without observation. Require identical outputs, logical expert counts, co-activation counts, reset and rejection recovery. Use separate uninstrumented timings in both execution orders. An overlap interval measures shared elapsed time on the device timeline, including waits.
2. **Estimate candidate cuts offline.** For each actual batch width and phase, sweep the Flash allocator's 32-expert increments. Compare freed MXFP4 weight bytes, helper calls, mixed batches and jobs. Model the current host-mediated copy path separately from hypothetical compact buffers. Nano cut estimates are hypothetical. The existing split implementation is Flash HIP only.
3. **Check transferability.** Select candidate hot experts on one workload. On another, compare the covered selections to the best equal-size set chosen with hindsight. Report sample counts, cutoff ties, divergence in bits and unmatched blocks. Synthetic replays are correctness tests. Use independent chat, code and document prompts for decisions.
4. **Prototype placement changes behind an explicit switch.** Retain contiguous layers for recurrent state and attention. Consider expert pools across blocks on the same machine first. Budget weight replicas, live KV/MTP, helper scratch, and transfer buffers against free memory or operator caps. Calibrate costs by measured kernels, card and shape. Include fan-out and the slowest required device in latency estimates. A rarely selected expert on a slow GPU can still stall most batches.
5. **Qualify before changing defaults.** Confirm the same logical selected IDs and reduction order, no extra replay after rollback, and no quality regression over varied prompts. Compare p50 and p95 with profiling disabled. Check allocation and link saturation under load and after device churn. Fail a request on lost in-flight state and replan between requests. Cross-site expert replication, new formats and live placement policy changes need separate review.

The commit contains the instrumentation, concurrent local execution and offline analysis. Automatic hot replicas, arbitrary cross-layer expert movement and cross-WAN expert dispatch remain future work.
