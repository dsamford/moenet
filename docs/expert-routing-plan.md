# Nano and Flash expert routing experiment

The model's router remains authoritative. Counting alone leaves weight placement unchanged. An optional coordinator policy uses the measured workload to place whole layers and, where supported, a suffix of Nano or Flash experts on another local HIP, CUDA or Intel SYCL device. [Coordinator totals](expert-coordinator.md) require local operator opt-in. Detailed profiles stay on the host unless an operator supplies them privately to the planner.

## Placement before inference

See the [resident optimizer guide](resident-experts.md) for the opt-in implementation, deployment limits and configuration.

The design target is a stable, preloaded map from each logical expert to one or more physical GPU locations. Separate the two decisions.

* **When admitting a model**, choose where the weights live. Reserve memory and load or verify all assigned weights before the first activation. Reuse a compatible resident plan across requests. Track the model digest, device identities, kernel support and memory reservations with the plan.
* **During inference**, the model chooses its top-k as usual. Group the selected work by resident destination, dispatch the required rows and combine the results in the original logical order. A replica can serve an assignment if it already holds the identical weights. Count each logical selection once. Warming links does not require sending unselected experts any activation data.

There is no periodic expert migration. A change in demand can inform the next placement. It does not trigger a weight transfer during a prompt. Replan at an admission boundary when the operator requests it, a device joins or leaves, a memory reservation changes, or sustained measurements justify a different layout. Retain the existing layout when it still fits and a change has no demonstrated benefit. A lost device with live state requires explicit request recovery. Never silently skip a selected expert.

### Choosing a resident layout

1. Start with the existing automatic layer plan. Keep attention, recurrent state and KV with their owners. For each GPU, subtract decoder, draft, context, workspace, transfer buffers and headroom from the usable free memory, subject to any operator limit. Charge every physical copy. Check the resulting peak at the requested context and row widths.
2. Profile the actual device and path. Measure expert service time by batch shape for prefill and verification, effective weight-read bandwidth, concurrent compute and queue delay. Measure each candidate link in both directions for small-batch latency, usable bandwidth and contention. Use observed service time when available. For an unmeasured shape, the larger of weight bytes divided by memory bandwidth and operations divided by compute rate is only a lower bound. Do not add that bound to measured kernel time.
3. Estimate demand from representative independent prompts. Preserve batch boundaries, phase, speculative work and co-activation. Keep frequently co-selected groups close when this removes a transfer. A slower card can hold rare experts from several layers if their combined working set fits and the time spent waiting for them stays within budget. Evaluate the **fraction of batches that touch the card** as well as its share of products.
4. Compare feasible plans on the critical path. Include gather, transfer, queue, service, return and ordered reduction. Account for overlap using the slowest required parallel branch and add serialized dependencies, including contention on a shared bus. Prefer local placement. Price any proposed inter-site dependency with the measured round trip and payload sizes for the chosen format. A peer link by itself does not make remote per-layer dispatch economical.
5. Compare whole layers against a small number of larger splits at equal memory relief. Include a 256-expert half-layer as a candidate where supported. Keep replicas only when a measured benefit or explicit availability requirement justifies their memory. Validate on held-out prompts with p50 and p95 latency, prefill throughput, output quality, rollback, peak memory and traffic. A periodic popularity reshuffle is an offline comparison only.

Nano and Flash can place a contiguous suffix of experts on a compatible local HIP, CUDA or SYCL helper at load time. `--move` below evaluates a hypothetical split offline. The [exact policy](expert-pools.md) supports multiple layers, arbitrary IDs and multiple local helpers. Selecting replicas remains separate work. The Linux shared-memory path in #47 passes batches between consecutive local workers. It does not relocate expert weights.

The opt-in allocator uses native counts to score supported ranges and hardware-compatible Nano and Flash splits. The existing [placement search](../tools/placement-search.mjs) and [expert balance simulator](../tools/expert-balance.mjs) can compare alternative ownership rules offline. Treat simulated rankings as proposals. Score only layouts that the live allocator can represent. Use a fixed owner/helper cut per pair across prefill and generation and evaluate it on held-out workloads. Keep the prior feasible assignment on a tie.

### Integrating explicit expert sets

The [pool experiment in #52](https://github.com/dsamford/moenet/pull/52) proposes local lists of expert IDs. These lists need an admission step before they can replace a suffix.

1. Price each candidate against the IDs it actually delegates. A suffix histogram gives exact batch counts only for that suffix. For a different set, measure distinct weights, jobs and the fraction of batches needing each helper at each width. Include transfer setup, traffic even on misses and simultaneous work on the helper. Keep ordered selections local.
2. Let the automatic planner choose the lowest expected round cost among feasible candidates. Prefer the current placement within measurement uncertainty. If no placement exists yet, favor fewer split blocks and preserve scarce fast capacity on a tie. Card speed alone cannot determine whether the helper will stall a batch.
3. Bind the chosen mapping to the model, placement revision, owner, native block, helper backend and PCI identity, exact ID set and memory reservation. Verify the entire assignment locally before opening helpers. Account separately for packed weights, tables, workspace and peak loading buffers. A stale list requires new admission.
4. Report actual helper touches and bytes against that mapping. Check isolated and shared-memory sessions, rejected drafts, interrupted requests, and whole-answer quality on mixed backends. Repeat on independent prompts before changing defaults.

## Counter interface for collaborators

Use the [native profile format](expert-stats-format.md) and [execution guide](expert-execution.md). There are two existing data sources.

1. The ordinary shared report carries worker processing, service and queue times by site, GPU and batch. Use `tools/expert-service.mjs` for all backends.
2. The optional native observer captures top-k IDs on supported native backends, including speculative rows. The host writer aggregates them per local worker. Use `tools/expert-profile.mjs` for Nano and Flash. Only an opted-in worker with stream support may send aggregate counts to the coordinator. Do not put IDs, pair lists, per-token traces, usernames, paths or addresses into shared reports.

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
node tools/expert-inspect.mjs TRAIN.json --move 128 --holdout FRESH.json
node tools/expert-inspect.mjs PROFILE.json --keep 32 --holdout OTHER.json --top 5 --json
node tools/expert-inspect.mjs PROFILE.json --move 64 --copy-gbps 100
```

Omit `--move` to sweep all 15 high-ID suffix sizes in units of 32. The owner keeps at least 32 experts. Counts refer to a specific block, phase and observed mix of widths. Changing these boundaries changes dispatch demand. JSON includes per-width counts, mixed batches and distinct helper touches. Older snapshots report conservative ranges using per-ID counts, available jobs per row and row width. Only the originally measured split can supply exact helper counts for those snapshots. The minimum job count with arbitrary IDs is the sum over the least selected experts at the same cardinality. It ignores hardware and layout constraints and uses hindsight.

The effective expert count is two raised to Shannon entropy in bits. A layer using many IDs with almost all traffic concentrated in a few of them will have a smaller effective count than its observed distinct count. `--keep` selects the hot-set budget. With a holdout, compare the fraction of selections captured by the first run's ranking on the second run against the second run's best ranking of the same size. Jensen-Shannon divergence ranges from zero for identical normalized distributions to one bit for disjoint support. Exclude repeated cumulative snapshots from comparisons and use the same model revision and representative inputs. A matching model family string alone cannot establish weight identity.

The pair view uses observed count, expected count under independence, lift, Jaccard and conditional frequency in both directions. It ranks the exported set by positive excess over expectation times `observed / (observed + 5)`. This heuristic discounts isolated coincidences. The input already favors common pairs. Top-k constraints and related rows violate statistical independence. A ranking is not a significance test.

### How often would the helper be needed?

Read `jobFraction` alongside `batchFraction`. The former counts products. The latter counts batches that select at least one helper expert, including when local work could hide the wait. A four-row batch contains 40 selections. In the regression fixture, 200 of 4,000 products go to the helper (5%) across 88 of 100 batches (88%). Those fractions are compatible. With independent selections and a 5% chance per selection, the probability of at least one hit would be `1 − 0.95^40 ≈ 87.1%`. Actual model selections are correlated. Use measurements or bounds for decisions.

For each native block and phase, `--holdout` fixes two rankings using only the first profile, pooling widths. It then scores all three layouts at the same memory budget on the second profile, using that profile's batch sizes.

| Holdout field | Experts retained on the owner | What the helper receives |
| --- | --- | --- |
| `byId` | Lowest IDs | Current high-ID suffix |
| `byPopularity` | Highest total products | Least selected experts in the first run |
| `byBatchPresence` | Highest number of distinct batches, then highest products | Experts touched in fewer batches. Requires batch presence in the first run |

Remaining ties favor lower IDs. The report flags cutoff ties and how many assigned helper IDs were absent from the first sample. Compare the first run's optimistic `minimumJobFraction` with `holdout.byPopularity.jobFraction`. The latter can exceed the ordinary ID split. These two alternative rankings are offline hypotheses. Neither rewrites weights or changes the model's choices.

Job counts are exact for all three layouts. If available, summing `batchPresence` also gives the exact number of distinct expert touches across batches. Two experts in one batch count as two touches but only one dispatch. For arbitrary sets, the number of affected batches is at least the largest individual presence and at most the sum of presences capped by total batches. Row counts and width tighten those bounds. The mixed count is owner batches plus helper batches minus total batches. Existing ID histograms remain exact only for the original suffix membership. Never sort an ID histogram into a new order. For tighter measurements, freeze the candidate membership before the next run, then count one local boolean per affected batch and side during collection. This needs no retained row trace.

### How much divergence could sampling explain?

`chanceJsBits` estimates the Jensen–Shannon divergence expected if we pooled the observed rows and randomly reassigned them to the two windows at their original sizes. An expert can occur only once in a row. Given A and B rows and m pooled uses of that expert, its first-window count follows a hypergeometric distribution with population A+B, m successes and A draws. Sum the expected divergence contributions over IDs. Linearity permits co-activation within a row. The calculation uses adjacent probabilities around the mode, with negligible tails truncated and a work limit. If the limit is exceeded, the estimate is unavailable.

`excessJsBits` is observed minus expected and can be negative. A value near zero is consistent with sampling noise. Related prompt rows, repeated MTP guesses and changes in batch mix may violate exchangeability. The mean alone gives no significance threshold. Rankings depend on the joint distribution, so the tool does not infer expected top-set overlap from marginals. A warning appears below 20 selections per expert on average in either run (1,024 rows at top-10 of 512). Larger samples can still be biased.

Use separate runs, check workload categories independently and keep model digests aligned. The CLI rejects duplicate parsed files even when renamed or reformatted. The comparison rejects a shared `runId` or mismatched `modelSha256` when those fields are present. The existing recorder does not yet emit these fields. With older profiles the reader warns that provenance cannot be verified. Distinct filenames alone cannot establish independence.

See [Colibri and Moenet](expert-placement-colibri.md) for how batch use, memory capacity and link costs should inform the next experiments.

### Memory and transfer estimates

For latent dimension D and expert hidden width W, the up and down matrices together occupy `2 × D × W × 17 / 32` MXFP4 bytes per expert. The two matrix products nominally cost `4 × D × W` operations per selection counting a multiply and add separately. This excludes routing, shared experts, activation functions and the projections into and out of latent space. `uniqueWeightBytesAcrossBatches` counts each touched ID once per batch. It describes a logical working set. Cache hits, rereads and memory layout determine actual memory traffic.

| Model | D | W | Bytes per expert | Operations per selection |
| --- | ---: | ---: | ---: | ---: |
| Nano | 768 | 4,096 | 3,342,336 | 12,582,912 |
| Flash | 1,536 | 7,168 | 11,698,176 | 44,040,192 |

For both models, the current same-host HIP implementation reads the owner latents and selected IDs, expands both local and remote jobs, reads both sets of outputs and copies the merged result back to the owner. It stages 95,312 bytes per Nano row and 190,544 bytes per Flash row even when the helper has no selected experts. The helper's share is 6,148 bytes per Nano job and 12,292 bytes per Flash job. Optional observation adds a separate 40-byte ID readback per row per observed block. These are host/device copies. They say nothing about WAN activation bytes. `--copy-gbps` is an assumed aggregate gigabits per second for a serialized transfer scenario. Overlap, simultaneous PCIe directions, synchronization and contention change elapsed time.

`helperInput` isolates the host-to-helper copy. `expandedBytes` charges one FP32 latent and a 32-bit expert ID per job. The hypothetical `indexedBytes` charges one latent per affected row and two 32-bit indices per job. A row selecting just one helper expert would cost four extra bytes with indexing. These input estimates exclude headers, output products, gather costs and the rest of host staging. No new wire format is enabled.

## Placement and validation sequence

1. **Check the implementation.** Compare serial and concurrent segments, each with and without observation. Require identical outputs, logical expert counts, co-activation counts, reset and rejection recovery. Use separate uninstrumented timings in both execution orders. An overlap interval measures shared elapsed time on the device timeline, including waits.
2. **Estimate candidate cuts offline.** For each actual batch width and phase, sweep the 32-expert increments supported by both allocators. Compare freed MXFP4 weight bytes, helper calls, mixed batches and jobs. Model the current host-mediated copy path separately from hypothetical compact buffers. See [resident placement](resident-experts.md) for the opt-in Nano and Flash HIP paths.
3. **Check transferability.** Select candidate hot experts on one workload. On another, compare the covered selections to the best equal-size set chosen with hindsight. Report sample counts, cutoff ties, divergence in bits and unmatched blocks. Synthetic replays are correctness tests. Use independent chat, code and document prompts for decisions.
4. **Prototype placement changes behind an explicit switch.** Retain contiguous layers for recurrent state and attention. Consider expert pools across blocks on the same machine first. Budget weight replicas, live KV/MTP, helper scratch, and transfer buffers against free memory or operator caps. Calibrate costs by measured kernels, card and shape. Include fan-out and the slowest required device in latency estimates. A rarely selected expert on a slow GPU can still stall most batches.
5. **Qualify before changing defaults.** Confirm the same logical selected IDs and reduction order, no extra replay after rollback, and no quality regression over varied prompts. Compare p50 and p95 with profiling disabled. Check allocation and link saturation under load and after device churn. Fail a request on lost in-flight state and replan between requests. Cross-site expert replication, new formats and live placement policy changes need separate review.

The commit contains the instrumentation, concurrent local execution and offline analysis. Automatic hot replicas, arbitrary cross-layer expert movement and cross-WAN expert dispatch remain future work.
