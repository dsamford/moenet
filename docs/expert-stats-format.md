# Reading a native expert profile

Each profiling-enabled native process writes a private JSON snapshot with `kind` equal to `moenet-expert-stats-v1`. Treat these files as sensitive. Routing frequencies can reveal properties of a workload, even without prompts or ordered token traces. Use a private directory owned by the local operator. Keep the files out of source control, public run reports and shared storage.

For the separate opt-in per-request summary, see [coordinator totals](expert-coordinator.md). Native profiles can omit timing or pair data. The readers treat missing measurements as unavailable and suppress rankings when a snapshot declares `complete: false` or reports dropped batches. The stability tool recognizes `runId` and `modelSha256`, and accepts the earlier `run` and `modelDigest` aliases. Copies of a run cannot establish independent validation.

## Inspect a snapshot locally

Run these examples from the checkout with Node 22 or later. Each input is one private snapshot. Use your own filenames.

```sh
node tools/expert-profile.mjs results/local/card-a.json results/local/card-b.json
node tools/expert-profile.mjs --top 3 --json results/local/card-a.json
```

The offline command prints one summary per file in input order. JSON output is an array. It keeps files separate even if native device numbers match. Decode and routed timings retain their phase and batch width. The activation ranking combines widths within each block and phase. For a real layer, compare each ID's count with the mean across all 512 experts. Hot means at least twice the mean. Cold means at least one selection and at most half the mean. Unused means zero observed selections. When the mean is below two, no observed expert can qualify as cold. These are descriptive labels for this sample. They do not determine placement. The small checker uses four of 96 synthetic experts and the larger checker uses ten of 24.

`--top` selects 1 to 64 entries per ranking, default 5. The rankings include repeat selections on speculative work. In JSON, `mostUsed` and `coldest` contain ID and count pairs, and `strongest` contains two IDs followed by the count. Each block's `devices` attributes disjoint ranges of expert IDs to the owner and any same-host HIP helper. Use the same block-wide mean for both ranges. The summary still contains private routing statistics. Do not publish it.

The `coactivation` summary shows the number of pairs and events covered by the exported list, whether it is truncated and the two device ordinals for each top pair. Jaccard similarity divides rows selecting both IDs by rows selecting at least one of them. Look at the count as well. A pair observed together once can score 1.0 without supporting a placement decision.

## Identify the run

Use `model`, `backend`, `arch`, `path`, `device` and `overlap` to distinguish profiles. The device is the process-local native ordinal. It can change across restarts or visibility settings. Map it to the physical GPU with the private inventory before comparing profiles. A split owner also has `helper` with the moved native block number, first delegated expert ID and helper device ordinal. Each worker contributes its own profile. A helper's counts live in the donor's block, so count each selection only once.

`runId` is random for each process, and `startedAt` and `updatedAt` are its start and the time of the snapshot, in milliseconds since 1970. `modelSha256` is the digest that the launcher passed in `MNB_MODEL_SHA256`, or `null`. `layers` lists every block of the worker with its number in the model. A block without routed experts has `experts` 0. `fingerprint` is made from the name, type and size of each tensor and up to 8 KiB of its data. Different values mean different weights. Equal values are a good sign, not a proof. `notCounted` names the draft model, whose work is in none of the counts.

## Read the counters

| Collection | Grouped by | Measurements |
| --- | --- | --- |
| `batches` | Phase, row width | Completed decode calls, host `decodeMs` and `rolledBackRows` |
| `blocks` | Native block, phase, row width | Routing demand, helper dispatches, GPU `routedMs` and optional `mainMs` and `overlapMs` |
| `coactivations` | Native block, phase | Exact unordered pair counts across batch widths |

`prefill` and `verify` indicate known prompt and output work. `inference` covers an unknown or mixed boundary. `warmup` identifies explicitly classified startup work. Keep workloads and phases separate when comparing demand. A rejected proposal still consumed GPU work. `rolledBackRows` counts the rollback observed when the next batch arrived. It cannot identify the rejected slots, and a discarded terminal suffix may have no following rollback.

In each block bucket, `count` counts batches, `rows` gives the width of each batch, and `activationCounts[e]` counts selections of logical expert `e` across the 512 possible IDs. Their sum equals `selections`. For target layers in Nano and Flash it also equals `count × rows × 10`. Divide `distinctExpertSum` by `count` for the mean number of distinct experts touched per batch. `helperSelections`, `helperRows` and `helperBatches` count delegated products, rows with any delegated product and batches requiring the helper. A high `helperBatches / count` can expose the link on nearly every batch even when `helperSelections / selections` is small.

Within one row, ten distinct expert IDs contribute 45 unordered pairs. `pairs` counts all such events, and `distinctPairs` counts distinct ID pairs. `top` contains at most 64 triples `[lowerID, higherID, count]`, sorted by descending count and then ascending IDs for ties. Pairs below the cutoff are omitted, so absence in this list says nothing about whether two experts ever ran together. Cross-row and cross-layer relationships are excluded.

New profiles also include `batchPresence`, `rowMaxCounts`, `batchMaxCounts` and `batchMinCounts` for each block, phase and width. Together they cost 16 KiB of host counters per observed bucket. See [split estimation and workload stability](expert-routing-plan.md#estimate-a-split-locally) for exact definitions, legacy bounds and usage.

Each timing object contains `sum`, `mean`, `min`, `max`, `p50` and `p95` in milliseconds. Percentiles are upper estimates from a fixed histogram with eight buckets per octave, capped at the maximum observation. The decode interval covers the host call into the backend. Routed event intervals can include fusion, waiting and helper traffic. Concurrent windows can overlap other GPU work. Compare decode wall time at matching input shapes and use routed intervals for diagnosis. Adding windows to decode time would double-count work.

## Choose what to record

The worker reads two switches, both on by default. With `MNB_EXPERT_TIMING=0` it creates no timing events on the card, and blocks have no `routedMs`, `mainMs` or `overlapMs`. With `MNB_EXPERT_PAIRS=0` it counts no pairs, `pairs` is `false` and `coactivations` is empty. The expert counts are the same either way.

The SYCL and Metal backends return the experts without times, so their blocks never have these three fields. Vulkan workers write no profile.

## Read streams and totals

`blocks` counts by batch. Two more lists follow single rows, because only a row can be kept or taken back.

* `totals` covers every stream since the model was loaded.
* `streams` holds the running stream and up to four before it, numbered from 1 per process. `open` says whether more rows can follow. It can't tell a finished answer from a lost connection. `promptTokens` and `finalPosition` are `null` when the worker doesn't know them.

Both consist of entries per block and phase:

| Field | Meaning |
| --- | --- |
| `evaluatedRows`, `evaluated[e]` | Rows that the cards computed, and how many of them selected expert `e`. This is the load. |
| `keptRows`, `kept[e]` | Rows that stayed in the text. |
| `undecidedRows` | Rows that a rollback can still reach or that ended with unknown status. Bounded by the rollback window per stream and block. Lifetime totals can exceed it. |

Rejected rows are `evaluatedRows - keptRows - undecidedRows`. The sum of `evaluated` is `evaluatedRows` times the experts per row, and `kept` works the same way. The phase is `prefill` for a row inside the prompt, `verify` after it and `inference` if the prompt length is unknown. A batch across the end of the prompt is divided here, but stays one `inference` batch in `blocks`. Warm-up is in neither list. A stream is `complete` only if none of its batches was left out.

A stream starts with a batch at position 0. The last rows of a stream then stay undecided, and a short warm-up looks like a stream. A launcher that sets `MNB_EXPERT_FRAMES=1` can mark the streams instead. The worker prints `MOENET_GPU_EXPERT_FRAMES 1` when it is ready for the marks. A mark takes the place of a batch header on standard input and gets no reply. Its four little-endian uint32 fields are `0x31535845`, kind (1 for start or 2 for end), prompt length or final position, and zero. A zero value means unknown for either kind. Everything outside a marked stream counts as warm-up. An impossible final position, including one inside a known prompt, leaves the last rows undecided.

## Snapshot lifecycle

Counters accumulate for the process lifetime. A counting thread consumes completed batches from a queue capped at 32. The model never waits for it. If the queue is full, the batch is left out, `droppedBatches` counts it and `complete` becomes false. A second thread atomically publishes changed data on a two-second target interval during sustained activity and on a clean close. Slow storage can delay publication. If a write fails, the worker warns once, keeps counting and tries again with the next snapshot. `complete` is also false if counting itself had to stop. Forced termination can lose changes since the last successful write. Read the latest snapshot once. For comparisons of two snapshots of the same process, subtract additive counters only. Quantiles and the truncated pair list cannot be subtracted.

The writer stores only observed combinations. Pair counters need about one MiB of host memory per observed block and phase shared by all widths. Each pair count is a 64-bit integer. Neither host counter storage nor the file format grows with context length.

## Compare GPU service times in ordinary run reports

Use the shared `moenet-run-report-v1` files from Nano or Flash. This works offline on existing reports, including Vulkan, CUDA, HIP, SYCL and Metal workers. No expert profiling flag is required.

```sh
node tools/expert-service.mjs results/local/baseline.json results/local/candidate.json
node tools/expert-service.mjs --json results/local/candidate.json
```

Each input produces a separate table in order, or one entry in the JSON array. Site and worker numbers belong to that run. Match them against the placement before comparing cards. Compare like workloads, phases, row counts and group assignments. A group here means one assigned routed layer.

The command validates the report and recomputes statistics from each worker’s recorded service intervals. It shows the mean, median and 95th percentile in milliseconds per batch and per assigned group. Service includes the local worker pipe, backend work and any extra blocks on that stage. GPU worker and queue intervals have separate sample counts. Missing GPU or queue values stay unavailable. A GPU worker interval includes host checks and synchronization. It cannot establish GPU utilization or the cost of a single expert. Per-group values divide the service interval by the assigned count, including any fixed overhead.

`prefill` and `verify` use the coordinator’s prompt length when available. Unknown or mixed boundaries use `inference`. Sample counts show usable intervals over retained batches in each bucket. Missing and negative intervals are excluded. Zero is a valid measurement. A partial report flags missing sites, incomplete tables, sequence gaps, unmatched batches or missing service times. Gaps may already be explained by omitted batches. Avoid adding those counts together.

A dash or JSON `null` means the measurement is unavailable. Per-group values are suppressed when the site has incomplete or unmatched batches, the bucket lacks samples, the group count is unknown or inconsistent, or the card delegates or receives split experts. Other sites can still show results if their own measurements are complete. The output excludes prompts, filenames, addresses and run identifiers.
