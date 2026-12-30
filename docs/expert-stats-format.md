# Reading a native expert profile

Each profiling-enabled native process writes a private JSON snapshot with `kind` equal to `moenet-expert-stats-v1`. Treat these files as sensitive. Routing frequencies can reveal properties of a workload, even without prompts or ordered token traces. Use a private directory owned by the local operator. Keep the files out of source control, public run reports and shared storage.

## Inspect a snapshot locally

Run these examples from the checkout with Node 22 or later. Each input is one private snapshot. Use your own filenames.

```sh
node tools/expert-profile.mjs results/local/card-a.json results/local/card-b.json
node tools/expert-profile.mjs --top 3 --json results/local/card-a.json
```

The offline command prints one summary per file in input order. JSON output is an array. It keeps files separate even if native device numbers match. Decode and routed timings retain their phase and batch width. The activation ranking combines widths within each block and phase. An expert counts as hot if it received at least twice the mean selections across all 512 experts. Unused means zero selections in this sample. Both labels are descriptive, especially for small samples. Neither determines placement.

`--top` selects 1 to 64 entries per ranking, default 5. The two rankings show the most frequently selected expert IDs and the strongest same-row pairs by absolute count, including repeat selections on speculative work. In JSON, `mostUsed` contains ID and count pairs, and `strongest` contains the two IDs followed by the count. The summary still contains private routing statistics. Do not publish it.

## Identify the run

Use `model`, `backend`, `arch`, `path`, `device` and `overlap` to distinguish profiles. The device is the process-local native ordinal. It can change across restarts or visibility settings. Map it to the physical GPU with the private inventory before comparing profiles. A split owner also has `helper` with the moved native block number, first delegated expert ID and helper device ordinal. Each worker contributes its own profile. A helper's counts live in the donor's block, so count each selection only once.

## Read the counters

| Collection | Grouped by | Measurements |
| --- | --- | --- |
| `batches` | Phase, row width | Completed decode calls, host `decodeMs` and `rolledBackRows` |
| `blocks` | Native block, phase, row width | Routing demand, helper dispatches and GPU `routedMs` |
| `coactivations` | Native block, phase | Exact unordered pair counts across batch widths |

`prefill` and `verify` indicate known prompt and output work. `inference` covers an unknown or mixed boundary. `warmup` identifies explicitly classified startup work. Keep workloads and phases separate when comparing demand. A rejected proposal still consumed GPU work. `rolledBackRows` counts the rollback observed when the next batch arrived. It cannot identify the rejected slots, and a discarded terminal suffix may have no following rollback.

In each block bucket, `count` counts batches, `rows` gives the width of each batch, and `activationCounts[e]` counts selections of logical expert `e` across the 512 possible IDs. Their sum equals `selections`. For target layers in Nano and Flash it also equals `count × rows × 10`. Divide `distinctExpertSum` by `count` for the mean number of distinct experts touched per batch. `helperSelections`, `helperRows` and `helperBatches` count delegated products, rows with any delegated product and batches requiring the helper. A high `helperBatches / count` can expose the link on nearly every batch even when `helperSelections / selections` is small.

Within one row, ten distinct expert IDs contribute 45 unordered pairs. `pairs` counts all such events, and `distinctPairs` counts distinct ID pairs. `top` contains at most 64 triples `[lowerID, higherID, count]`, sorted by descending count and then ascending IDs for ties. Pairs below the cutoff are omitted, so absence in this list says nothing about whether two experts ever ran together. Cross-row and cross-layer relationships are excluded.

Both timing objects contain `sum`, `mean`, `min`, `max`, `p50` and `p95` in milliseconds. Percentiles are upper estimates from a fixed histogram with eight buckets per octave, capped at the maximum observation. The decode interval covers the host call into the backend. Routed event intervals can include fusion, waiting and helper traffic. Concurrent windows can overlap other GPU work. Compare decode wall time at matching input shapes and use routed intervals for diagnosis. Adding windows to decode time would double-count work.

## Snapshot lifecycle

Counters accumulate for the process lifetime. A writer thread consumes completed batches from a queue capped at 32. If the queue fills, the producer waits rather than dropping observations. The writer updates a single file by replacing a temporary file after roughly two seconds idle, every 30 seconds during sustained activity and on a clean close. Forced termination can lose pending observations. Read the latest snapshot once. For comparisons of two snapshots of the same process, subtract additive counters only. Quantiles and the truncated pair list cannot be subtracted.

The writer stores only observed combinations. Pair counters need about one MiB of host memory per observed block and phase shared by all widths. Each pair count is a 64-bit integer. Neither host counter storage nor the file format grows with context length.

## Compare GPU service times in ordinary run reports

Use the shared `moenet-run-report-v1` files from Nano or Flash. This works offline on existing reports, including Vulkan, CUDA, HIP, SYCL and Metal workers. No expert profiling flag is required.

```sh
node tools/expert-service.mjs results/local/baseline.json results/local/candidate.json
node tools/expert-service.mjs --json results/local/candidate.json
```

Each input produces a separate table in order, or one entry in the JSON array. Site and worker numbers belong to that run. Match them against the placement before comparing cards. Compare like workloads, phases, row counts and group assignments. A group here means one assigned routed layer.

The command validates the report and recomputes statistics from each worker’s recorded service intervals. It shows the mean, median and 95th percentile in milliseconds per batch and per assigned group. Service includes the local worker pipe, backend work and any extra blocks on that stage. It measures elapsed time, so it cannot establish GPU utilization or the cost of a single expert. Per-group values divide the interval by the assigned count, including any fixed overhead.

`prefill` and `verify` use the coordinator’s prompt length when available. Unknown or mixed boundaries use `inference`. Sample counts show usable intervals over retained batches in each bucket. Missing and negative intervals are excluded. Zero is a valid measurement. A partial report flags missing sites, incomplete tables, sequence gaps, unmatched batches or missing service times. Gaps may already be explained by omitted batches. Avoid adding those counts together.

A dash or JSON `null` means the measurement is unavailable. Per-group values are suppressed when the site has incomplete or unmatched batches, the bucket lacks samples, the group count is unknown or inconsistent, or the card delegates or receives split experts. Other sites can still show results if their own measurements are complete. The output excludes prompts, filenames, addresses and run identifiers.
