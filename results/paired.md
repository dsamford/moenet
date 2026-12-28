# Nano on Windows and WSL2

> Historical measurements from the earlier CPU and cache implementation. See the [subsequent native correctness checks](native.md) for the shared CPU profile, sharded state and short-prompt recovery results.

[How to reproduce](../docs/paired.md) · [Paired times](paired-comparisons.csv) · [Requests](paired-requests.csv) · [Summary](paired-summary.csv) · [Native Linux diagnostics](paired-linux.csv)

The direct route **cut coordinator traffic by 75%**. With workers alternating between Windows and WSL2 it saved almost no traffic across the VM boundary. Compact averaged **158.30 seconds** and direct **168.21 seconds**. The route that ran second won each pair, so these timings do not establish a consistent speed advantage. All eight measured requests matched the local reference when both services used the same Windows CPU build. The native Linux and Windows mix failed exact parity on both routes.

## Experiment

A Windows coordinator ran the pinned Mistral 5 Nano target with its learned prediction head. Four mutually authenticated worker services handled seven expert layers each. W0 and W2 ran on Windows, W1 and W3 inside Ubuntu-D on WSL2. Every request traversed all 28 expert layers. The two environments shared one machine and CPU. The AMD device stayed disabled.

The [fictional transit handover](../tools/paired-long.json) contains 48 dispatches and three recovery words, placed near the beginning, middle and end. The input tokenized to **2,174 tokens**. It required 34 prefill batches with a final width of 62. Generation was capped at 48 tokens. The [local greedy and responsive controls](paired-local.json) both began with **ORCHID, LANTERN, COPPER**, in the correct order. The cap ended the follow-up note mid-sentence. The task measures retrieval and inference equivalence on one document, with no claim of general long-context quality.

The link probes and model frames traveled over real TCP and mutual TLS, including Windows–WSL2 NAT. No synthetic delays were added. This tests deployment across OS boundaries. It does not exercise independent residential routers, ISP uplinks, geographic propagation, packet loss or unrelated machines.

## Link measurements

Each direction has 200 timed echo samples and five 32 MiB throughput samples after warmup. These are application-level timings including TLS and scheduling. W2 initiates the middle connection, then receives residuals from W1. The table reports the direction used in inference.

| Path | Median RTT | p95 RTT | Median payload throughput |
|---|---:|---:|---:|
| W0 → W1 | 0.696 ms | 1.753 ms | 3.03 Gbps |
| W1 → W2 | 0.479 ms | 0.881 ms | 1.34 Gbps |
| W2 → W3 | 0.579 ms | 0.913 ms | 3.17 Gbps |

The [raw samples](paired-links.json) include coordinator links and same-OS controls. The [per-edge medians](paired-observed.json) initialize the responsive controller. The [pooled estimates](paired-paths.json) are retained only for comparison. Actual packet rates are unconstrained.

## Paired inference

The first short test found a numerical difference between native CPU backends. To isolate routing with matching arithmetic, the strict pairs use the Windows CPU binary on all four workers. The WSL services launch it through interoperability. Their process pipes cross the VM boundary in addition to the authenticated sockets. The socket byte counts below exclude those local process pipes. These runs establish output equivalence for that configuration. The next section reports the native Linux compute trials separately.

| Pair | First route | Compact | Direct | Time saved by direct |
|---:|---|---:|---:|---:|
| 1 | Compact | 163.39 s | 149.11 s | +14.28 s |
| 2 | Direct | 149.51 s | 184.34 s | −34.84 s |
| 3 | Compact | 176.69 s | 175.07 s | +1.62 s |
| 4 | Direct | 143.61 s | 164.33 s | −20.72 s |

| Metric per request | Compact | Direct |
|---|---:|---:|
| Time to first token | 147.10 s | 155.09 s |
| Remaining 47 tokens | 11.20 s | 13.12 s |
| Total | 158.30 s | 168.21 s |
| Median total | 156.45 s | 169.70 s |
| Residual traffic | 657.22 MB | 410.76 MB |
| Coordinator residual traffic | 657.22 MB | 164.30 MB |
| Cross-OS residual traffic | 328.61 MB | 328.61 MB |

Direct averaged 6.3% longer. Most of the elapsed time went to the first token. Compact decoded the remaining tokens faster in every pair. Direct reduced total residual traffic by 37.5% and carried an additional 8,160 diagnostic bytes per request on average. All MB values are decimal.

**Parity passed on 384 of 384 generated positions**, including the token ID and SHA-256 digest of the full FP32 target logit vector at each position. Compact accepted 119 of 149 proposals and direct accepted 120 of 150. Both discarded 30 rows across their measured requests. Each route also matched a separate 14-token forced recovery probe. The probe accepted zero, one, two and three proposed tokens in successive width-three batches, then finished with a width-two batch. Warmups and probes are outside the averages.

Both distributed graphs stayed loaded together. Each ran one untimed full-prompt warmup. The [schedule](paired-order.json) alternated the first route and serialized model execution. The [compact](paired-compact.json) and [direct](paired-direct.json) reports retain all token IDs, FP32 logit fingerprints and worker counters. One run per input was used for the standalone local controls. Local greedy took 149.04 s and local responsive MTP took 121.58 s. These controls were recorded separately from the paired timings.


## Native Linux arithmetic

The [109-token native smoke test](paired-native-direct.json) reproduced all 32 generated token IDs. None of its 32 FP32 target logit hashes matched the Windows greedy control. The [interop smoke test](paired-interop-direct.json) matched both tokens and all hashes. A hash difference identifies an arithmetic discrepancy and says nothing about its magnitude.

Two more pairs used Linux-native W1 and W3. [Compact](paired-linux-compact.json) and [direct](paired-linux-direct.json) agreed with one another at all 48 positions, including all target logit hashes, across all four requests. Both failed exact local parity. Each reproduced 46 of 48 token IDs, the first 24 consecutively. At positions 25 and 38, counted from one, the native mix generated “had” where local inference generated “recorded.” All three retrieval words were still correct. **Zero of 192** target logit fingerprints matched the Windows greedy control.

| Native CPU mix | Pair 1 | Pair 2 | Mean | Matching IDs | Matching logit hashes |
|---|---:|---:|---:|---:|---:|
| Compact | 214.66 s | 198.51 s | 206.59 s | 92/96 | 0/96 |
| Direct | 221.38 s | 174.46 s | 197.92 s | 92/96 | 0/96 |

These are [diagnostic timings](paired-linux-requests.csv) only. The [native schedule](paired-linux-order.json) used one full warmup per route and alternated the order. The runner returned a failure status and suppressed speedup versus greedy for each divergent request.

A separate [same-shard comparison](paired-arithmetic.json) sent the same three synthetic FP32 rows through W1 on each native build with the same SHA-256-verified weights, outside the distributed path. All 27,648 output components differed bitwise. The root mean squared difference was 0.0952, the maximum absolute difference 1.3902 and the L2 norm of the difference was 10.31% of the Windows output norm. The discrepancy can occur without the network or drafter. This fixture does not identify a specific faulty kernel or measure the logits' numerical error. Keep the two builds in separate arithmetic groups for exact comparisons. An operation-by-operation comparison on the first diverging segment is the next diagnostic.

## What actually crossed the network

For identical batches, the direct route drops three of eight application transfers and six of eight coordinator transfers. With alternating placement **both routes still cross the VM boundary four times per sweep**. The removed transfers were Windows-local. Worker-to-worker traffic replaces much of the original client traffic.

Each raw transfer has a 16-byte header plus 36,864 bytes per token row. For this prompt, before decoding, the compact route moved 641.14 MB of residuals and the direct route moved 400.71 MB. Both moved **320.57 MB of residuals across the OS boundary**. Direct also carried 5,440 bytes of measurement records. Totals exclude TLS overhead, initial handshakes, model loading and local process pipes. The two modes may verify different numbers of rows while still emitting identical text.

For a two-site deployment, placing neighboring segments together would reduce the direct path to two crossings per sweep. That is a placement prediction. The measured runs deliberately alternate workers to exercise every peer link.

## Million-token capacity

The [Mistral model card](https://docs.mistral.ai/models/model-cards/mistral-5-nano) describes a one-million-token window. The pinned GGUF declares **1,048,576 positions**. The runtime now accepts that ceiling and negotiates a common capacity. The [tokenizer check](paired-tokenizer.json) counted the entire window using synthetic text. With 48 tokens reserved for output it accepted a budget of 1,048,528 prompt tokens and rejected 1,048,529. Tests covered the new position format above 65,535, rollback across that boundary and all 16,384 prefill frames.

A [native WSL CPU worker](paired-window.json) initialized a 1,048,576-position context using the pinned W1 shard. The worker required the engine to return the requested capacity before signaling readiness. Initialization took 42.57 s. Peak resident memory was **16.72 GiB**, including 6.38 GiB of shared memory mappings. The process reported 10.33 GiB of anonymous resident memory after execution. Peak resident usage with a populated history could be higher.

The worker processed 64 synthetic residual rows, then four more. It rolled back three rows and evaluated position 65. A reset and clean 64 + 1 + 1 row replay produced the same residual hash at position 65. This check reached a maximum prefix of 68 rows and generated no text. End-to-end generation and parity at a million tokens remain unverified. The timed 2,174-token trials used a 4,096-position window.

The compact loader removes unassigned weights, while the pinned engine still allocates target cache structures for the full trunk in each process. At full capacity the FP16 attention and indexer data alone are estimated at 10 GiB per target context, from eight layers × (512 + 128) values × 2 bytes × 1,048,576 positions. A coordinator and four workers could therefore require roughly 50 GiB of these caches before weights, MTP, recurrent state and temporary buffers. Restricting cache allocation to the layers that each process executes would be the next memory optimization. Preserve global layer numbers and retest rollback and exact logits.

A full prompt leaving 48 generation positions requires about 309.23 GB of raw residuals for compact and 193.27 GB for direct. Both would move 154.61 GB of residuals over the alternating two-site boundary. These projections use the frame dimensions.

### Projected prefill link time

These [link-only estimates](paired-capacity.csv) use symmetric links, one-way propagation of half the stated RTT and store-and-forward serialization. They include direct diagnostics and exclude compute, contention, congestion control and losses. No projected times are mixed into the observed benchmarks.

| Prompt | Rate and RTT | Two sites, compact | Two sites, direct | Five distinct sites, compact | Five distinct sites, direct |
|---|---|---:|---:|---:|---:|
| 2,174 | 100 Mbps, 30 ms | 27.69 s | 27.69 s | 55.37 s | 34.61 s |
| 2,174 | 8 Gbps, 12 ms | 1.14 s | 1.14 s | 2.27 s | 1.42 s |
| 1,048,528 | 100 Mbps, 30 ms | 3.71 h | 3.71 h | 7.42 h | 4.64 h |
| 1,048,528 | 8 Gbps, 12 ms | 9.13 min | 9.13 min | 18.26 min | 11.41 min |

Use only trusted operators for these tests. Each worker sees the residuals it processes. Distributing the path and encrypting each connection do not hide the request from participating endpoints.
