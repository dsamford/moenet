# Compact weights and lossless residuals for Mistral 5 Nano

[Implementation and reproduction](../docs/compact.md) · [Weights](compact-weights.csv) · [Paired summary](compact-summary.csv) · [Request times](compact-requests.csv) · [Link estimates](compact-links.csv)

**Use disjoint weights for these four-worker deployments. Choose compression according to the link.** Assigning each target tensor to one owner reduced deployed weight files from 41.09 to 28.28 GiB including the local MTP head. The lossless codec saved 15.14% of the bytes required for the same batches. At 25 Mbps the estimated serialization savings exceeded codec time by 650 ms per request. On steady 8 Gbps the codec cost about 193 ms more than it saved.

All **2,640** distributed output positions matched local greedy token IDs and complete FP32 target logit fingerprints. All three placements used the same responsive MTP policy with all 28 routed layers on four workers. The changes preserve four sequential RPCs per target sweep.

## Weight ownership and memory

The original version 2 segment layout replicated the non-expert spine across all four workers. The new version 3 layout assigns every block tensor to the machine that executes it. The coordinator retains six local trunk blocks, global tensors and the separate draft head. Each of the other four files contains the full span for seven routed layers. The exporter checks disjoint ownership and byte coverage of the pinned source, then re-reads and hashes each output.

| Participant | V2 target tensors | V3 target tensors | V2 GiB | V3 GiB | Saved GiB |
|---|---:|---:|---:|---:|---:|
| coordinator | 992 | 118 | 6.51 | 4.63 | 1.88 |
| worker-0 | 1006 | 225 | 8.73 | 5.98 | 2.75 |
| worker-1 | 1006 | 225 | 9.15 | 6.40 | 2.75 |
| worker-2 | 1006 | 240 | 8.73 | 6.02 | 2.71 |
| worker-3 | 1006 | 240 | 7.98 | 5.27 | 2.71 |
| **Total** | **5,016** | **1,048** | **41.09** | **28.28** | **12.80** |

Sizes include the separate head on the coordinator. Counts include only the target tensors. Shared GGUF metadata and tokenizer tables remain in each file. The five target files alone fell from 40.59 to 26.84 GB in decimal units, a 33.9% reduction. With the unchanged prediction head, total deployed weight size fell 31.2%. The largest assigned worker file dropped 30.1% to 6.40 GiB. These are deployment sizes. Older layouts and the original model remain in the local cache for comparisons.

**Peak working sets changed little.** The largest worker peak was 5.72 GiB on V2 and 5.71 GiB on V3. Coordinator peaks were approximately 3.65 and 3.64 GiB. The model is memory-mapped, and unused pages need not have been resident in V2. Hybrid cache geometry also remains unchanged. The storage saving is verified. These runs do not establish an equivalent RAM or VRAM saving, or that each node will fit into an 8 GiB device.

## Live inference

The local controls averaged 19.22 seconds for greedy and 13.24 seconds for responsive MTP. The four prompts generated 220 tokens per profile. Times below are mean seconds per request including prefill. Savings are the time reduction of V3 compressed relative to the indicated control. Negative values mean slower. Throughput combines all four prompts.

| Profile | V2 raw | V3 raw | V3 compressed | Saved vs V2 raw | Saved vs V3 raw | Compressed tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Mixed residential | 25.65 | 27.20 | 21.82 | 14.9% | 19.8% | 2.52 |
| 25 Mbps cable | 27.24 | 26.23 | 24.42 | 10.4% | 6.9% | 2.25 |
| 8 Gbps | 18.89 | 17.72 | 18.03 | 4.5% | -1.8% | 3.05 |
| 8 Gbps, RTT change | 19.17 | 20.49 | 18.26 | 4.7% | 10.9% | 3.01 |

Across the 16 measured requests per placement, V2 raw averaged 22.74 s, V3 raw 22.91 s and V3 compressed 20.63 s. The compressed run was 9.3% shorter than V2 and 9.9% shorter than V3 raw. It won 11 of 16 prompt comparisons against V2 and 12 of 16 against V3 raw. Every distributed profile remained slower than local responsive MTP. On steady 8 Gbps, V3 raw recorded the lowest distributed mean.

**Host variation limits the speed conclusion.** Each configuration ran once per prompt and link, in separate runs ordered V3 compressed, V2 raw and V3 raw. The compressed trial saved an average 0.29 seconds of simulated link time against V2 out of a 2.11-second wall-time difference. The rest occurred outside the network shaper. On mixed residential links the V3 raw sorting request alone took 39.12 s, versus 24.37 s compressed and 27.50 s on V2. Use repeated interleaved trials to establish a sustained throughput advantage. The isolated byte and serialization measurements below are more informative for choosing when to compress.

### First-token and step latency

Win counts indicate how often the compressed run finished faster. First token is a mean and step p95 is the nearest-rank percentile of post-prefill verification durations. Times are seconds.

| Profile | Wins vs V2 | Wins vs V3 raw | First V2 | First V3 raw | First compressed | p95 V2 | p95 V3 raw | p95 compressed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed residential | 2/4 | 3/4 | 4.05 | 4.43 | 3.70 | 1.37 | 1.72 | 0.99 |
| 25 Mbps cable | 4/4 | 4/4 | 5.35 | 5.45 | 4.82 | 1.18 | 1.18 | 1.08 |
| 8 Gbps | 2/4 | 1/4 | 3.09 | 2.84 | 2.91 | 0.88 | 0.82 | 0.84 |
| 8 Gbps, RTT change | 3/4 | 4/4 | 3.01 | 2.92 | 2.89 | 0.90 | 1.02 | 0.88 |

## Isolating the codec

The wire format packs the sign and all 23 fraction bits into three bytes without conversion. Zstandard compresses the exponent byte plane independently per frame. Each direction includes an extra eight bytes for the stored length and CRC32. The receiver verifies the checksum of reconstructed bytes, layer ownership, position and sequence before continuing. The shaper applies the actual encoded lengths and directional rates. No numerical rounding is used.

The table reprices the **same recorded compressed-run batches** as raw MSG1 frames. This avoids treating a change in draft depth as a compression gain. Link savings include serialization only. The last column subtracts the measured coordinator and peer encode/decode times. It is an estimate at fixed batch boundaries, separate from live wall-clock differences.

| Profile | Raw equivalent MB | Sent MB | Bytes saved | Transfer saved ms | Coordinator codec ms | Peer codec ms | Net saved ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed residential | 32.96 | 27.97 | 15.14% | 292.0 | 100.7 | 99.2 | 92.2 |
| 25 Mbps cable | 32.59 | 27.66 | 15.14% | 847.8 | 98.9 | 98.6 | 650.2 |
| 8 Gbps | 32.81 | 27.84 | 15.14% | 5.0 | 99.0 | 98.4 | -192.5 |
| 8 Gbps, RTT change | 32.66 | 27.72 | 15.14% | 4.9 | 97.4 | 93.1 | -185.6 |

Across 1,516 RPCs and 3,032 directional frames, the raw equivalent was 524.11 MB and actual traffic was 444.77 MB, saving 79.34 MB. Prefill saved 15.26% and decode saved 15.06%. All measured frames compressed. The fallback for incompressible data was exercised in unit tests. Average transfer savings were 287.4 ms, against 196.3 ms of codec work across both endpoints. The net estimate across these equally weighted profiles was 91.1 ms saved per request.

The [fixed-row rate sweep](compact-links.csv) uses all 16 compressed traces with uniform rates. At 100 Mbps up and 300 Mbps down it estimates 67 ms saved. At symmetric 300 Mbps it estimates 64 ms of extra time. On symmetric 8 Gbps, raw transport is preferable when minimizing time on this CPU. The crossover varies with hardware, rate asymmetry and prompts. Compression can still be useful on metered links.

## Parity and recovery

- [Local controls](compact-local.json) included 220 greedy reference positions and 220 local responsive outputs. The new greedy results also matched the previous segmented study. The [original layout](compact-base.json), [compact raw](compact-raw.json) and [compact compressed](compact-wire.json) each reproduced all 880 distributed positions. Token IDs, text, stop conditions and a SHA-256 digest of each full FP32 target logit vector were compared. The four public tasks were held constant. Inventory ended naturally at 28 tokens and the remaining tasks reached 64.
- The three distributed runs made 4,544 RPCs. Each prefill and verification sweep visited all 28 routed layers. There were 569 corrections, 557 continuing rollbacks and 663 trimmed rows. None required an extra target sweep. In the compressed run, 501 of 726 proposals matched and 221 rows were trimmed. Independent 14-token probes forced acceptance lengths zero through three. The verifier checked the retained positions and subsequent logits. Probes ran outside the timed matrix.
- A [separate compressed prefill check](compact-prefill.json) compared a 109-token transit prompt with its [saved local reference](segments-prefill-local.json). The workers received 64 and 45 prefill rows followed by decoding at position 109. All 32 generated positions matched, including recovery. The compressed run transferred 35.76 MB versus 42.17 MB for the same rows raw. This case is excluded from the 48 timed requests above.

The experiment used the pinned Nano 95B A7B Preview UD-IQ2_XXS target and MXFP4 prediction head, eight CPU threads per process and reference arithmetic on one Windows host. The four workers communicated over mutual TLS on loopback. WAN propagation and transfer delays were simulated. No live Internet hosts or independent device memory limits were tested. AMD remained disabled. The runtime retains explicit Vulkan device selection, with mixed-vendor parity untested in this study.

The [mixed paths](../tools/residential.json) range from 25 Mbps to 8 Gbps worker uploads and 12–60 ms RTT, with a 1 Gbps coordinator. Cable used 25 Mbps up, 300 Mbps down and 30 ms RTT. The two 8 Gbps paths were symmetric at 12 ms RTT, with the changing path rising to 32 ms on decode passes 7–14. Setup, artifact checks, warmups and recovery probes are excluded from timings. Traffic figures include application frames and exclude TLS, TCP and IP overhead. Workers see full residuals and retain session state. Compression provides no additional confidentiality.

## Per-workload timings

Physics, sorting, inventory and notice columns are individual wall times in seconds. Passes, accepted/proposed and trimmed rows are four-prompt totals. Traffic, measured shaping and time outside the shaper are per-request means.

| Profile | Mode | Physics | Sorting | Inventory | Notice | Passes | Accepted/proposed | Trimmed | MB | Shaping s | Other s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | Greedy | 20.98 | 21.94 | 11.17 | 22.77 | 216 | 0/0 | 0 | 0.00 | 0.00 | 19.22 |
| Local | Responsive | 15.90 | 15.52 | 7.35 | 14.20 | 94 | 122/176 | 53 | 0.00 | 0.00 | 13.24 |
| Mixed residential | V2 raw | 39.40 | 27.50 | 12.62 | 23.06 | 91 | 125/186 | 60 | 33.11 | 5.46 | 20.19 |
| 25 Mbps cable | V2 raw | 35.36 | 29.16 | 15.97 | 28.48 | 91 | 125/180 | 54 | 32.66 | 8.52 | 18.73 |
| 8 Gbps | V2 raw | 24.67 | 20.12 | 11.72 | 19.06 | 90 | 126/182 | 55 | 32.74 | 1.16 | 17.73 |
| 8 Gbps, RTT change | V2 raw | 24.74 | 21.11 | 10.95 | 19.86 | 90 | 126/180 | 53 | 32.59 | 1.76 | 17.40 |
| Mixed residential | V3 raw | 29.15 | 39.12 | 13.92 | 26.61 | 91 | 125/184 | 58 | 32.96 | 5.46 | 21.74 |
| 25 Mbps cable | V3 raw | 30.34 | 30.43 | 15.58 | 28.59 | 91 | 125/178 | 52 | 32.52 | 8.51 | 17.73 |
| 8 Gbps | V3 raw | 20.61 | 21.50 | 11.18 | 17.58 | 91 | 125/180 | 54 | 32.66 | 1.18 | 16.54 |
| 8 Gbps, RTT change | V3 raw | 24.42 | 23.56 | 14.30 | 19.66 | 90 | 126/183 | 56 | 32.81 | 1.77 | 18.72 |
| Mixed residential | V3 compressed | 24.82 | 24.37 | 14.46 | 23.63 | 91 | 125/184 | 58 | 27.97 | 5.16 | 16.66 |
| 25 Mbps cable | V3 compressed | 28.20 | 28.40 | 15.13 | 25.93 | 91 | 125/179 | 53 | 27.66 | 7.65 | 16.76 |
| 8 Gbps | V3 compressed | 19.87 | 22.03 | 11.83 | 18.40 | 91 | 125/182 | 56 | 27.84 | 1.17 | 16.86 |
| 8 Gbps, RTT change | V3 compressed | 20.91 | 22.45 | 10.92 | 18.75 | 90 | 126/181 | 54 | 27.72 | 1.76 | 16.50 |

For offline verification run `npm run compact:check`, `npm run compact:summary`, `npm run compact:weights`, `npm run compact:links` and `npm test`.
