# Network-aware speculation on Mistral 5 Nano

The [online calibration follow-up](online-mtp.md) reruns these controls alongside a timing-driven policy on the same four prompts.

[Implementation and reproduction](../docs/network-mtp.md) · [Local trace](network-local.json) · [Distributed trace](network-wan.json) · [Requests](network-requests.csv) · [Grouped measurements](network-summary.csv) · [Decision sensitivity](network-sensitivity.csv)

**Output parity passed. Fixed depth 3 had the lowest mean WAN latency on both tested profiles.** Network-aware MTP reduced application traffic by 3.9% on mixed homes and 7.9% on 8 Gbps compared with fixed depth. It needed more target sweeps and took 6.6% and 7.4% longer respectively. Keep the new mode opt-in. This small study does not establish a universal winner.

## End-to-end measurements

Each row aggregates one 64-token request on each of four new prompts. Request and first-token times are arithmetic means. Throughput includes prefill. Batch p95 is the nearest-rank 95th percentile of all post-prefill verification-step durations, a proxy for the pause between groups of tokens. Each batch can deliver more than one output.

| Placement | Mode | Mean seconds | First token, s | Tokens/s | Batch p95, s | Calls/request | MB/request, both ways |
|---|---|---:|---:|---:|---:|---:|---:|
| Local | Greedy | 38.14 | 3.37 | 1.68 | 0.82 | 0 | 0 |
| Local | Fixed 3 | 23.89 | 3.35 | 2.68 | 0.97 | 0 | 0 |
| Local | Confidence only | 23.60 | 3.22 | 2.71 | 0.93 | 0 | 0 |
| Local | Network-aware | 23.41 | 3.17 | 2.73 | 0.79 | 0 | 0 |
| Mixed homes | Fixed 3 | 51.23 | 5.03 | 1.25 | 2.13 | 707 | 24.81 |
| Mixed homes | Confidence only | 53.94 | 4.67 | 1.19 | 2.33 | 735 | 23.68 |
| Mixed homes | Network-aware | 54.62 | 4.72 | 1.17 | 2.40 | 742 | 23.86 |
| 8 Gbps | Fixed 3 | 32.04 | 3.72 | 2.00 | 1.49 | 707 | 24.81 |
| 8 Gbps | Confidence only | 33.94 | 3.63 | 1.89 | 1.49 | 735 | 23.68 |
| 8 Gbps | Network-aware | 34.41 | 3.76 | 1.86 | 1.43 | 763 | 22.85 |

The 8 Gbps network-aware requests beat local greedy by 9.8% in this run but took 47.0% longer than local network-aware MTP. On mixed homes, the same policy took 2.33× as long as local network-aware MTP. Relative to the confidence-only control, network-aware increased mean time by 1.3% on mixed homes and 1.4% on 8 Gbps. Small differences are sensitive to host activity and order.

### Per-prompt timings

Each triple reports seconds in the order **fixed 3 / confidence only / network-aware**. All 28 routed layers were remote in the two WAN columns.

| Prompt | Local greedy | Local MTP | Mixed homes | 8 Gbps |
|---|---:|---|---|---|
| Lunar phases | 45.91 | 29.56 / 26.07 / 27.38 | 64.56 / 70.55 / 73.65 | 39.12 / 47.00 / 40.36 |
| Python | 36.06 | 21.97 / 20.88 / 22.72 | 44.69 / 46.41 / 44.38 | 26.73 / 33.96 / 32.23 |
| Warehouse arithmetic | 34.47 | 21.62 / 23.32 / 21.35 | 52.90 / 50.98 / 54.00 | 29.99 / 27.54 / 29.69 |
| Public notice | 36.12 | 22.42 / 24.15 / 22.17 | 42.76 / 47.81 / 46.45 | 32.32 / 27.28 / 35.37 |

### Where the time went

The fixed and confidence-only controls reproduced the same decisions on all placements. The network-aware policy changed depth with the link profile. Counts below are totals per four-prompt set. Mean depth includes passes where the final token budget left no room for a candidate. Accepted counts include only matching prefix tokens. Proposed counts include all candidates, even those behind an earlier miss.

| Policy and placement | Mean depth | Accepted / proposed | Rows trimmed | Decode passes | Outputs per pass |
|---|---:|---:|---:|---:|---:|
| Fixed 3, any placement | 2.91 | 155 / 282 | 127 | 97 | 2.60 |
| Confidence only, any placement | 2.50 | 151 / 252 | 101 | 101 | 2.50 |
| Network-aware, local | 1.50 | 133 / 178 | 45 | 119 | 2.12 |
| Network-aware, mixed homes | 2.50 | 150 / 255 | 105 | 102 | 2.47 |
| Network-aware, 8 Gbps | 2.18 | 147 / 229 | 82 | 105 | 2.40 |

- **Mixed homes.** Against fixed depth, the new policy saved 0.056 s of mean serialization but added 1.286 s of propagation per request. Measured time inside the shaper rose from 27.52 to 28.73 s. Time outside it rose from 23.71 to 25.89 s.
- **8 Gbps.** The policy saved about 0.002 s of mean serialization but added 0.672 s of propagation. Time inside the shaper rose from 8.52 to 9.19 s. Time outside it rose from 23.52 to 25.22 s.

The extra calls explain part of the slowdown. Time outside the shaper includes host compute, process communication, TLS and scheduling. The data do not isolate those effects. A stronger follow-up would measure incremental verification cost on the target devices, validate confidence calibration on unseen prompts, and repeat each placement on separate hosts before choosing a latency default.

## Correctness and recovery

The four complete-model greedy runs supplied 256 reference positions. All 768 local speculative positions and **1,536 of 1,536 distributed positions** reproduced the corresponding token IDs and SHA-256 fingerprints of the complete 262,144-element FP32 target logit vectors. Text, stopping and token counts also matched. Each run reached the cap. These are repeated evaluations of four continuations.

- The 24 timed WAN requests made 17,556 checked bank calls. They corrected 387 draft mismatches and removed 643 provisional target rows without an extra network replay. The eight network-aware WAN requests alone made 6,020 calls, corrected 123 mismatches and removed 187 rows.
- The local and distributed recovery probes forced acceptance of 0, 1, 2 and 3 proposals in successive batches. They removed 3, 2, 1 and 0 rows respectively. All 14 reference positions matched, including the three outputs following the forced batches. The distributed probe made 168 unshaped calls excluded from performance totals.
- The independent checker recomputed path costs, replayed stop decisions, compared draft IDs and gaps wherever different modes began at the same target position, and checked every worker's coverage and byte counts. The [tests](../test/network-records.test.mjs) include altered costs, changed confidence gaps, missing evidence and a changed logit fingerprint immediately after a rejection.

## Why depth changes

The controller estimates the time per committed token after adding one proposal. It uses the confidence of the prefix so far and recent acceptance at each candidate position. A longer batch has more chance of avoiding a future pass. Each extra row also consumes draft time, target work and transmission in both directions.

| Assumed path | Fixed time per 28-call sweep | Added serialization per row | Source |
|---|---:|---:|---|
| Local | 0 ms | 0 ms | No offload |
| Mixed homes | 1,029.053 ms | 10.240 ms | Four different paths, seven blocks each |
| 8 Gbps | 336.001 ms | 0.174 ms | Symmetric effective bandwidth at 12 ms RTT |

Fixed time includes RTT and both application headers. The first row carries the pending token. The calculation adds the per-row cost once for this input and once for each proposed token. The CPU estimates were fixed at 400 ms for one target step and 110 ms of additional compute per candidate, based on the [earlier experiment](adaptive-mtp.md). They cover draft and verification work approximately. The controller uses the supplied WAN profile for the request. It does not infer live congestion or retune costs from the measured results.

On [mixed homes](../tools/residential.json) the coordinator has symmetric 1 Gbps access. Worker uplinks are 25, 100, 1,000 and 8,000 Mbps at 30, 45, 12 and 60 ms RTT respectively. Effective request rates are 300, 500, 1,000 and 1,000 Mbps. Effective return rates are 25, 100, 1,000 and 1,000 Mbps. The uniform 8 Gbps run changes both bandwidth and RTT.

### Controlled sensitivity

The [sensitivity analysis](network-sensitivity.csv) varies upload speed and RTT independently at 300 Mbps return. For each path it reconsiders the same 93 fixed-depth positions with room for three candidates, holding the earlier fixed-depth history constant. The table shows the mean number of candidates the policy would choose in each set of individual decisions.

| RTT | 5 Mbps | 25 Mbps | 100 Mbps | 1 Gbps | 8 Gbps |
|---|---:|---:|---:|---:|---:|
| 12 ms | 1.61 | 2.12 | 2.20 | 2.22 | 2.22 |
| 30 ms | 2.12 | 2.53 | 2.60 | 2.60 | 2.60 |
| 60 ms | 2.48 | 2.75 | 2.80 | 2.82 | 2.82 |

Higher RTT encouraged more drafting. Slow uploads shortened batches. These are controlled decision replays. A live policy can change the next batch boundary and the subsequent history, so the figures differ from the measured mean depths and cannot predict end-to-end latency by themselves.

## Experimental limits

- **Workload.** The [four prompts](../tools/network-prompts.json) were distinct from the prompts used to set initial costs. They cover lunar phases, Python word counts, warehouse arithmetic and a public notice. Inputs are 35, 40, 53 and 62 tokens. The output budget is 64 tokens. The science and arithmetic continuations cut off before the full answer. Greedy parity measures equivalence to the same quantized target on the tested prefixes. It does not demonstrate task accuracy, random sampling parity or long-context quality.
- **Execution.** One Windows Ryzen 9 9950X3D machine with 128 GiB RAM ran separate native reference CPU processes with eight threads each. The AMD GPU remained disabled. Mixed AMD and NVIDIA placement is supported by the runtime and was not tested in this CPU comparison. The local control loaded the complete Nano Preview UD-IQ2_XXS GGUF and the MXFP4 head. Greedy disabled drafting. The distributed coordinator held the compact spine, the same head, KV and recurrent state. Each of four persistent banks held seven distinct routed blocks. All shared experts remained local.
- **Memory.** Full local weights including the head total 28.21 GiB. With the full split, weight storage is 6.51 GiB at the coordinator and 5.34–5.53 GiB at each bank. This fits the 16 GiB logical weight limit per participant. A measured 16 GiB physical host would also need headroom for caches, scratch space and its OS.
- **Timing.** Each workload ran once per mode and placement after a separate full-depth warmup with no added delay. The harness cleared sequence state and varied mode order across prompts and links. Wall time includes prefill, drafting, target verification, per-token logit hashing, synchronization, rollback and simulated waits. It excludes file verification, model loading, tokenization, clearing state, warmup and the controlled recovery probe. Host scheduling and paging affect wall time. This is a small paired study with no estimate of run-to-run variance.
- **Transport and privacy.** Real application frames traveled over local mutually authenticated TLS connections with per-direction WAN pacing. The test did not traverse the public internet. The model charges application bytes and omits contention, loss, packet overhead and jitter. Bank operators see hidden activations, routing metadata, timing and draft lengths. Matching target outputs and encrypting traffic in transit do not establish confidentiality against workers or prove honest execution.
