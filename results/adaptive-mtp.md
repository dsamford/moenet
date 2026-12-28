# Adaptive MTP with all 28 Nano expert layers distributed

The [network-aware follow-up](network-mtp.md) compares three drafting policies on four new prompts using the same placement.

[Reproduce the experiment](../docs/adaptive-mtp.md) · [Local traces](adaptive-local.json) · [Distributed traces](adaptive-wan.json) · [Per request](adaptive-requests.csv) · [Pooled measurements](adaptive-summary.csv) · [Uplink estimates](adaptive-uplink.csv)

**Output parity passed. Local inference remained faster.** All 1,024 output positions from 16 distributed requests matched the local greedy IDs and full target logit fingerprints. Adaptive MTP saved 19.7% of application bytes versus fixed depth. Mean elapsed time fell 3.0% on mixed residential links and 4.1% on 8 Gbps links, with one trial per workload and configuration. These small differences need repeated trials.

## Measured performance

Every row covers the same four 64-token requests. Times are in seconds. First token means the first ID selected by the target. Batch p95 describes the wait between groups of verified tokens after prefill.

| Placement | Decoder | Mean request | First token | Tokens/s | Batch p95 | Time vs local greedy |
|---|---|---:|---:|---:|---:|---:|
| Local | Greedy | 28.26 | 1.72 | 2.26 | 0.50 | 1.00× |
| Local | Fixed 3 | 23.88 | 1.61 | 2.68 | 0.82 | 0.84× |
| Local | Adaptive | 23.57 | 1.62 | 2.72 | 0.94 | 0.83× |
| Mixed homes | Fixed 3 | 68.41 | 3.38 | 0.94 | 2.54 | 2.42× |
| Mixed homes | Adaptive | 66.33 | 3.29 | 0.96 | 2.45 | 2.35× |
| 8 Gbps | Fixed 3 | 42.46 | 2.17 | 1.51 | 1.55 | 1.50× |
| 8 Gbps | Adaptive | 40.71 | 2.28 | 1.57 | 1.60 | 1.44× |

The 8 Gbps adaptive run took 1.73× as long as local adaptive. Mixed homes took 2.81× as long. Distribution reduced the maximum per-participant weight footprint from 28.21 GiB to 6.51 GiB including the head. The four workers held 5.34–5.53 GiB each. Each weight allocation fits the 16 GiB logical budget. This does not prove the physical machines would fit with KV, scratch and OS memory included.

### Individual requests

Paired entries show fixed → adaptive. Timings include prefill. Decode passes exclude prefill.

| Prompt | Proposals accepted / offered | Passes | Local greedy | Local MTP | Mixed homes | 8 Gbps |
|---|---|---|---:|---|---|---|
| Prose | 24/116 → 24/66 | 39 → 39 | 25.57 | 25.42 → 28.75 | 91.48 → 89.47 | 58.93 → 56.36 |
| Code | 35/82 → 35/66 | 28 → 28 | 27.09 | 21.74 → 19.58 | 61.41 → 53.65 | 34.69 → 33.52 |
| Arithmetic | 30/93 → 29/64 | 33 → 34 | 29.49 | 25.21 → 23.50 | 63.92 → 65.50 | 40.87 → 39.03 |
| Summary | 36/78 → 33/53 | 27 → 30 | 30.90 | 23.14 → 22.43 | 56.81 → 56.70 | 35.33 → 33.92 |

Code accounts for 7.76 of the 8.31 seconds saved in total on mixed homes. Arithmetic slowed by 1.58 seconds there. At 8 Gbps, adaptive reduced mean wall time but had slightly longer time to first token and p95 verification time.

### Why the traffic and timing results differ

Across four requests, fixed MTP accepted 125/369 proposals (33.9%) and adaptive accepted 121/249 (48.6%). The denominator includes proposals past a mismatch. With adaptive depth, 52 passes drafted one token, 37 drafted two and 41 drafted three. One final pass had space only for a target token. More selective drafting reduced discarded rows from 244 to 128. It also lost four accepted tokens, increasing target passes from 127 to 131. Mean committed tokens per pass fell from 1.98 to 1.92.

| Mean per distributed request | Fixed 3 | Adaptive |
|---|---:|---:|
| Sequential bank calls, including prefill | 917 | 945 |
| Upload | 12.99 MB | 10.43 MB |
| Download | 12.66 MB | 10.17 MB |
| Mixed homes propagation + serialization | 33.70 + 1.51 s | 34.73 + 1.21 s |
| 8 Gbps propagation + serialization | 11.00 + 0.026 s | 11.34 + 0.021 s |

Adaptive paid for one extra 28-call sweep per request on average. Measured shaper time rose by 0.73 seconds on mixed homes and 0.35 seconds at 8 Gbps. Time outside the shaper fell by 2.81 and 2.09 seconds respectively. Draft and synchronization work alone fell from 5.17 to 3.55 seconds on mixed homes and 5.12 to 3.53 seconds at 8 Gbps. Other differences include target compute, IPC, worker service time and host noise.

**Bandwidth sensitivity, calculated from measured frames.** At a fixed 30 ms RTT and 300 Mbps return, the two modes have equal mean network cost near 26.5 Mbps upload. Adaptive saves 3.32 seconds of network time at 5 Mbps and 0.045 seconds at 25 Mbps. It costs an extra 0.57 seconds at 100 Mbps and 0.77 seconds at 8,000 Mbps. These [estimates](adaptive-uplink.csv) hold compute out of the calculation. The timed 8 Gbps profile above uses a different RTT and return speed.

Keep adaptive available as an opt-in bandwidth-saving mode. For a latency default, first repeat the comparison on independent hosts and new prompts. Test a policy that uses the actual time for a complete expert sweep when deciding whether to extend a draft.

## Output equivalence and recovery

The four local greedy requests provided 256 reference positions. The eight local speculative requests and sixteen distributed requests reproduced all **1,536 of 1,536** compared positions. At each position, the ID and SHA-256 of the complete 262,144-element FP32 target logit vector matched. Every request ended at the cap. The [checker](../tools/adaptive-summary.mjs) also verified matching local and remote proposal IDs, confidence gaps, acceptance, corrections and trim counts. Matching positions across profiles repeat the same four continuations.

- **Ordinary rejection.** Across the 16 distributed requests the verifier corrected 404 mismatches, trimming 744 provisional target rows. Fixed depth accounted for 216 corrections and adaptive for 188. All subsequent predictions matched the reference. The 14,896 timed bank calls include zero extra replay sweeps.
- **Controlled rejection.** One separate 14-token probe ran locally and another through all four banks without added link delays. The first four batches accepted 0, 1, 2 and 3 proposals and removed 3, 2, 1 and 0 rows. All 14 tokens and fingerprints matched after normal verification, including the three outputs after the forced batches. The distributed probe made 196 calls outside the timed matrix.
- **Failure detection.** Regression tests change a rejected proposal, correction fingerprint, post-correction fingerprint, trace counter or network ledger. Each altered trace must fail validation. Synthetic tests also cover terminal tokens at prefill, within a draft, at correction and at bonus. These checks validate the coordinator's records against the local model. They do not protect against a dishonest operator.

## What the test measures

We used the same four public raw-completion prompts as the [16-token baseline](learned-drafting.md). All now run to 64 new tokens. Inputs span 10 to 30 tokens. This tests longer generation on short prompts. The local greedy target computes 63 decode passes after prefill on each prompt. The two MTP modes can commit up to four tokens in one pass.

The reference is the 26.76 GB Mistral 5 Nano Preview UD-IQ2_XXS target with the 3.53 GB pretrained MXFP4 MTP head resident but inactive in greedy mode. All runs use the same CPU reference arithmetic and unfused attention. The distributed coordinator loads only the compact spine and head. Four persistent worker processes hold seven distinct routed blocks each. All shared experts remain local. Every prefill and verification sweep sends real activations to all 28 routed blocks. Only the delays and bandwidth limits are simulated.

| Profile | Outbound effective Mbps | Return effective Mbps | RTT per worker | Propagation per sweep |
|---|---|---|---|---:|
| [Mixed homes](../tools/residential.json) | 300, 500, 1,000, 1,000 | 25, 100, 1,000, 1,000 | 30, 45, 12, 60 ms | 1.029 s |
| 8 Gbps | 8,000 | 8,000 | 12 ms | 0.336 s |

The measurement includes prompt evaluation, predictions, target scoring, per-position logit hashing, correction, synchronization, rollback and simulated waits. It excludes model loading, weight verification, tokenization, initial state clearing, warmup and the forced recovery diagnostic. Each prompt is primed once at fixed depth without simulated delays. Timed requests start with empty sequence state. The local run orders greedy, fixed, adaptive. Mixed homes runs fixed first. The 8 Gbps run reverses the order.

There is one timed observation per combination. Different prompts represent different amounts of work. Timing differences can include background load, CPU scheduling and memory effects. Treat these as exploratory performance measurements. Throughput divides total generated tokens by total wall time including prefill. The p95 batch duration is the nearest-rank percentile across native verification steps after prefill. One step can produce several tokens together. It is a proxy for generation pauses, excluding UI delivery.

All processes ran on one Windows host with a Ryzen 9 9950X3D, 128 GiB RAM and eight CPU threads per process. The AMD GPU stayed disabled. We used CPU workers for matched arithmetic. Mixed AMD and NVIDIA placement remains available and untested here. The [bank transport](../runtime/wan/transport.mjs) uses local mutual TLS and per-direction application-frame pacing. No requests traversed the public internet. The simulation excludes contention, packet loss, retransmissions and real access-link jitter. Application bytes exclude transport headers.

The operator of a bank sees activations and route metadata for both real and tentative rows. Variable batch lengths can also reveal draft confidence. Mutual TLS protects transit. Splitting experts does not establish prompt secrecy against participating workers.

## What remains unproven

Matching these greedy continuations does not measure accuracy against a reference dataset, stochastic sampling parity, other quantizations, long-context behavior or malicious-worker integrity. For example, the arithmetic answer contains the expected 103 and the code starts with the requested list comprehension. The summary includes extra text after the first sentence and some 64-token answers end mid-thought. Any such limitations are shared with the local reference.
