# Four round trips per pass for Mistral 5 Nano

[Implementation and reproduction](../docs/segments.md) · [Local controls](segments-local.json) · [28-call traces](segments-bank.json) · [4-call traces](segments-wan.json) · [All requests](segments-requests.csv) · [Paired summary](segments-summary.csv) · [Link sensitivity](segments-links.csv)

**Four consecutive model segments reduced mean end-to-end time by 31.1% across 16 paired simulated WAN requests.** Every request finished faster. All 1,760 distributed output positions matched local greedy token IDs and full target logit fingerprints. The cost was 63.3% more application traffic, a longer time to first token and more state and weights on each worker.

Both layouts used the same [responsive MTP controller](../docs/responsive-mtp.md). The improvement comes from moving the intervening trunk computation to the worker that owns each group of seven routed layers. The coordinator still verifies drafts with the exact distributed target and retains the MTP head. The 28 serial expert dependencies stay intact inside four sequential RPCs.

## Live measurements

Wall time is the mean per prompt in seconds, including prefill, verification and rollback. Each profile has four prompts and 220 generated tokens per layout. Speedup divides the 28-call mean by the 4-call mean. The last column divides the 4-call time by the **16.61 s** local responsive mean. Local greedy averaged **24.43 s**.

| Profile | 28 calls | 4 calls | Speedup | Time saved | Faster prompts | 4-call tokens/s | Time vs local responsive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed residential | 39.74 | 23.48 | 1.69× | 40.9% | 4/4 | 2.34 | 1.41× |
| 25 Mbps cable | 37.65 | 26.39 | 1.43× | 29.9% | 4/4 | 2.08 | 1.59× |
| 8 Gbps | 22.72 | 18.65 | 1.22× | 17.9% | 4/4 | 2.95 | 1.12× |
| 8 Gbps, RTT change | 27.03 | 19.11 | 1.41× | 29.3% | 4/4 | 2.88 | 1.15× |

Across all four profiles, the mean fell from 31.79 to 21.91 seconds. Steady 8 Gbps was the fastest distributed placement. Its 18.65-second mean was 12.3% longer than local responsive MTP and 23.7% shorter than local greedy. The distributed paths all remained slower than local responsive MTP. The practical use is serving the target from smaller per-machine weight allocations.

### Where time went

The shaper applied measured delays on each request and reply. Propagation includes the scheduled RTT and any temporary increase. Serialization uses actual application frames and directional rates. Shaped time also includes timer overshoot. Other time includes model work, scheduling, actual loopback transport and coordination. Transfers use decimal MB per request. Pass, RPC and expert counts total the four prompts. Passes exclude prefill while RPC and expert counts include it.

| Profile | Layout | Decode passes | RPCs | Routed block evaluations | Upload MB | Download MB | Propagation s | Serialization s | Shaped s | Other s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed residential | 28 calls | 87 | 2548 | 2548 | 10.34 | 10.07 | 23.410 | 1.199 | 24.622 | 15.121 |
| 25 Mbps cable | 28 calls | 88 | 2576 | 2576 | 10.12 | 9.86 | 19.320 | 3.500 | 22.832 | 14.813 |
| 8 Gbps | 28 calls | 89 | 2604 | 2604 | 10.05 | 9.79 | 7.812 | 0.020 | 7.844 | 14.878 |
| 8 Gbps, RTT change | 28 calls | 88 | 2576 | 2576 | 10.09 | 9.84 | 11.788 | 0.020 | 11.820 | 15.214 |
| Mixed residential | 4 calls | 91 | 380 | 2660 | 16.44 | 16.44 | 3.491 | 1.951 | 5.445 | 18.040 |
| 25 Mbps cable | 4 calls | 91 | 380 | 2660 | 16.30 | 16.30 | 2.850 | 5.649 | 8.501 | 17.887 |
| 8 Gbps | 4 calls | 90 | 376 | 2632 | 16.37 | 16.37 | 1.128 | 0.033 | 1.164 | 17.485 |
| 8 Gbps, RTT change | 4 calls | 91 | 380 | 2660 | 16.33 | 16.33 | 1.740 | 0.033 | 1.775 | 17.332 |

The 28-call baseline needed 352 verification passes and 16 prefills. Four segments needed 363 passes and 16 prefills. This explains the difference between the **85.7% reduction per pass** and the **85.3% reduction in actual calls**, from 10,304 to 1,516. The four workers performed 10,612 routed block evaluations. Every group included all 28 layers.

The following differences are seconds per request. Positive savings favor four segments. Transfer cost is the increase in serialization time. The final column is negative when time outside the shaper increased.

| Profile | Wall time saved | Propagation saved | Extra transfer cost | Measured shaping saved | Other time saved |
|---|---:|---:|---:|---:|---:|
| Mixed residential | 16.259 | 19.918 | 0.752 | 19.178 | -2.919 |
| 25 Mbps cable | 11.256 | 16.470 | 2.149 | 14.331 | -3.074 |
| 8 Gbps | 4.073 | 6.684 | 0.013 | 6.680 | -2.608 |
| 8 Gbps, RTT change | 7.927 | 10.048 | 0.013 | 10.045 | -2.118 |

On average the shaper saved 12.56 seconds per request. Extra time outside the shaper consumed 2.68 seconds of that benefit. The new worker executes much more of the trunk. The two configurations also ran sequentially on a shared host and exhibited different compute timings. Timing outside the shaper cannot be attributed solely to the placement change.

**First-token latency regressed on all four profiles.** On cable it rose from 4.19 to 5.23 seconds. The first batch moves many rows while it avoids only one set of round trips. The remaining cable decode time fell from 33.46 to 21.15 seconds. A service optimizing short responses or long prompts should evaluate this tradeoff separately.

### Interaction with responsive depth

- The controller used the same compute priors, K ≤ 3 and acceptance rule in both placements. Its quoted network component reflects four full-stream transfers or 28 latent transfers as appropriate. At 8 Gbps the initial fixed path term fell from 336 to 48 ms. On cable the extra row cost for networking increased from 30.54 to 51.12 ms.
- The 28-call layout accepted 512 of 798 proposals. The four-call layout accepted 501 of 724. Lower pass cost generally favored shorter drafts. Neither controller assumed the same batch boundaries after the cost changed.
- Increasing RTT from 12 to 32 ms for passes 7–14 added 560 ms per affected pass for the baseline and 80 ms for four segments. The latter is below the 120 ms minimum reset threshold. The baseline detected all four increases and all three observable recoveries. No hard reset occurred on the segmented surge profile. There were three upward resets on steady segmented paths, two on cable and one at 8 Gbps, all on the physics prompt. End-to-end timing variations can also trigger the detector.

## Verification and measurement limits

The four public prompts covered physics, Python, arithmetic and a notice. Inventory ended naturally at 28 tokens. Each other prompt reached 64. A fresh local greedy run supplied 220 reference positions. Local responsive and both distributed placements matched every output token, decoded string, stop reason and SHA-256 digest of the entire FP32 target logit vector. The local controls also matched the previous experiment's saved greedy logits. This verifies equivalence to the pinned quantized model on these inputs. It does not measure answer quality or sampled generation.

The segmented requests had 187 corrections and 183 continuing rollbacks, trimming 219 rejected rows. The original placement had 207 corrections, 203 continuing rollbacks and 282 trimmed rows. Neither repeated a target sweep to recover. The verifier reconstructed every retained position, including the first sweep after rollback. Separate 14-token challenge runs forced acceptance lengths 0, 1, 2 and 3. After the 35-token prefill, segment workers received positions 35, 36, 38, 41 and 45. All subsequent committed outputs matched greedy. Challenge runs used 24 segment RPCs or 168 bank RPCs and are excluded from the timed matrix.

- **Host and placement.** The target was Nano 95B A7B Preview UD-IQ2_XXS with the MXFP4 learned head. A Windows CPU coordinator and four CPU workers used eight threads per native process and reference arithmetic. The AMD GPU remained disabled. The worker protocol supports explicit Vulkan devices. Mixed-vendor parity remains unverified.
- **Memory.** Coordinator weights including the head occupied 6.51 GiB. Version 1 workers held 5.34–5.53 GiB each. Segment worker files occupied 7.98–9.15 GiB each due to replicated spine weights, versus roughly 28.2 GiB for the full local target and head. The 16 GiB limit checks assigned weight files per logical node. All processes shared one physical machine. This test does not establish fit on five independent machines with that RAM capacity.
- **Link conditions.** Real model execution and mutual TLS ran over loopback with application-level WAN delays. The [mixed profile](../tools/residential.json) used a 1 Gbps coordinator with 25, 100, 1,000 and 8,000 Mbps worker uplinks, at 30, 45, 12 and 60 ms RTT. Cable used 25 Mbps up and 300 Mbps down at 30 ms. Both 8 Gbps profiles used symmetric links and 12 ms RTT except during the temporary increase. No packets went to independent residential operators.
- **Interpretation.** Each condition ran once, with full-depth warmups and cleared request state. The order was local, four segments, then 28 calls. Setup, loading and warmups are excluded. Repeat with interleaved placements and physical paths to measure variability, congestion and failures.
- **Trust.** The segment layout sends full residual streams and retains request-specific attention and recurrent state remotely. Use trusted workers. Mutual TLS does not conceal those values from operators. A lost segment session requires restarting from the prompt.

### Separate prefill boundary check

The [transit prompt](../tools/segments-prefill.json) contained 109 input tokens. The [segment run](segments-prefill-wan.json) consumed 64 rows at position 0 and 45 at position 64, then started decoding at position 109. Across both prefills and 12 decode passes it made 56 RPCs for 392 routed block evaluations. All 32 outputs and logit fingerprints matched the [local target](segments-prefill-local.json). The probe resumed at positions 109, 110, 112, 115 and 119. The surge began after six decode passes, excluding both prefills. This extra case is separate from the 16 paired measurements and their parity totals.

## Results by workload

All times in seconds. First-token latency is a mean. Step p95 is the nearest-rank percentile of post-prefill verification durations. Acceptance and trimmed counts are totals.

| Placement | Mode | Physics | Sorting | Inventory | Notice | First token | Step p95 | Accepted/proposed | Trimmed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | Greedy | 25.40 | 27.87 | 14.01 | 30.44 | 2.60 | 0.48 | 0/0 | 0 |
| Local | Responsive | 20.27 | 17.28 | 9.82 | 19.08 | 2.51 | 0.83 | 125/181 | 55 |
| Mixed residential | 28 calls | 50.14 | 47.89 | 21.34 | 39.61 | 3.73 | 1.78 | 129/209 | 79 |
| 25 Mbps cable | 28 calls | 48.62 | 44.28 | 20.09 | 37.58 | 4.19 | 1.67 | 128/198 | 69 |
| 8 Gbps | 28 calls | 30.12 | 26.57 | 12.14 | 22.06 | 2.42 | 1.03 | 127/194 | 66 |
| 8 Gbps, RTT change | 28 calls | 34.48 | 31.25 | 15.59 | 26.82 | 2.65 | 1.58 | 128/197 | 68 |
| Mixed residential | 4 calls | 32.59 | 27.00 | 12.16 | 22.18 | 4.00 | 1.07 | 125/183 | 57 |
| 25 Mbps cable | 4 calls | 37.54 | 28.07 | 14.89 | 25.05 | 5.23 | 1.32 | 125/179 | 53 |
| 8 Gbps | 4 calls | 25.46 | 20.88 | 10.30 | 17.96 | 2.92 | 0.89 | 126/182 | 55 |
| 8 Gbps, RTT change | 4 calls | 26.46 | 20.35 | 10.25 | 19.37 | 3.00 | 0.93 | 125/180 | 54 |

## Bandwidth sensitivity at fixed depth decisions

The [link sweep](segments-links.csv) reprices the same observed 28-call cable batches under alternative rates. It holds prompt lengths, pass counts and evaluated rows fixed, with a 300 Mbps downlink and 30 ms RTT. Only propagation and application serialization are included. These values are estimates, separate from the live measurements above. Break-even RTT is where the extra serialization exactly consumes the propagation savings.

| Upload Mbps | 28-call link s | 4-call link s | Link s saved | Break-even RTT ms |
|---:|---:|---:|---:|---:|
| 5 | 35.77 | 30.23 | 5.54 | 19.96 |
| 10 | 27.68 | 16.72 | 10.96 | 10.15 |
| 25 | 22.82 | 8.61 | 14.21 | 4.26 |
| 100 | 20.39 | 4.56 | 15.83 | 1.32 |
| 1000 | 19.66 | 3.35 | 16.32 | 0.44 |
| 8000 | 19.59 | 3.23 | 16.37 | 0.35 |

At 5 Mbps upstream and less than about 20 ms RTT the larger payload can lose on these batches even before considering compute differences. For 25 Mbps upstream the link-only crossover is about 4.3 ms. A useful follow-up is measuring lossless residual compression and reducing replicated spine weights, with particular attention to time to first token.
