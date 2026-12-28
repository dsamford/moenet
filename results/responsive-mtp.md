# Responsive speculative decoding for Mistral 5 Nano

[Decision rule and reproduction](../docs/responsive-mtp.md) · [Local traces](responsive-local.json) · [Distributed traces](responsive-wan.json) · [Requests](responsive-requests.csv) · [Summary](responsive-summary.csv) · [Depth decisions](responsive-depth.csv) · [Latency response](responsive-response.csv)

**The new controller tracked a 560 ms change in pass cost after two observations in both directions.** Across identical recorded histories with changing latency, mean absolute forecast error fell from 256.9 to 115.2 ms. In live inference the new controller took 4.7% less time than the previous online mode on this profile. Fixed depth 3 still led on mixed residential links. All 3,300 distributed output positions matched local greedy tokens and full target logit fingerprints.

## End-to-end performance

Mean seconds per request, lower is better. The last two columns give throughput and time relative to the local greedy reference for the responsive mode. Each cell represents one run of each of four public prompts. Each mode emitted the same 220 tokens across those prompts. The local greedy mean was **25.11 s** at 2.19 tokens/s.

| Placement | Fixed 3 | Adaptive | Network | Online | Responsive | Responsive tokens/s | Time vs local greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 17.40 | 18.07 | 17.09 | 17.02 | 16.52 | 3.33 | 0.66× |
| Mixed residential | 40.77 | 41.85 | 42.36 | 41.91 | 41.10 | 1.34 | 1.64× |
| 8 Gbps | 23.66 | 23.85 | 23.95 | 24.21 | 23.31 | 2.36 | 0.93× |
| 8 Gbps with RTT change | 27.11 | 27.15 | 27.36 | 27.94 | 26.62 | 2.07 | 1.06× |

On the steady 8 Gbps profile responsive beat local greedy by 7.2% in elapsed time. It still took 41% longer than local responsive MTP, which averaged 16.52 s. All three distributed profiles were slower than their matched local MTP control. The value demonstrated here is the ability to split the target across smaller memory budgets while preserving its output.

The table below shows the percentage reduction in mean time with responsive and the fraction of prompts on which it was faster. Negative values indicate a slowdown.

| Placement | vs fixed 3 | vs adaptive | vs network | vs online |
|---|---:|---:|---:|---:|
| Local | 5.0% (3/4) | 8.5% (3/4) | 3.3% (3/4) | 2.9% (2/4) |
| Mixed residential | -0.8% (2/4) | 1.8% (3/4) | 3.0% (4/4) | 1.9% (2/4) |
| 8 Gbps | 1.5% (3/4) | 2.3% (3/4) | 2.7% (3/4) | 3.7% (3/4) |
| 8 Gbps with RTT change | 1.8% (2/4) | 1.9% (3/4) | 2.7% (4/4) | 4.7% (4/4) |

Across the 12 distributed requests per policy, responsive reduced elapsed time by 3.2% against online and 0.6% against fixed 3. These are single observations per combination on one shared machine. Mode order rotated within each task and link. Compute variation, prefill and scheduling can account for small timing differences. **Keep responsive opt-in** until repeated independent runs establish a consistent speed advantage.

## Latency changes

The shaped link started at 12 ms RTT and 8 Gbps in each direction. Passes 7–14 used 32 ms RTT. Pass 15 returned to 12 ms. The extra 20 ms per block costs 560 ms across 28 serial expert calls. The decoder had the initial link estimate only. It received no schedule or change signal.

In the four live responsive requests all four upward resets occurred on pass 9. All three requests long enough to observe recovery reset downward on pass 17. The inventory task ended at pass 11 in both calibrated modes. There were zero resets across 269 responsive passes on the three steady profiles, including local. The detector responds to total timing shifts and cannot identify their cause.

### Paired replay

Both estimators saw the same 177 recorded steps from eight changing-link requests, including actual widths, rejections and compute variation. A second replay removed just the scheduled delay from each completed target and elapsed timer. The predicted increment is the difference between the two forecasts at the same depth. The final columns show mean absolute error in that increment. Times are milliseconds. Traces that already ended drop out of both estimators together.

| Pass | Traces | Added delay | Online predicted increment | Responsive predicted increment | Online error | Responsive error |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 8 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 7 | 8 | 560 | 0.0 | 0.0 | 560.0 | 560.0 |
| 8 | 8 | 560 | 2.8 | 5.4 | 557.2 | 554.6 |
| 9 | 8 | 560 | 20.3 | 557.3 | 539.7 | 11.7 |
| 10 | 8 | 560 | 31.2 | 570.8 | 528.8 | 10.8 |
| 12 | 6 | 560 | 74.8 | 564.1 | 485.2 | 4.2 |
| 14 | 6 | 560 | 395.5 | 553.9 | 164.5 | 7.0 |
| 15 | 6 | 0 | 413.9 | 560.8 | 413.9 | 560.8 |
| 16 | 6 | 0 | 415.2 | 545.7 | 415.2 | 545.7 |
| 17 | 6 | 0 | 419.7 | -0.2 | 419.7 | 15.7 |
| 18 | 6 | 0 | 418.6 | 3.1 | 418.6 | 18.7 |
| 20 | 6 | 0 | 396.2 | 4.5 | 396.2 | 19.2 |

Pass 7 shows the absence of lookahead. The responsive estimate rose by 557.3 ms at pass 9, compared with 20.3 ms for online. On the first two restored passes the faster estimator overpredicted by more because it had incorporated more of the surge. By pass 17 its mean residual increment was −0.2 ms, with 15.7 ms mean absolute error. Online still priced in 419.7 ms of extra time.

Across all paired steps, error in the estimated increment fell from 249.0 to 93.1 ms. Error against **actual total step time** fell 55.2%, from 256.9 to 115.2 ms. This diagnostic uses fixed observations and does not estimate the speed of an alternate generation.

## How much did pricing change depth?

Responsive uses the estimated cost of a committed token to value another draft. It updates the estimate with both actual yield and recent prices. The preceding head gap and per-position feedback estimate the conditional chance of another match. See the [formula, thresholds and priors](../docs/responsive-mtp.md).

For each row the first error column scores the live controller. The second scores the other estimator on those exact same observations. Both include startup and tail steps. The next two columns count **deeper / shallower** decisions at the first differing prefix per pass. The static-price control keeps the same rule, observed yield and trust, with the original batch and row prices. The old-rule control uses the previous extension rule with the new prices. Resets are increases / decreases during live inference.

| Placement | Live mode | Steps | Live error ms | Other error ms | vs static price | vs old rule | Resets |
|---|---|---:|---:|---:|---:|---:|---:|
| Local | Online | 101 | 24.0 | 23.9 | 0/1 | — | — |
| Local | Responsive | 93 | 34.6 | 38.4 | 2/3 | 34/2 | 0/0 |
| Mixed residential | Online | 87 | 46.3 | 39.1 | 3/0 | — | — |
| Mixed residential | Responsive | 87 | 39.5 | 49.6 | 1/0 | 4/13 | 0/0 |
| 8 Gbps | Online | 89 | 48.6 | 35.5 | 8/0 | — | — |
| 8 Gbps | Responsive | 89 | 32.7 | 40.3 | 2/1 | 9/12 | 0/0 |
| 8 Gbps with RTT change | Online | 89 | 255.2 | 109.7 | 13/3 | — | — |
| 8 Gbps with RTT change | Responsive | 88 | 120.7 | 258.7 | 5/2 | 10/14 | 4/3 |

On the WAN, updated prices changed 11 of 264 responsive choices relative to static pricing. The extension rule changed 62 choices at the same prices. These effects overlap. On the changing link the scheduled delay alone changed seven responsive choices in paired replay, four deeper and three shallower. Online chose a deeper batch nine times and a shallower one three times relative to its own delay-removed replay. Some decisions changed after the link recovered because acceptance and timing windows retain history.

### Work and recovery in responsive mode

Depth counts include final target-only steps. Committed tokens per pass exclude the first token from prefill. The p95 is the nearest-rank duration of a verification step in seconds. Corrections include terminal mismatches. Rollback is required only when generation continues.

| Placement | Depth counts 0/1/2/3 | Passes | Mean depth | Committed/pass | Step p95 | Corrections | Rollbacks | Trimmed rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 1/33/30/29 | 93 | 1.94 | 2.32 | 0.77 | 48 | 47 | 56 |
| Mixed residential | 1/14/23/49 | 87 | 2.38 | 2.48 | 1.93 | 50 | 49 | 77 |
| 8 Gbps | 1/22/27/39 | 89 | 2.17 | 2.43 | 1.14 | 52 | 51 | 65 |
| 8 Gbps with RTT change | 1/21/24/42 | 88 | 2.22 | 2.45 | 1.52 | 51 | 50 | 66 |

Across all three WAN profiles, responsive used 595 proposals and accepted 384, compared with 618 and 383 for online. They needed 264 and 265 passes respectively. Application traffic was 239.87 MB for responsive, 244.05 MB for online and 261.64 MB for fixed 3.

On the mixed paths fixed depth completed the four prompts in 84 passes against 87 for responsive. The three extra passes cost about 0.77 s of propagation per request. At steady 8 Gbps both calibrated policies used 89 passes. During the latency change responsive saved only 0.086 s of measured shaping time per request relative to online, out of a 1.316 s wall-time difference. Most of that wall-time difference occurred outside the simulated network delay. Repeated trials are needed to separate lower compute costs from host variation.

## Parity, scope and limitations

- The suite ran 24 local and 60 distributed requests. Local greedy supplied 220 reference positions. All 1,100 local MTP and 3,300 distributed MTP positions matched the target token IDs, output text, stop reason and SHA-256 fingerprints of each full FP32 target logit vector. The verifier checked the prefix after rejection and every subsequent committed token.
- The distributed requests made 38,416 expert calls, with every routed layer covered at prefill and each verification pass. The checker reconciled frame sizes, path delays and worker counts. There were 767 corrections and 752 continuing rollbacks, removing 1,195 speculative rows without a separate target replay. Separate 14-token local and distributed probes forced acceptance lengths 0, 1, 2 and 3 and reproduced greedy logits after recovery. The distributed probe ran unshaped and its 168 calls are excluded from the timed totals.
- The [held-out prompts](../tools/responsive-prompts.json) cover explanation, Python, arithmetic and rewriting. Three reached 64 tokens. Inventory ended naturally at 28 tokens without giving the numeric answer. Parity measures equivalence to this quantized greedy baseline. It does not establish answer quality, sampling equivalence or parity on other hardware.
- The model was the pinned Nano 95B A7B Preview UD-IQ2_XXS with its MXFP4 MTP head. A CPU coordinator held about 6.51 GiB of weights including the head. Four CPU workers each held seven routed blocks and about 5.34–5.53 GiB of weights. Local target and head tensors totaled about 28.17 GiB. These are weight sizes, excluding working memory and KV cache. All processes shared one Windows host with eight inference threads per engine. The AMD GPU stayed disabled. Mixed-vendor execution remains untested here.
- Mutual TLS carried real expert RPCs on loopback. WAN delays were simulated using [residential rates](../tools/residential.json) and symmetric 8 Gbps profiles. Independent-host performance, congestion, packet loss and residential churn remain unmeasured. Worker operators can see activations, expert routing and timing. Distribution and transport encryption alone do not make prompts confidential from those operators.

## Per-workload measurements

All times are seconds. First token and measured shaping times are means per request. MB combines application uploads and downloads per request, excluding transport headers. Passes and accepted/proposed counts are totals across the four prompts. Wall times include prefill and verification. Setup, warmup and forced probes are excluded.

| Placement | Mode | Physics | Sorting | Inventory | Notice | First token | Passes | Accepted/proposed | MB | Shaping |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | Greedy | 28.08 | 27.53 | 14.34 | 30.48 | 2.54 | 216 | 0/0 | 0.00 | 0.00 |
| Local | Fixed 3 | 19.61 | 20.03 | 10.26 | 19.69 | 2.79 | 84 | 132/244 | 0.00 | 0.00 |
| Local | Adaptive | 21.24 | 19.74 | 9.48 | 21.80 | 2.49 | 88 | 128/200 | 0.00 | 0.00 |
| Local | Network | 19.53 | 20.08 | 9.59 | 19.16 | 2.65 | 101 | 115/151 | 0.00 | 0.00 |
| Local | Online | 19.64 | 20.70 | 8.67 | 19.06 | 2.53 | 101 | 115/149 | 0.00 | 0.00 |
| Local | Responsive | 19.75 | 19.27 | 9.50 | 17.58 | 2.67 | 93 | 123/180 | 0.00 | 0.00 |
| Mixed residential | Fixed 3 | 54.48 | 47.03 | 19.92 | 41.66 | 3.88 | 84 | 132/244 | 21.80 | 23.93 |
| Mixed residential | Adaptive | 56.71 | 50.08 | 20.14 | 40.48 | 3.98 | 88 | 128/200 | 20.06 | 24.86 |
| Mixed residential | Network | 55.60 | 49.90 | 22.61 | 41.32 | 3.94 | 87 | 129/216 | 20.72 | 24.64 |
| Mixed residential | Online | 55.08 | 50.16 | 21.26 | 41.13 | 3.85 | 87 | 129/219 | 20.85 | 24.65 |
| Mixed residential | Responsive | 55.37 | 46.62 | 22.06 | 40.36 | 3.95 | 87 | 129/207 | 20.32 | 24.62 |
| 8 Gbps | Fixed 3 | 32.85 | 27.78 | 10.20 | 23.82 | 2.53 | 84 | 132/244 | 21.80 | 7.43 |
| 8 Gbps | Adaptive | 33.44 | 27.69 | 10.52 | 23.77 | 2.65 | 88 | 128/200 | 20.06 | 7.76 |
| 8 Gbps | Network | 34.65 | 27.29 | 10.19 | 23.68 | 2.72 | 90 | 126/190 | 19.71 | 7.93 |
| 8 Gbps | Online | 35.18 | 27.91 | 10.28 | 23.46 | 2.63 | 89 | 127/198 | 20.02 | 7.85 |
| 8 Gbps | Responsive | 32.56 | 27.18 | 10.62 | 22.88 | 2.43 | 89 | 127/193 | 19.80 | 7.85 |
| 8 Gbps with RTT change | Fixed 3 | 36.13 | 31.25 | 13.01 | 28.06 | 2.68 | 84 | 132/244 | 21.80 | 11.34 |
| 8 Gbps with RTT change | Adaptive | 36.57 | 31.00 | 13.76 | 27.28 | 2.50 | 88 | 128/200 | 20.06 | 11.82 |
| 8 Gbps with RTT change | Network | 36.43 | 32.13 | 13.31 | 27.55 | 2.63 | 90 | 126/190 | 19.71 | 11.99 |
| 8 Gbps with RTT change | Online | 37.26 | 32.22 | 15.02 | 27.26 | 2.50 | 89 | 127/201 | 20.15 | 11.90 |
| 8 Gbps with RTT change | Responsive | 34.53 | 31.60 | 13.30 | 27.06 | 2.58 | 88 | 128/195 | 19.84 | 11.82 |

Run `npm run responsive:summary` to validate all comparisons, `npm run responsive:depth` for the depth audit and `npm run responsive:response` for the full pass sequence. The [reproduction guide](../docs/responsive-mtp.md#reproduce) includes the live-run commands.
