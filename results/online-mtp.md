# Online cost calibration for Mistral 5 Nano

[Implementation and reproduction](../docs/online-mtp.md) · [Local evidence](online-local.json) · [Distributed evidence](online-wan.json) · [Request CSV](online-requests.csv) · [Summary CSV](online-summary.csv) · [Forecast errors](online-calibration.csv) · [Delay replay](online-shift.csv)

**Calibration improved timing forecasts on both WAN profiles. It did not establish a consistent speed advantage.** Online MTP effectively tied fixed depth on mixed homes. Frozen network-aware MTP was fastest at 8 Gbps. Every generated ID and every corresponding target logit fingerprint matched local greedy inference. Keep online calibration opt-in pending repeated trials.

## Performance

Each row covers four requests with 64 output tokens each. Times are in seconds. Mean wall time includes prefill. Throughput divides the total output count by total elapsed time. The batch p95 is the nearest-rank percentile of durations between groups of verified tokens after prefill. It excludes UI delivery.

| Placement | Mode | Mean time | First token | Tokens/s | Batch p95 | Calls/request | MB/request, both ways |
|---|---|---:|---:|---:|---:|---:|---:|
| Local | Greedy | 29.67 | 3.01 | 2.16 | 0.56 | 0 | 0 |
| Local | Fixed 3 | 19.42 | 2.68 | 3.30 | 0.88 | 0 | 0 |
| Local | Adaptive | 19.47 | 3.17 | 3.29 | 0.84 | 0 | 0 |
| Local | Frozen network | 20.60 | 3.01 | 3.11 | 0.81 | 0 | 0 |
| Local | Online | 20.49 | 2.80 | 3.12 | 0.84 | 0 | 0 |
| Mixed homes | Fixed 3 | 48.85 | 4.27 | 1.31 | 2.02 | 707 | 24.81 |
| Mixed homes | Adaptive | 54.46 | 4.54 | 1.18 | 3.31 | 735 | 23.68 |
| Mixed homes | Frozen network | 55.41 | 4.74 | 1.15 | 3.34 | 742 | 23.86 |
| Mixed homes | Online | 48.83 | 4.31 | 1.31 | 2.32 | 735 | 23.86 |
| 8 Gbps | Fixed 3 | 30.67 | 3.18 | 2.09 | 1.61 | 707 | 24.81 |
| 8 Gbps | Adaptive | 29.42 | 3.14 | 2.18 | 1.26 | 735 | 23.68 |
| 8 Gbps | Frozen network | 27.59 | 2.92 | 2.32 | 1.11 | 763 | 22.85 |
| 8 Gbps | Online | 29.73 | 3.23 | 2.15 | 1.27 | 756 | 23.20 |

Online used 3.9% fewer application bytes than fixed depth on mixed homes and 6.5% fewer at 8 Gbps. Against the same controller running locally it took 2.38× and 1.45× as long, respectively. At 8 Gbps its mean time was within 0.2% of local greedy.

### Individual workloads

Each entry gives seconds for **fixed 3 / adaptive / frozen network / online** in that order. The [request CSV](online-requests.csv) includes the greedy controls, bytes, calls and candidate counts.

| Prompt | Local | Mixed homes | 8 Gbps |
|---|---|---|---|
| Lunar phases | 22.22 / 19.65 / 22.05 / 20.19 | 63.84 / 81.37 / 88.17 / 64.14 | 43.04 / 37.93 / 33.31 / 41.86 |
| Python | 16.96 / 16.51 / 20.02 / 21.05 | 43.51 / 44.36 / 45.99 / 42.01 | 27.37 / 25.65 / 24.01 / 26.25 |
| Arithmetic | 16.73 / 20.47 / 18.49 / 18.73 | 44.69 / 47.06 / 43.65 / 44.38 | 26.65 / 28.51 / 27.26 / 25.60 |
| Footbridge notice | 21.78 / 21.24 / 21.83 / 22.00 | 43.34 / 45.08 / 43.83 / 44.79 | 25.61 / 25.59 / 25.79 / 25.19 |

### How much of the difference came from the network?

Online saved one verification sweep **in total across four prompts** against frozen network pricing on each WAN profile. Both savings occurred on the science prompt.

| Profile and policy | Decode passes | Accepted / offered | Mean depth | Mean injected wait | Mean time outside shaper |
|---|---:|---:|---:|---:|---:|
| Mixed, frozen | 102 | 150 / 255 | 2.50 | 28.69 s | 26.72 s |
| Mixed, online | 101 | 151 / 256 | 2.53 | 28.43 s | 20.40 s |
| 8 Gbps, frozen | 105 | 147 / 229 | 2.18 | 9.19 s | 18.40 s |
| 8 Gbps, online | 104 | 148 / 238 | 2.29 | 9.11 s | 20.62 s |

On mixed homes, online took 11.9% less wall time than frozen pricing but saved only 0.26 seconds of simulated wait per request. At 8 Gbps it took 7.7% longer even though waits fell by 0.08 seconds. Most of the difference occurred outside the shaper, which includes the model, worker service, process communication and host scheduling.

The main averages include every sample. For sensitivity, excluding only the science prompt brings the mixed-home means to 43.73 s online and 44.49 s frozen. At 8 Gbps the other three prompts average 25.68 s online and 25.69 s frozen. The present data cannot separate a repeatable controller benefit from timing variability.

## Calibration

Each price predicts the next step before it begins. We score both the frozen and updated prices on the **same realized online batch**. The comparison excludes the first step and positions without room for all three proposals plus a correction. Mean absolute error measures timing prediction accuracy. Lower is better.

| Placement | Steps scored | Frozen error | Online error | Error reduction | Deeper / shallower choices |
|---|---:|---:|---:|---:|---:|
| Local | 109 | 68.88 ms | 52.55 ms | 23.7% | 1 / 8 |
| Mixed homes | 93 | 117.74 ms | 95.04 ms | 19.3% | 4 / 0 |
| 8 Gbps | 96 | 115.35 ms | 57.94 ms | 49.8% | 8 / 3 |

The last column holds prefix and acceptance history constant and asks whether substituting the initial prices would have changed the first differing extension decision. Only 15 of 189 eligible WAN decisions changed. Once a decision changes, later batch boundaries can differ, so these counts do not predict the number of full passes saved.

The controller had enough observations at different depths to update the incremental target-row estimate on 18 local, 54 mixed-home and 49 high-speed steps. Otherwise it retained that prior while updating draft and base costs. On mixed homes the mean estimated cost of an extra candidate changed from 120.24 to 111.35 ms. At 8 Gbps it changed from 110.17 to 108.21 ms.

### Unannounced latency increase

In a separate [offline replay](online-shift.csv), we added 20 ms of RTT at every block starting on the seventh decode pass. That adds 560 ms per pass. The replay held proposal counts fixed and used only earlier observations to price each step.

| Completed delayed steps | Increase predicted on mixed traces | Increase predicted on 8 Gbps traces |
|---:|---:|---:|
| 0 | 0 ms | 0 ms |
| 1 | 9 ms | 7 ms |
| 6 | 293 ms | 255 ms |
| 12 | 420 ms | 420 ms |

After 12 observations the moving window had fully turned over. Four retained prior observations limited the response to 75% of the injected change. This stabilizes noisy estimates but leaves a 140 ms bias under a persistent delay increase. An explicit change detector and a live varying-RTT trial would test whether reducing that prior weight after sustained changes improves latency.

## Target equivalence and recovery

Four local greedy runs supplied 256 reference positions. All **1,024 local speculative** and **2,048 distributed** positions matched both the reference token ID and SHA-256 of the entire 262,144-element FP32 target logit vector. Every request reached its generation cap. These counts represent repeated checks of four continuations. They measure equivalence to the same quantized greedy model, without establishing task accuracy, stochastic decoding parity or long-context behavior.

- All 32 distributed requests together made 23,520 timed expert calls. They corrected 512 draft mismatches and trimmed 838 provisional rows. No correction triggered another network replay of the retained prefix.
- The eight online WAN requests accounted for 5,964 calls, 125 corrections and 195 trimmed rows. The checker reconstructed each pre-step estimate and verified that the coordinator's service and delay timers fit inside each native target duration.
- Separate local and distributed probes forced matching prefixes of length 0, 1, 2 and 3. The verifier removed 3, 2, 1 and 0 rows, respectively. All 14 positions including the continuation matched the greedy reference. The unshaped distributed probe used 168 additional calls excluded from the benchmark.

## Experiment design and limitations

- **Controls.** The four [public prompts](../tools/network-prompts.json) from the [frozen-cost study](network-mtp.md) cover lunar phases, Python word counts, warehouse arithmetic and a footbridge notice. They contain 35, 40, 53 and 62 input tokens. This study reran the controls with a 64-token output budget. The local run also included greedy inference. The measured times all come from this study.
- **Model.** The quantized Nano Preview UD-IQ2_XXS target and MXFP4 MTP head use pinned files and reference CPU arithmetic. Greedy keeps the head resident but inactive. All speculative modes verify one pending input and at most three draft rows in a causal target pass. `3` requests three candidates when the generation budget allows. `auto` uses confidence and recent prefix acceptance. `net` adds frozen network and compute prices. `online` starts at those prices and learns from recent steps within that request. The initial compute estimates are 400 ms per step and 110 ms per additional row.
- **Placement.** The coordinator retains the 3.22 GiB compact spine, 3.29 GiB head, router, attention, recurrent state and shared experts. Four worker processes hold seven distinct routed blocks each. Every distributed prefill and decode pass traverses all 28 routed blocks. Per-participant weights are 6.51 GiB on the coordinator and 5.34–5.53 GiB per bank, compared with 28.21 GiB in the full local comparison. These are weight sizes. The test did not constrain each process to a physical 16 GiB system.
- **Hardware.** A single Windows PC with a Ryzen 9 9950X3D and 128 GiB RAM ran all processes with eight CPU threads per process. The AMD GPU remained disabled. Mixed AMD and NVIDIA worker selection remains available but untested in these measurements.
- **Transport.** Real application frames used local mutually authenticated TLS connections. The coordinator added directional propagation and serialization waits. No requests crossed the public internet. Byte counts exclude TLS and packet headers. Physical loss, contention, retransmission and jitter were not simulated. Operators can see activations, routing metadata, batch lengths and timing. This is a functional parity check with trusted workers.
- **Timing.** Each workload had one full-depth warmup without injected delay. Each timed request began with empty sequence state, fresh acceptance counters and empty calibration history. Order rotated across prompts and links. Engine wall time includes prefill, drafting, target computation, logit hashing, rollback, synchronization and simulated waits. Loading, tokenization, state clearing, warmup, the recovery probe and report validation are outside the timed matrix. There was one observation per prompt, policy and placement. CPU scheduling, background load and paging can change the measured ordering.

### Residential paths

| Profile | Request Mbps | Return Mbps | RTT | Propagation per pass |
|---|---|---|---|---:|
| [Mixed homes](../tools/residential.json) | 300 / 500 / 1,000 / 1,000 | 25 / 100 / 1,000 / 1,000 | 30 / 45 / 12 / 60 ms | 1.029 s |
| 8 Gbps | 8,000 | 8,000 | 12 ms | 0.336 s |

Mixed homes limits each direction by the slower of the sender and receiver. The coordinator has 1 Gbps symmetric access. The workers have 25 Mbps, 100 Mbps, 1 Gbps and 8 Gbps uplinks. The 8 Gbps profile changes both rate and RTT. The timed runs use fixed paths throughout a request. The separate latency-shift analysis uses recorded timings only.
