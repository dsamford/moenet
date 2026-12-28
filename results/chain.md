# Direct worker execution on Mistral 5 Nano

[Run the experiment](../docs/chain.md) · [Summary](chain-summary.csv) · [Requests](chain-requests.csv) · [Per-link measurements](chain-edges.csv) · [Standalone worker check](chain-operator.csv)

**Routing and codec decisions have different payoffs.** On the same set of generated tokens, direct adaptive execution reduced residual traffic from 32.94 to 19.66 MB per request compared with compact raw forwarding. Only 8.07 MB crossed the coordinator, down 75.5%. The other 11.59 MB traveled between workers. The coordinator made one blocking call per pass while the model still executed all 28 routed layers in order.

**Direct raw had the lowest observed distributed mean at 23.34 s. Direct adaptive sent the fewest bytes.** Direct adaptive averaged 25.48 s, 8.4% shorter than compact raw and 3.3% shorter than compact fixed compression. It beat compact raw in 13 of 16 pairs and compact fixed in 8 of 16. Local responsive MTP averaged 18.19 s. No distributed configuration was faster than local responsive MTP across this workload.

## Measured requests

Each cell gives mean seconds per request over four prompts, including prefill and all verification and correction work. Lower is faster. The last column pools generated tokens per second for direct adaptive execution.

| Profile | Hub raw | Hub fixed | Hub adaptive | Direct raw | Direct adaptive | Direct adaptive tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Mixed residential | 30.21 | 27.20 | 24.31 | 24.45 | 25.71 | 2.14 |
| 25 Mbps cable | 32.22 | 30.73 | 28.31 | 27.07 | 30.58 | 1.80 |
| 8 Gbps | 23.61 | 23.60 | 21.22 | 20.84 | 23.00 | 2.39 |
| 8 Gbps with RTT change | 25.23 | 23.86 | 20.53 | 21.00 | 22.62 | 2.43 |
| **All requests** | **27.82** | **26.35** | **23.59** | **23.34** | **25.48** | **2.16** |

Local greedy took 26.15 s per request. The local responsive controller reached 3.02 tokens/s with a mean first token at 2.91 s. Direct adaptive took 4.41 s to the first token, compared with 4.71 s for compact raw and 4.48 s for compact fixed. Cable first-token latency increased from 6.16 s for compact raw to 6.34 s for direct adaptive.

All five distributed modes use responsive speculative depth. Hub fixed means always attempting the previous lossless exponent codec. Hub adaptive uses the same four coordinator calls with per-direction choices. Direct raw isolates the graph and route change. Direct adaptive combines both changes.

| Mode | MB per request, all links | Compressed frames / transfers | Mean codec time | Estimated net saving vs same rows on raw hub |
|---|---:|---:|---:|---:|
| Hub raw | 32.94 | 0 / 3,008 | 0 ms | 0 ms |
| Hub fixed | 27.94 | 3,016 / 3,016 | 237 ms | 52 ms |
| Hub adaptive | 31.96 | 537 / 3,024 | 45 ms | 209 ms |
| Direct raw | 20.51 | 0 / 1,885 | 0 ms | 955 ms |
| Direct adaptive | 19.66 | 538 / 1,890 | 55 ms | 1,154 ms |

The adaptive hub saved more estimated time than fixed compression while sending more bytes. A byte saved on a 25 Mbps uplink is worth 320 times as much serialization time as a byte saved at 8 Gbps. Across the direct adaptive run, about 954 ms of the estimated per-request saving came from routing and 199 ms from compression after codec time. Together they explain about half of the 2.34 s observed difference from raw hub forwarding.

### What the link measurements explain

The wall times include changing CPU load, TLS, copies, MTP decisions and scheduling. For example, both direct modes sent only raw frames on steady 8 Gbps, yet their mean wall times differed by 2.16 seconds. Their shapers differed by less than 3 ms per request. The separate trials cannot establish a repeatable throughput ranking.

For a more controlled comparison, the table below uses the actual rows of the direct adaptive trial. For each request it prices sending those same rows through a raw hub, then along the raw direct route, then along the direct route with measured frame lengths. Codec work is the observed time spent encoding and decoding at all endpoints. Positive net savings are reductions versus raw hub forwarding, holding the schedule constant.

| Profile | Routing saved | Serialization saved | Codec cost | Net saved | Extra peer RTT budget |
|---|---:|---:|---:|---:|---:|
| Mixed residential | 1,317 ms | 237 ms | 69 ms | 1,485 ms | 42.6 ms |
| 25 Mbps cable | 1,395 ms | 782 ms | 152 ms | 2,025 ms | 56.8 ms |
| 8 Gbps | 440 ms | 0 ms | 0 ms | 440 ms | 12.3 ms |
| 8 Gbps with RTT change | 665 ms | 0 ms | 0 ms | 665 ms | 18.7 ms |

The last column is an estimate of how much additional round-trip delay **on each of the three peer links** would erase the modeled saving. Worker locality matters even at 8 Gbps. At the same 12 ms RTT everywhere, propagation alone falls from 48 to 30 ms per sweep. At the mixed rates it falls from 147 to 96 ms. The direct route can lose its advantage if the workers are close to the client but far from each other.

### Where the adaptive codec ran

The controller starts from the declared rate, then adapts to the measured compression ratio and local encode time, one link at a time. It never changes the FP32 payload delivered to a worker. Counts below cover all prefill and verification batches on the direct route. The last column averages serialization saved minus measured codec work per request.

| Profile and direction | Mbps | Compressed / frames | Net ms |
|---|---:|---:|---:|
| Mixed, coordinator → W0 | 300 | 3 / 93 | −0.3 |
| Mixed, W0 → W1 | 25 | 93 / 93 | 155.0 |
| Mixed, W1 → W2 | 100 | 58 / 93 | 12.8 |
| Mixed, W2 → W3 and W3 → coordinator | 1,000 | 0 / 186 | 0 |
| Cable, first four links | 25 | 380 / 380 | 630.8 |
| Cable, W3 → coordinator | 300 | 4 / 95 | −0.5 |
| Steady 8 Gbps, all links | 8,000 | 0 / 475 | 0 |
| 8 Gbps with RTT change, all links | 8,000 | 0 / 475 | 0 |

The occasional 300 Mbps samples had a small cost. At 100 Mbps the decision changed during inference. The measured gain at 25 Mbps was much larger. At 8 Gbps the controller avoided the codec altogether, including during the RTT change. Transit time saved by compression depends on bytes and bandwidth, while both encodings pay the same propagation delay.

## Correctness, recovery and placement

All **4,400 generated positions in 80 simulated WAN requests** matched the local greedy token IDs and SHA-256 fingerprints of the complete FP32 target logit vectors. Text, stopping behavior and shared proposal prefixes matched. Across the five suites, 974 verification steps accepted fewer tokens than proposed. Workers rolled back 1,139 speculative rows with no target replay required. These checks establish parity on this corpus and CPU engine.

The audit recalculates each transfer and codec decision from the recorded schedule, checks all worker counters, enforces committed positions after rejection, and bounds measured link, compute and codec time against target timers. Each mode also ran a separate unshaped 14-token probe with forced accepted prefixes of length zero through three. The direct adaptive trial alone executed 378 full target sweeps and 10,584 routed layer evaluations. All four workers saw the same starting position in each sweep. The 193 verification steps that accepted fewer tokens than proposed trimmed 228 speculative rows.

A separate test launched four standalone Node worker programs with their own native processes and loopback-only TCP listeners. The 109-token transit prompt crossed the chain as 64 and 45 prefill rows followed by 10 verification passes. All 32 output tokens and target hashes matched [local inference](segments-prefill-local.json), and the forced-recovery probe passed. The 12 traversals carried 1,920 additional bytes of worker telemetry. This used the same operator path as `--peers`, with no synthetic delays. The report identifies the loopback endpoints. It does not measure an external connection.

V4 puts dense block 11 on W0. The coordinator has 103 target tensors and a separate MTP head. Workers have 240, 225, 240 and 240 target tensors. Weight assignments including the head are 4.59, 6.02, 6.40, 6.02 and 5.27 GiB. The full target file is 24.92 GiB, above the 16 GiB budget of any one simulated participant. The deployment uses all four workers, with one copy of each target tensor. These file budgets exclude runtime state and scratch allocations. They do not prove that five small physical machines will have enough RAM or VRAM.

## Scope

- The pinned Nano IQ2_XXS target and MXFP4 learned head ran on CPU using eight threads. Four native worker processes and the coordinator shared one Windows machine. The AMD device stayed disabled. Mixed-vendor GPU output and timing remain untested.
- The benchmark used real model execution, mutual TLS over loopback and application-level delay simulation. There was no physical residential WAN. The mixed profile gives a 1 Gbps client four workers with 25, 100, 1,000 and 8,000 Mbps upload, and client RTTs of 30, 45, 12 and 60 ms. Pairwise worker RTTs use the mean of their client RTTs. The 25/300 Mbps cable profile uses 30 ms RTT. The 8 Gbps profiles use 12 ms, with a 20 ms RTT increment for decode passes 7–14 on the surge profile.
- Each configuration ran once per prompt and profile in a separate suite. The order was local, direct adaptive, compact raw, direct raw, compact adaptive and compact fixed compression. Initialization and warmups are excluded. Throughput includes prefill and all 220 generated tokens across physics, sorting, inventory and notice writing. Inventory ended at 28 tokens. The other three reached 64.
- These are public prompts and trusted worker experiments. Each worker can see residual activations and local route choices. TLS protects data in transit. Neither forwarding nor lossless compression prevents inference about the prompt by a participating worker.

The complete evidence is in the [local](chain-local.json), [compact raw](chain-base.json), [compact fixed](chain-fixed.json), [compact adaptive](chain-adaptive.json), [direct raw](chain-direct.json), [direct adaptive](chain-both.json) and [standalone](chain-loopback.json) reports.
