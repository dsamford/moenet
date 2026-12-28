# Mistral 5 Nano · Memory pooling and batched verification

The [learned drafter experiment](learned-drafting.md) tests Nano's pretrained MTP head across the full 28-block split. This earlier study uses prompt lookup.

27 December 2026 · [Build and reproduce](../docs/speculation.md) · [All timed rows](spec-summary.csv) · [Independent trace checks](../tools/spec-check.mjs)

**Distribution made the checkpoint divisible across smaller weight budgets. Speculation helped when it predicted a long continuation.** Across the main placement sweep, the fastest distributed copy was 4.51 s for 18 output tokens against 3.82 s with the same speculative method locally. The best reason to distribute this model is access to capacity. These short tests establish neither a general speedup nor private inference.

## How much model does one participant need?

The source is a 26,760,020,512-byte Nano Preview UD-IQ2_XXS GGUF. Each offloaded block physically removes its up and down expert tensors from the coordinator. Each bank has seven complete routed blocks. The budget is 16 GiB of weight files per logical node. The full checkpoint exceeds it. The full-file baseline used this host's larger memory and local paging facilities.

| Remote blocks | Coordinator file | Banks | Largest bank file | Peak coordinator working set |
|---:|---:|---:|---:|---:|
| [0](spec-0.json) | 24.92 GiB | 0 | — | 11.63 GiB |
| [14](spec-14.json) | 14.05 GiB | 2 | 5.48 GiB | 5.42 GiB |
| [21](spec-21.json) | 8.54 GiB | 3 | 5.53 GiB | 4.18 GiB |
| [28](spec-28.json) | 3.22 GiB | 4 | 5.53 GiB | 3.13 GiB |

In the [two-node placement](spec-pair.json), two banks share one simulated remote node. The coordinator holds 14.05 GiB and the other node holds 10.91 GiB, leaving 1.95 and 5.09 GiB of their respective allowances. The 30 ms cable copy took 20.56 s greedy and 7.58 s at K=8. The allocation groups the two worker processes under one budget. Co-location itself changes no network delays in this simulator.

The working set column shows the maximum Windows process high-water mark per report, including warmup. The local control also ran two more prompts. CPU mappings are demand-paged and a short sample touches a fraction of the experts. Even local execution had a peak below 16 GiB here. A larger model file than either allowance demonstrates **partitioned storage**, while proof of a RAM or VRAM crossover requires separate constrained machines, longer workloads and paging measurements.

## How much do more remote blocks cost?

Each cell shows **greedy → K=8** in engine seconds including prefill for the same 35-token copy prompt, with 18 new tokens. K is the maximum number proposed per verification. Every distributed result used the actual expert outputs. Uniform profile rates are effective Mbps up/down. Each entry is one warm timed sample.

| Remote blocks | 30 ms · 25/300 | 12 ms · 1,000/1,000 | 12 ms · 8,000/8,000 |
|---|---:|---:|---:|
| 14 | 20.03 → 7.56 | 12.70 → 5.31 | 12.55 → 4.51 |
| 21 | 23.58 → 8.21 | 15.37 → 5.20 | 15.58 → 5.64 |
| 28 | 28.55 → 8.96 | 17.00 → 6.21 | 17.25 → 6.98 |

**Local controls** took 6.95 s greedy, 4.49 s at K=4 and 3.82 s at K=8. Comparing distributed K=8 only to local greedy would credit distribution with gains also available locally.

On the 28-block cable run, greedy evaluated 35 prompt rows and 17 single-token passes. K=8 evaluated the same prompt plus two target batches of nine and eight rows. It accepted all 15 guesses, earned two bonus tokens and used the first token from prefill. Calls fell from 504 to 84. Propagation fell from 15.12 to 2.52 s. Upload fell only from 4,597,376 to 4,590,656 bytes. The 3.19× speedup over distributed greedy came mainly from fewer sequential exchanges. First-token time was still 4.515 s at K=8, since speculation began after prefill.

## Four different residential links in one request

The [mixed residential test](spec-residential.json) used a symmetric 1 Gbps coordinator. The [four peer links](../tools/residential.json) had 25, 100, 1,000 and 8,000 Mbps uploads with 30, 45, 12 and 60 ms RTT respectively. Each peer ran seven blocks in every sweep. The coordinator and worker rates jointly capped each direction. All three runs generated the same 18 tokens as the local reference.

| Copy method | Calls | Propagation | Serialization | First token | Request | Local request |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 504 | 18.522 s | 0.533 s | 4.254 s | 32.221 s | 6.952 s |
| K=4 | 140 | 5.145 s | 0.533 s | 3.890 s | 11.594 s | 4.488 s |
| K=8 | 84 | 3.087 s | 0.533 s | 4.254 s | 8.960 s | 3.817 s |

K=8 delivered 3.60× the throughput of distributed greedy on this prompt. It still took 2.35× as long as local K=8. The peer with the highest advertised bandwidth contributed the most propagation delay, 420 ms of each 1.029 s sweep.

## Is 8 Gbps enough?

The [controlled upload sweep](spec-uplink.json) held return speed at 300 Mbps and RTT at 30 ms across all four banks, K=8. Each request had 84 calls and 2.52 s of propagation. Transfer time is the calculated sum for both directions, injected during the real run. The last two columns are measured.

| Upload | Transfer budget | First token | Full request |
|---:|---:|---:|---:|
| 5 Mbps | 7.464 s | 8.855 s | 15.869 s |
| 25 Mbps | 1.588 s | 5.474 s | 10.376 s |
| 100 Mbps | 0.487 s | 4.499 s | 8.833 s |
| 1 Gbps | 0.156 s | 3.789 s | 8.395 s |
| 8 Gbps | 0.124 s | 4.313 s | 9.197 s |

Increasing upload from 1 to 8 Gbps saves about 32 ms on this trace. A 1 ms RTT reduction saves 84 ms. Host scheduling, inference and page residency varied more than 32 ms. The two 25 Mbps K=8 cable samples took 8.96 and 10.38 s. These data cannot rank close timings or establish that faster broadband slows inference.

## Does speculation help general text?

[Full offload stress trials](spec-stress.json) used the same 30 ms cable profile. The proposal engine copies from earlier committed token history using a three-token match. The target verifies all candidates together. It uses no auxiliary neural model or native MTP weights.

| Prompt | Accepted at K=8 | Passes after prefill, greedy → K=8 | Local seconds, greedy → K=8 | 28 remote blocks, seconds, greedy → K=8 |
|---|---:|---:|---:|---:|
| Copy | 15/15 | 17 → 2 | 6.95 → 3.82 | 28.55 → 8.96 |
| Repeated phrase with mismatches | 2/24 | 17 → 19 | 6.39 → 7.97 | 26.22 → 33.23 |
| Short open-ended prose | No proposals | 17 → 17 | 5.75 → 5.02 | 26.66 → 26.79 |

Rejection required five replay rows, 560 calls and 4.86 MB uploaded, versus 504 calls and 2.48 MB for greedy. The state checkpoints peaked around 57 MB for these short prompts. Prose took the single-token path throughout. Local timing variation on that prompt reflects run noise. A general drafter needs testing on representative completions, with a policy to reduce K when acceptance no longer pays for verification and replay.

## Scope

All 41 timed rows in the eight reports matched their respective local greedy token IDs. Run `npm run spec:check` to recheck the saved traces and print the CSV. The JSON reports preserve per-step timings and accepted counts. The four-bank files were reused unchanged across placements. Timing differences combine the number of remote sites, their identities and the number of worker processes.

One Windows machine, Ryzen 9 9950X3D, four threads per CPU process, Node 22 and the pinned llama.cpp build. All trials used raw completions, greedy target selection and fresh sequence state. Preloading and a warm request per workload precede timing. The AMD device stayed disabled. This series did not exercise the mixed GPU path.

The network used separate native processes, local TCP with mutual TLS, and measured application-level pacing. No public internet peer, provider-grade 8 Gbps link, packet loss or residential contention was measured. Application byte totals omit transport overhead. The coordinator retains the prompt, router, attention state and KV cache. A seven-block bank still sees each assigned latent, all ten selected IDs and weights, along with timing. Independent operators receive different subsets. Confidentiality from those operators remains unproven.
