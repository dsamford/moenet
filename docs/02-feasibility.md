# 2 · Feasibility and economics

[Decision record](../README.md) / [Evidence](01-evidence.md)

All calculations here are analytical scenarios. MB and GB are decimal, MiB and GiB are binary. Mbps is megabits per second of **usable** throughput. Use actual path measurements, including the slower worker upload. A workload that passes a lower bound may still miss the service target. Failure of a necessary bound is enough to reject the configuration.

## 2.1 Count synchronizations first

A token cannot enter the next block until its residual has been updated with every required expert contribution. On [Mistral 5 Nano](00-nano.md) the spine can start the routed path from the pre-mixer shortcut. The proposed split sends a latent input for expansion, receives the expanded vector, applies clamped squared ReLU locally, then sends the result for contraction and receives the latent contribution. On a SwiGLU control, gate and up are paired in the first round instead. Count **two dependent round trips per remote layer** for a single routed path. Different experts in a layer can run concurrently. Top-k therefore increases fan-out and tail latency without necessarily multiplying the number of serial rounds.

| Boundary | Critical-path network work for one ordinary decode step | State and exposure |
|---|---|---|
| Whole remote replica | Prompt admission, then continuous result stream. No application response from the user needed for each token. | Replica owns KV, routing, logits and sampler. Its trust boundary must be authorized. |
| Two contiguous stages | One activation crosses the cut. Last stage samples and feeds token ID back to first. Roughly one inter-stage RTT per step on symmetric paths. | Each stage retains KV for its own blocks. Both see sensitive values. A client-mediated star can cost more. |
| Whole FFN experts, trusted | Typically one dispatch/return barrier per layer with a remote selection. | Worker sees hidden state and route. Only within one approved pool. |
| Split linear projections, encrypted | Two barriers per remote layer for the proposed dependency graph. Layer time follows the slowest required path, including retries. | Client retains attention, gate logic, nonlinearity, cache and keys. Workers observe transport and job metadata. |

For uniform RTT r and L remote layers, the bank's floor is 2Lr. At 30 ms, 24, 32, 48 and 60 layers consume **1.44, 1.92, 2.88 and 3.60 seconds** respectively. Real traces should sum per-layer completion on the dependency graph, including overlap of independent experts. A regional gateway substitutes its worker path for the residential path. Moving only the relay changes neither the computation boundary nor the number of dependencies.

## 2.2 Speculation is a measured optimization

For a chain of K proposals with independent constant conditional acceptance a and one bonus or correction token, expected committed output C is the sum of a^i for i from 0 through K. More generally, sum the probabilities of accepting each prefix, including the empty prefix. Stop at EOS. Measure total committed output divided by total time over many cycles. [Speculative decoding, Eq. 1](https://proceedings.mlr.press/v202/leviathan23a.html)

**Base experiment · 28 Nano routed blocks, two rounds, a = 0.8.** With native three-token drafts under the chain assumption C=2.952. At 12 ms the 672 ms propagation cost already exceeds the 590.4 ms budget for five tokens/s. At 2 ms the remaining budget is 478.4 ms. These exclude any remote MTP operations. See the [Nano budget](00-nano.md) for payloads, shortcut overlap and memory.

**Mixtral comparison · 32 remote layers, two rounds, a = 0.8.** These ceilings assume no computation, queue, serialization, loss or rejected service requests. The right column is the entire remaining cycle budget for K=8 at 5 committed tokens/s.

| RTT | Propagation per cycle | K=0 ceiling | K=8 ceiling | K=16 ceiling | Time left at K=8 |
|---:|---:|---:|---:|---:|---:|
| 0.5 ms | 32 ms | 31.25 | 135.28 | 152.73 | 834 ms |
| 2 ms | 128 ms | 7.81 | 33.82 | 38.18 | 738 ms |
| 12 ms | 768 ms | 1.30 | 5.64 | 6.36 | 98 ms |
| 30 ms | 1,920 ms | 0.52 | 2.25 | 2.55 | −1,054 ms |
| 60 ms | 3,840 ms | 0.26 | 1.13 | 1.27 | −2,974 ms |

K=8 gives C=4.329. K=16 gives 4.887, only 12.9% more output under the assumption. At 12 ms and K=8 a 1 Gbps sender can transmit at most about 12.2 MB in 98 ms **if all serialization is additional to propagation and there is no other cost**. Do not substitute a prefill MB/token value to price this cycle.

Three effects determine whether the optimization survives.

- **Batch fill.** Steady-state verification may process the previous committed root plus K draft rows. With nine independently uniform top-2 rows over eight experts, expected distinct experts per layer are 8 × (1 − 0.75^9) = 7.40. A fixed block of 256 positions per contacted expert would use about 18 / (7.40 × 256) ≈ 0.95% of those slots if each routed row consumes one slot and there is no other packing. This is a toy packing model. Use the provider's actual block layout, padding and count of ciphertexts. Multiple users cannot automatically share a block across unrelated keys and policies.
- **User-visible pauses.** Even perfect acceptance at 12 ms still delivers bursts separated by at least 768 ms on this path. A 500 ms maximum-gap target for typical cycles demands RTT below 7.81 ms before all other costs. Count time between verified chunks as well as per-token averages. Streaming guesses would change product semantics.
- **Expert locality.** With independent probability h that an individual selection is local, expected remote layers in an ordinary step are L × (1 − h^k), using k for experts chosen per token. At 99% hits, 48 layers and k=8 still imply 3.71 remote layers. Extending the independence assumption to nine rows gives 48 × (1 − 0.99^72) = 24.72 remote layers per sweep. Real placement and sequences correlate. Measure the fraction of layers where *all* selected experts are local, conditional on phase and domain.

With local reference speed S tokens/s, the proposed 2× target needs mean cycle time below C/(2S) seconds at equal quality. For S=2.5 and K=8 this leaves 866 ms total or just 13.53 ms uniform RTT with everything else free. To evaluate a full request, include prefill, first token, retries, verification and last-token delivery. The crossover is a surface over workload, hardware, privacy and network, not a universal fiber threshold.

## 2.3 Directional transfer budgets

For one cycle let U and D be measured MB up and down, u and d effective Mbps, and R the dependency-chain propagation time in seconds. Independent lower bounds are R, 8U/u and 8D/d. Their maximum allows ideal overlap. R + 8U/u + 8D/d represents a no-overlap schedule before computation. Real dependency constraints, queuing, client work, congestion and the slowest worker can make either estimate optimistic. Include the slowest per-worker link, shared gateway bottleneck and relay legs in measured admission. Do not double count a measured RPC duration by adding serialization again.

**Historical volume sensitivity only.** Applying the withdrawn paper's 4.59 MB to its own 1,024-row workload yields 4,700.16 MB total. At 8.94 it is 9,154.56 MB. The direction split is unknown. The following is a what-if using the smaller total, excluding the 23 GB hint, RTT and compute. [Historical Tables 8–9](https://arxiv.org/html/2609.35883v1)

| Uplink / downlink | Assumed upload share | Directional floor | No-overlap transfer |
|---|---:|---:|---:|
| 50 / 500 Mbps | 25% | 188.0 s | 244.4 s |
| 50 / 500 Mbps | 50% | 376.0 s | 413.6 s |
| 50 / 500 Mbps | 75% | 564.0 s | 582.8 s |
| 1 / 1 Gbps | 50% | 18.8 s | 37.6 s |
| 10 / 10 Gbps | 50% | 1.88 s | 3.76 s |

Even with a perfect split, 1 Gbps symmetrical cannot move that volume in 2 s. At equal halves each direction would require 9.4 Gbps before overhead. The 23 GB initial download alone takes at least 184 s on 1 Gbps. Count its cached disk usage, random reads, RAM residency and replacement per model version. An input-dependent hint fetch can disclose the route.

**Plaintext comparison.** For hidden width H, bytes per element b, L layers and f distinct remote destinations each returning one vector, dispatch plus combine is 2LHbf bytes per token. Qwen3 with f=8 and BF16 gives 3 MiB/token or 6 GiB per 2,048-token prefill. A single block cut moves 4 KiB/token forward, 8 MiB for the same prompt, plus control and token feedback. This 768× difference comes from changing the boundary. Grouping destinations may save bytes if the group is allowed to combine. These counts exclude headers and cannot price the encrypted path.

A 2,048-element INT8 vector with one 2-byte scale per 128 entries occupies 2,080 bytes. Relative to 4,096 bytes, a 100 Mbps link saves 161 microseconds per vector, or 16 microseconds at 1 Gbps. If the extra encode, copies, scale and decode cost exceed that benefit on the critical path, keep the raw vector. Benchmark prefill independently.

## 2.4 Client and worker capacity

[Nano sizing](00-nano.md) uses the hybrid architecture. The two controls below use different formulas. Use the model configuration and checkpoint digest for admission. Assumptions are dense SwiGLU experts with three matrices, BF16 KV, no sharing, one sequence, no speculative scratch or allocator overhead. [Mixtral configuration](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/main/config.json) · [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)

| Quantity | Mixtral 8×7B Instruct v0.1 | Qwen3-30B-A3B |
|---|---:|---:|
| Layers × experts, top-k | 32 × 8, 2 | 48 × 128, 8 |
| Hidden × expert intermediate | 4,096 × 14,336 | 2,048 × 768 |
| Ideal INT4 expert, 3HI/2 bytes | 84 MiB | 2.25 MiB |
| Ideal all routed INT4 weights | 21 GiB | 13.5 GiB |
| Example Q4_K_M full artifact | [26.44 GB](https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF) | [18.6 GB](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/tree/main) |
| KV per token, 2 × layers × KV heads × head width × 2 B | 128 KiB | 96 KiB |
| KV at 8,192 / 32,768 total positions | 1 / 4 GiB | 0.75 / 3 GiB |
| Minimum hosts at 16 layer-experts each, one / three copies | 16 / 48 | 384 / 1,152 |

A 16-expert limit uses just 36 MiB of ideal Qwen INT4 weights or 1.31 GiB for Mixtral. Bundle by **usable resident bytes and service rate**, including scales, precomputed material, unpacked weights and scratch. A single Qwen expert takes 189 ms to fetch at 100 Mbps before RTT. Preload and warm all required weights before marking a route ready.

For Mixtral the non-expert portion is approximately 1.61B parameters, about 3 GiB at BF16. Add 1 GiB KV at 8K, a 1–3B draft model (about 0.47–1.40 GiB ideal INT4 plus its own KV), system reserve, buffers, hints and runtime. Estimate host RAM, VRAM and unified memory separately. Test peak allocation during speculative rollback and failover. Reject a placement that relies on swapping. Do not copy a 4–10% spine assumption across architectures with shared experts or different attention.

For local Mixtral one decode step can touch 64 experts. Ideal cold INT4 reads are 5.25 GiB × (1 − local byte hit rate) per step. At 50% hits and 7 GiB/s of effective storage that alone is 375 ms. A warm page cache, CPU execution, overlapping prefetch and approximate routing yield different crossovers. Benchmark actual reads and stalls, never just advertised sequential bandwidth.

## 2.5 Aggregate capacity, tails and economics

For each metro, model and policy, estimate completed work per second as the minimum of demand, coordinator capacity, spine throughput, regional ingress and egress divided by bytes per work unit, and **each expert's** available service rate divided by expected calls to that expert per unit. Use work units such as committed tokens at a fixed input/output mix. Charge rejections, padding, retries and checks to that mix. If a hot expert serves 1,000 calls/s and receives 0.4 calls/output token, it caps the pool at 2,500 output tokens/s even with spare capacity everywhere else.

| Scale | What to build | Evidence required to expand |
|---|---|---|
| 100 peers | One directory, one metro with complete backbone coverage, public batch queue, warm admission and coordinator fallback. | Per-profile coverage under churn, load distribution, queue tails, actual fraction of bytes served by volunteers. |
| 10,000 peers | Regional schedulers, partitioned inventory, signed snapshots, local decision caches. Optional replicated provider records. | Directory failover, observed independent capacity growth, relay costs, placement and traffic locality. |
| 100,000+ peers | Federate regions and operators, delegate quotas and signed policy roots. Keep exact queues local. | Replay real traces at scale, including correlated ISP loss and multi-region failures. Avoid inferring a global SLO from a metro pilot. |

A 60 s lease refreshed every 20 s at 100,000 peers produces 5,000 refreshes/s before replicas. At 1 KiB each this is 5.12 MB/s raw, quite different from one DHT write per expert. Stale membership is a hint, never a reservation.

- Independent 99.9% success per RPC gives only 0.999^128 ≈ 88.0% first-pass success for one Mixtral two-stage step with two destinations per layer. At 384 calls it is 68.1%. Real failures correlate. Avoid treating these illustrations as service availability.
- At 128 independent calls there is a 99.86% chance at least one exceeds its own p95. Hedging all calls at p95 tends toward 5% extra attempts before cancellation costs. Budget hedges by spare capacity and remaining deadline.
- Losing 30% of the starting peers in one hour under a constant hazard corresponds to a per-minute loss probability of about 0.59%. Also inject burst failures, correlated residential sleep, network partitions and reconnect storms.

**Unit cost.** Divide all allocated spend by successful requests meeting quality and service objectives. Include paid and idle GPU/CPU time, donor energy, storage, downloads, traffic by billed direction, relay, verification, duplicate work, failure reserve, support and abuse response. Show both operator cash cost and total resource cost. For a fixed prompt mix also report cost per million committed output tokens and goodput per reserved GPU-hour.

Illustrative prices only. At $0.05 per billed GB, billing all 4.70016 GB once would cost $0.235 per historical window. A $1.50/hour regional server delivering 100 useful output tokens/s while busy at 50% utilization costs $8.33 per million output tokens before other items. They represent different workloads. For a **matched** comparison, if the alternative saves $0.02 of compute per request and traffic costs $0.05/GB, the budget is 0.4 additional billed GB per request before any other cost. Use actual quotes and successful work for each lane.

## Reproducing the screen

[nano.mjs](../tools/nano.mjs) prints the base case. [feasibility.mjs](../tools/feasibility.mjs) prints the two control scenario tables. Its exported functions accept other values. With a JSON array argument it summarizes one stream of non-overlapping measured decode cycles. Use whole client wall intervals, sum bytes across concurrent attempts once and include failed intervals with zero commits. Exclude prefill and report it separately. Never sum durations of simultaneous branches. [Example](../tools/example-cycles.json) · [Tests](../tools/feasibility.test.mjs)

[Next · Architecture](03-architecture.md)
