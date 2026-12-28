# Mistral 5 Nano · Expert offload over a simulated WAN

The [next experiment](speculation.md) measures compact partitions, batched verification and mixed residential connections.

27 December 2026 · [Runtime guide](../docs/wan.md) · [Original local controls](README.md) · [Benchmark CLI](../runtime/wan.mjs)

**Keep interactive decoding local when it fits.** With every routed block on a separate process from the spine, one more generated token needs 28 sequential exchanges. Even with all ten experts at a site batched into one call, the example cable path spends **840 ms on propagation per decode step** before any computation or byte transfer.

## CPU and RTX 5090 with the same expert placement

In the [matched benchmark](wan-matched.json), CPU handled 14 routed blocks and the RTX 5090 handled the other 14 through Vulkan. Both participated in each full-model request. One local run used the original in-process graph before the distributed sweep and another repeated it afterwards. The local loader confirmed all 28 GPU matrix assignments in both cases. Distributed calls consumed the outputs from both processes. All runs used 28 input tokens and the same 12-token capped response.

| Placement | First visible text | Request wall | End-to-end tok/s | Server decode tok/s | Injected wait |
|---|---:|---:|---:|---:|---:|
| Local control, two warm calls | 2.36 s | 5.25 s | 2.29 | 3.17 | 0 |
| Distributed loopback | 2.24 s | 4.80 s | 2.50 | 3.50 | 0 |
| Simulated fiber, 12 ms RTT, 1 Gbps each way | 3.81 s | 9.68 s | 1.24 | 1.53 | 4.49 s |
| Simulated cable, 30 ms RTT, 25 Mbps up, 300 Mbps down | 6.77 s | 17.31 s | 0.69 | 0.85 | 12.18 s |

The two local warm durations were 6.26 and 4.23 seconds. The table averages local times and pools throughput by elapsed time. Loopback falls inside that range. Fiber and cable both took longer than either local control. Compared with the local mean, the fiber request took 1.84 times as long and cable took 3.30 times as long. The cable profile added 12.51 seconds relative to loopback, of which 12.18 seconds were measured pacing delays.

Each profile has one warm distributed observation. Read the timing as an illustration of the latency cost on this host. For each row in the JSON the mode field describes the CPU spine. The local `referenceTensors` and distributed `network.workers` identify the expert placements. The separate CPU-only series was measured under different host load and should not be used to estimate a GPU speedup.

## Results with two CPU workers

The [full-graph CPU report](wan-cpu.json) used the same 28-token public prompt, 12 generated tokens and four CPU threads per process. All warm calls produced identical visible output and reached the configured length limit. The reported timings exclude startup and cold requests. Each row is one observation.

| Placement | First visible text | Request wall | Generated tok/s including prefill | Server decode tok/s | Injected wait |
|---|---:|---:|---:|---:|---:|
| In-process CPU | 3.83 s | 8.33 s | 1.44 | 2.02 | 0 |
| Two workers, loopback | 5.10 s | 10.55 s | 1.14 | 1.62 | 0 |
| Two workers, 12 ms, 1,000/1,000 Mbps | 6.38 s | 15.69 s | 0.76 | 0.96 | 4.47 s |
| Two workers, 30 ms, 25/300 Mbps | 9.54 s | 25.14 s | 0.48 | 0.58 | 12.20 s |

Rates are ordered client upload / download. Total application traffic was **3,447,808 bytes up and 3,360,448 bytes down** for each distributed request. Prefill ran in batches of 24 and 4 rows. Eleven more single-row steps completed generation. Each of the two processes owned 14 routed blocks, completed 182 calls and returned 546 weighted vectors. There were 364 calls in total. Startup probes were excluded.

| Profile | Propagation budget | Serialization budget | Measured wait | Excess wait |
|---|---:|---:|---:|---:|
| Fiber | 4,368 ms | 54.47 ms | 4,467.68 ms | 45.22 ms |
| Cable | 10,920 ms | 1,192.91 ms | 12,201.04 ms | 88.13 ms |

For **one additional decode step**, 28 frames carry 88,704 bytes up and 86,464 bytes down. At 25/300 Mbps these take about 30.7 ms to serialize in total. Cutting both payloads in half saves about 15.3 ms, while removing one dependent round trip saves 30 ms of propagation. The best possible network-only rate at the cable setting is approximately 1.15 tokens/s. This calculation describes ordinary one-token decoding. Prefill and speculative verification amortize latency differently.

## Limiting remote work to two blocks

The [two-site report](wan-two-sites.json) offloaded only GGUF blocks 3 and 4, one per CPU worker. All placements returned the same complete 42-token answer and stopped naturally. These requests had a different output length from the 12-token trial.

| Placement | First visible text | Wall | End-to-end tok/s |
|---|---:|---:|---:|
| In-process CPU | 5.69 s | 33.30 s | 1.26 |
| Two remote sites, loopback | 3.32 s | 17.67 s | 2.38 |
| Two remote sites, simulated cable | 3.70 s | 20.55 s | 2.04 |

The cable run made 86 calls and transferred 436,352 bytes up and 425,312 down. Measured network wait was 2.74 seconds. The 2.88-second difference between loopback and cable is consistent with that delay. The earlier local control was unusually slow on this busy host. Its timing cannot establish an offload speedup. The dependable benefit of selecting fewer sites is the smaller network budget, two round trips per decode step instead of 28, at the cost of keeping more experts local.

## Verification on live inputs

The independent [audit command](../runtime/wan/audit.mjs) runs the original local branch beside each distributed branch. Both see the same IDs, weights and activation. Generation consumes the worker's vector. The CPU spine compares all 768 returned values per row with the fixed tolerance `1e-4 + 1e-3 * abs(local)`. These are separate four-token runs without WAN delays. Their duplicate computation is excluded from performance results.

| Workers | In-graph reference | Result |
|---|---|---|
| [Two CPU processes](wan-audit-cpu.json) | CPU | 868 vectors, zero absolute difference |
| [CPU and RTX 5090](wan-audit-hybrid.json) | CPU everywhere | CPU matched. 282,376 of 333,312 Vulkan output values exceeded tolerance. Maximum absolute difference 0.28924. |
| [One CPU site and one Vulkan site](wan-audit-match.json) | Same device per site | 62 vectors, zero absolute difference |
| [First 14 sites](wan-audit-first.json) and [last 14 sites](wan-audit-last.json) | CPU sites against CPU, Vulkan sites against Vulkan | 434 vectors per group, zero absolute difference across both groups |

The device-matched GPU checks are separate runs with half the routed blocks dispatched in each. This kept the two copies of the GPU expert weights within the available VRAM. The reference logs identify both overridden matrices for every GPU site. The tests isolate a difference between CPU and Vulkan execution of this quantized path. They do not identify a particular kernel as its cause. Preserve device placement when comparing throughput. Cross-backend output parity remains unqualified.

## Measurement limits and decision

These are same-host experiments with real generation and worker computation. The host was a Windows Ryzen 9 9950X3D workstation with 128 GiB RAM and one enabled RTX 5090. The Radeon remained disabled. CPU load varied and sometimes reached 100%. The patched llama.cpp b13735 engine used the verified 26.8 GB IQ2_XXS GGUF, context 1,024, greedy seed 42, reasoning budget zero, MTP disabled and no prompt caching. Workers used four threads where applicable.

The link budget includes application headers, latent activations, expert IDs and gate weights. It excludes packet framing, congestion, losses, encryption and Internet routing. The coordinator exchanges plaintext with trusted local processes. All processes have access to the same checkpoint. The experiment does not establish a memory-capacity win, an untrusted-worker privacy guarantee, a cross-vendor result or performance on a physical WAN.

An initial pilot showed Windows timer rounding above the requested delay. It was stopped by terminating one controlled worker. The client exited with a worker error and did not emit a successful report. The reported runs use deadline-based pacing and separate actual wait from the ideal link budget. With one warm sample per network profile, timing differences should be treated as observations. Host scheduling, worker-side compute and IPC account for the remaining wall time.

**Recommended next experiment.** Hold the placement and workload constant while sweeping the number of offloaded sites. Include repeated, interleaved local controls and compare time to first visible text, total generation time, and peak resident memory. Test coarse partitions or whole-session placement before adding user-facing WAN decoding. Keep the current plaintext experiment confined to trusted machines and public inputs.
