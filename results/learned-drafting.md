# Learned MTP on Mistral 5 Nano

The [64-token follow-up](adaptive-mtp.md) compares adaptive depth with fixed K=3 and tests recovery after rejecting a draft at every position.

27 December 2026 · [Run the experiment](../docs/learned-drafting.md) · [Local traces](mtp-reference.json) · [Distributed traces](mtp-wan.json) · [Per-request CSV](mtp-requests.csv) · [Grouped CSV](mtp-summary.csv)

**The trained head reduced average request time on every distributed profile. Local MTP remained fastest.** All 40 final completions matched the local greedy token IDs for their prompts. The 32 distributed requests used all 28 routed blocks on every pass and made 10,864 checked bank calls. The tests also compared individual proposals and rollback decisions with the matching local trace.

## Timings

Each row averages the same four 16-token completions. Throughput includes prefill. Speedup compares greedy and MTP in the same row. The last column compares distributed MTP duration with local MTP duration.

| Placement | Greedy | MTP | MTP tokens/s | Speedup | MTP time vs local |
|---|---:|---:|---:|---:|---:|
| Local | 8.49 s | 7.38 s | 2.17 | 1.15× | 1.00× |
| Cable | 24.03 s | 17.27 s | 0.93 | 1.39× | 2.34× |
| 1 Gbps fiber | 16.16 s | 10.88 s | 1.47 | 1.49× | 1.47× |
| 8 Gbps fiber | 17.91 s | 14.11 s | 1.13 | 1.27× | 1.91× |
| Mixed homes | 30.90 s | 18.98 s | 0.84 | 1.63× | 2.57× |

The short samples favor different strategies. The table shows greedy → MTP seconds. A proposal counts as accepted only when it is part of a matching prefix. The denominator includes all proposed IDs, including those after a mismatch. Draft decisions were identical across placements.

| Prompt | Accepted | Decode passes | Local | Cable | 1 Gbps | 8 Gbps | Mixed homes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 5/24 | 15 → 10 | 6.79 → 7.64 | 22.19 → 21.11 | 15.15 → 12.10 | 13.70 → 14.16 | 25.94 → 20.74 |
| Code | 9/16 | 15 → 6 | 7.74 → 6.04 | 26.20 → 15.82 | 21.44 → 10.49 | 17.76 → 10.87 | 25.60 → 14.95 |
| Arithmetic | 6/25 | 15 → 9 | 9.52 → 10.12 | 24.50 → 20.95 | 14.14 → 13.33 | 16.35 → 16.67 | 26.80 → 21.86 |
| Summary | 11/12 | 15 → 4 | 9.88 → 5.73 | 23.21 → 11.19 | 13.91 → 7.59 | 23.83 → 14.74 | 45.25 → 18.35 |

## Where the time went

- **31 of 77 proposals committed (40.3%).** Across the four prompts, the remaining 46 candidate rows were trimmed locally. There were 29 target decode passes versus 60 with greedy. Each workload also needed one prefill pass. Rejections added no full WAN replays.
- **Calls fell by 48.4%, but upload grew 30.1%.** Per 16-token request the average fell from 448 to 231 sequential calls. Upload rose from 3.36 to 4.37 MB and replies from 3.28 to 4.26 MB. Every candidate consumes bytes and target compute. The MTP head itself cost 1.08 seconds per local request on average, including synchronization.
- **8 Gbps removes little additional wait at this batch size.** Both fiber profiles charged 2.772 s of mean propagation for MTP. Ideal serialization dropped from 69.1 ms at 1 Gbps to 8.6 ms at 8 Gbps. The measured injected waits averaged 2.847 and 2.787 s. Subtracting those from wall time leaves 8.03 and 11.32 s respectively. That variation occurred outside the link shaper. It exceeds the approximately 60 ms link benefit, so this experiment cannot rank the two fiber speeds by wall time.
- **The mixed-home result is sensitive to one slow trial.** The summary greedy request took 45.25 s. Keeping only the other three prompts for a sensitivity check gives 1.36× mixed-home speedup instead of 1.63×. The main results retain every sample. All four mixed-home requests were faster with MTP.

For this configuration, distributing the model buys a smaller per-node weight footprint. The next useful performance test is adaptive draft depth against fixed K=3 on repeated longer tasks across separately hosted banks. Report real uplink utilization and inter-token pauses along with total time.

## Test design

This experiment measures time to produce 16 new tokens in four raw text completions. Each starts from a clean sequence. No prompt contains the desired completion or a hand-supplied draft. Cases are a short explanation of cloud formation, Python list filtering, a library arithmetic problem and a one-sentence transit summary. The prompts span 10, 24, 28 and 30 input tokens including the start token. The cap deliberately limits work. It cuts off some outputs before a complete answer, so the test measures generation speed and reproducibility. It cannot measure task accuracy or long-answer quality.

The trained [MXFP4 multi-token prediction head](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b) runs on the coordinator. It proposes up to three IDs conditioned on target hidden states. The quantized Nano target verifies the pending ID and up to three proposals together. Greedy selection determines every output. K=0 uses the same executable, resident sidecar and CPU arithmetic, with drafting disabled. This is a matched control for MTP. The [older prompt lookup study](speculation.md) used different CPU settings, prompts and limits.

All 28 routed target blocks execute on four persistent banks, seven per bank, during the distributed runs. Separate native processes exchange real frame payloads over local mutual TLS. The coordinator injects propagation and serialization waits before each dispatch and delivery. All runs were on one Windows PC with a Ryzen 9 9950X3D and 128 GiB RAM, using six threads per native process. The AMD GPU stayed disabled. The RTX 5090 had about 5.2 GiB free when checked, below the smallest complete bank plus scratch space. The tests used CPU execution throughout.

### Link assumptions

| Name | Coordinator or effective path | Return limit | RTT |
|---|---:|---:|---:|
| Cable | 25 Mbps | 300 Mbps | 30 ms |
| Fiber | 1,000 Mbps | 1,000 Mbps | 12 ms |
| 8 Gbps | 8,000 Mbps | 8,000 Mbps | 12 ms |
| [Mixed homes](../tools/residential.json) | 1 Gbps coordinator, four different worker links | 25, 100, 1,000, 1,000 Mbps | 30, 45, 12, 60 ms |

The first three profiles give effective rates on a uniform path. For mixed homes the coordinator sends at up to 300, 500, 1,000 and 1,000 Mbps. The fourth worker has an 8 Gbps access link, limited to 1 Gbps by its counterpart. The simulation omits packet-level overhead, loss, congestion, jitter and connection establishment. There is a single outstanding call. No requests left this machine.

### Method and evidence

Engine wall time includes prefill, initial head catch-up, generation, proposal generation, target verification, state synchronization, recurrent rollback and injected waits. Tokenization, clearing sequence state, model loading, hashing, setup and one warmup for each workload are outside the timer. First-token time measures the first selected ID. The JSON also includes host elapsed time and process working sets. Both engines use a 1,024-position context with a 64-row microbatch limit.

Each configuration has one timed observation per prompt. Width order reverses on alternate link profiles. The local trials ran first. File paging, operating system scheduling and background load can shift timings. Treat small differences cautiously. Speedups are ratios of total times for matched workloads. Throughput divides total generated IDs by total time including prompt evaluation.

[The initial diagnostic](mtp-diagnostic.json) is excluded from all reported comparisons. With unfused attention alone, batched and single-row target execution differed at output token 8 for the arithmetic and summary prompts. A preceding smoke test with fused attention also differed on prose. The pinned CPU backend [can choose a different multiplication kernel for two or more rows](https://github.com/ggml-org/llama.cpp/blob/b13735/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L4363). Enabling CPU reference mode and keeping attention unfused produced identical greedy and MTP IDs in all four final local controls. This change affects multiple optimizations. We did not isolate a single causal kernel. Different backend configurations can produce different greedy continuations.

### Coordinator memory and privacy

The 24.92 GiB target file becomes a 3.22 GiB compact spine. Adding the 3.29 GiB draft file raises coordinator weight storage to **6.51 GiB**. Each of the four banks holds 5.34–5.53 GiB. All five logical participants fit the 16 GiB per-node weight allowance. The full-file local process has 28.21 GiB of weights including the head. Neither mapping size nor peak process working set establishes operation on physical 16 GiB hardware. Runtime memory and the OS require additional headroom.

The draft head receives target states locally. Bank operators receive readable hidden activations, ten expert IDs and gate weights per input row at their assigned blocks. Speculation adds observable draft rows. TLS secures transport. This experiment establishes no protection against inference by an operator or colluding peers.
