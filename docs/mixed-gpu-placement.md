# Placement across different GPUs

## What can run today

Use the [offline planner](gpu-placement.md) to compare cards, and the [site runner](gpu-sites.md) to check a deployable layout. Alpha.4 runs four GGUF shards on one Windows RTX 5090 and one or two Linux Radeon AI PRO R9700s. With two Linux cards, MXFP4 uses 7/7/14 routed layers and IQ2 uses 14/7/7. With one Linux card both use 14/14. One duplex connection carries the intermediate state between sites. Each additional local GPU uses IPC. The CLI permits five prompt batches in flight by default. Each batch has up to eight rows. Decoding and draft verification remain sequential.

The planner can model other devices, cuts and shared experts. The [per-layer store](expert-layers.md) can verify and fetch expert data. The current GPU worker loads whole GGUF shards. The next steps below require runtime work and compatibility tests before a new card or layout can take traffic.

## Start with capacity

Budget each physical device independently. Collapse duplicate adapter IDs, account for the other processes sharing the device and refuse an over-budget assignment. Default to the free bytes reported by the driver. A local operator can set a lower maximum. The smaller number wins. Deduct the full context state and scratch estimate before assigning replicas. Recheck before loading. Do not borrow another GPU's spare memory unless the plan explicitly moves data and compute there.

These are lower bounds in decimal GB for the current MXFP4 trial. The context includes room for generation and rounds up to a power of two. The budget counts all resident weights, the target and draft state, and one score matrix per attention graph. Driver allocations, workspace, fragmentation and competing applications can raise the peak. The 5090 runs the spine, MTP head and first worker.

| Prompt tokens | Allocated positions | Windows 7 | Linux 7 | Linux 14 |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 32,768 | 18.884 | 12.835 | 25.807 |
| 1,000,000 | 1,048,576 | 23.825 | 15.956 | 32.048 |

For example, a 23 GB cap leaves room in the 16K estimate but falls short by 825,352,992 bytes at one million. A 23 GiB cap equals 24,696,061,952 bytes. Neither example sets a default. Reproduce the estimates with `node tools/gpu-plan.mjs 16384 2 mxfp4` and `node tools/gpu-plan.mjs 1000000 2 mxfp4`.

When the PCI address matches, Moenet also takes the lower of Vulkan's reading and NVIDIA's free MiB or [Linux AMDGPU total minus used VRAM](https://docs.kernel.org/6.7/gpu/amdgpu/driver-misc.html). Unknown devices retain the Vulkan estimate. The [Vulkan memory budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html) changes with other workloads. The pinned backend may report the total heap if the extension is unavailable. Treat equality between free and total as ambiguous. Use a conservative cap on those drivers. Keep a high-water mark of resident, shared and host memory and PCIe copies during qualification. A hard allocator limit would require tracking every Vulkan allocation in a shared per-device ledger across the worker and decoder. Admission alone cannot force residency.

## Select whole stages first

1. Identify a physical GPU by site, host and device ID. Pin its model digest, format, driver, backend, kernel build and available operators. Require the target graph to pass on the device with no CPU substitutions. A device that fails the full graph may still qualify separately for an expert-only kernel later.
2. Measure prefill and decode separately. Record per-layer time for eight-row prefill and verification widths 1 through 4, head and tail costs, cache size and peak scratch at each context class. Separate warm-up from steady batches. Test 16/32/64 rows only in the lab. Changing rows may change numerics and scratch. Record measured and assumed samples separately.
3. Build a directed graph of links. Measure transfer time at actual frame sizes, goodput both ways, p50/p95 RTT, loss, jitter and copy overhead under simultaneous traffic. Distinguish IPC, peer DMA, host staging, local fabric and WAN. Count shared links and the coordinator GPU once each, including concurrent users. One eight-row frame is 294,928 bytes including its header. Five in flight move the same bytes per token.
4. Enumerate contiguous ranges and legal device orders. Keep one contiguous visit per remote site by default. A full batch must also return to the coordinator. Model an extra hop as its measured directed transfer and queue cost. It need not add a whole round trip. For prompt throughput, bound the batch interval below by the busiest shared resource and the serial batch latency divided by the allowed in-flight count. Replay the queue on held-out traces to include fill, drain and stragglers. Score interactive generation by sequential latency per accepted token, including rejected drafts. Report TTFT, p95 decode time, peak memory and WAN bytes alongside throughput.
5. Filter for feasibility before ranking. Compare only layouts the running worker can load. Try reversing local GPU order if that puts the larger shard on a roomier card. If none fits, report the deficit and require a smaller context, another legal layout or additional capacity. Do not silently requantize, truncate a prompt or fall back to host compute.
6. Freeze and hash the session plan. Every host confirms model, layer ranges, owners, replicas, reduction order, profile revision and memory limits before committing its reservation. Release on timeout. Change placement between sessions so the KV and recurrent state stay with their owning layers.

## Then consider expert helpers

Keep attention, routing, shared weights, nonlinearity and state with the lead card. Treat same-host GPUs as the first helper pool. Send selected token rows once per helper with slot indices and perform a fixed-order reduction on the lead. Test cross-host helpers only on a measured low-latency private fabric with explicit trust. A WAN helper on the critical path can stall the entire batch for a single rare route. For example, under independent routing a pool with 4% of selections is touched with probability `1 - 0.96^80`, about 96% in eight top-10 rows. Real expert choices correlate, so measure batch hit rates.

Profile exact-format kernels at 1, 2, 4, 8, 16 and 32 rows per expert and a scattered 64-expert single-row workload. Measure gather, unpack, memory reads, compute, dispatch, copies and reduction. Count all three projections and any repack expansion. Replay real co-activation patterns privately. For each candidate assignment minimize the p95 time to the last helper reply, including the lead's own work. Assign high-demand groups first, try pair swaps and compare with no sharing. Spend leftover bytes on replicas only if they reduce measured tails on unseen data. [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB/blob/main/README.md) provides a useful reference for hierarchical balancing and redundant experts. Here each device also needs its own speed curve and memory constraints.

| Hardware to qualify | First candidate role | Deciding test |
| --- | --- | --- |
| RTX 5090 and two R9700s | Coordinator and consecutive remote stages | Repeated 7/7/14 MXFP4 trials at depth 1 and 5, then compare both Linux orders |
| RTX 6000 and RTX A6000 | Capacity for whole stages or shared experts | Record exact product, generation, free bytes and actual quantized kernel path. Keep distinct profiles even for similar names |
| RTX 4090 and RTX 3090 | Shorter stages or high-demand experts | Compare small and large routed batches and copy contention at the same context |
| Instinct MI50 | Trial same-host helper for low-row experts | Confirm OS, driver, device-local buffers, subgroup behavior and correctness first. Compare against running on the lead. Test a whole stage separately if the graph works |

Lack of dedicated matrix hardware does not prevent matrix multiplication. Cold experts are useful candidates when memory bandwidth and capacity offset per-dispatch cost. The [AMD ROCm 7.2.2 Linux support table](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.2/reference/system-requirements.html) marks MI50 unsupported. Vulkan qualification is independent. Never infer FP4 acceleration from the file format or device name.

## Statistics, privacy and acceptance

Keep counters off by default. Locally aggregate by model, layer, expert, phase, row bucket and physical owner. Track selected rows, executed rows, helper-hit batches, bytes, queue/service/copy time histograms, fallback count and replicas used. Track only frequent co-activations within a cohort. Separate prompt, verification, rejected work, replay and warm-up. For each routed layer the selections before replication should equal ten times the number of evaluated target rows. Count accepted output tokens separately. No token IDs, prompt text, ordered routes or timestamps per user leave the host. Suppress tiny cohorts and export only approved aggregate profiles. TLS protects the link. Participating hosts can still see activations and routing information.

Start with two repeat profiles per device and a held-out workload. Validate same-layout, same-batch hashes at depths 1 and 5, identical token choices and recovery after forced rejections. For changed placements or row widths also compare generated tokens, checkpoint top choices, and logit or perplexity deltas on a fixed corpus. A single matching prompt is insufficient. Set quality thresholds before accepting a placement. Record a new baseline only after passing. Test memory pressure and disconnects. An initial scheduling policy can require a repeatable 10% gain or a newly feasible fit before changing the next session.

The proposed implementation order is calibrated whole-stage profiles, arbitrary contiguous GGUF layer ranges, a multi-site plan handshake, aggregate counters, two-R9700 local helpers, and finally mixed-card replicas. Simulated WAN results and measurements from a different model build should not be used as achieved throughput or universal routing frequencies.
