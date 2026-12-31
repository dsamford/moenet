# Placement across different GPUs

## What can run today

Alpha.7 supports the Windows RTX 5090 and one or two Linux Radeon AI PRO R9700s. A registered trial chooses a split before loading the model. The first count is always Windows. One Linux card uses 14/14 for both models. With two Linux cards and both sites upgraded, the MXFP4 planner can move both boundaries one routed layer at a time. IQ2 keeps 14 layers on Windows and can move the Linux boundary. Alpha.5 routing keeps seven Windows layers for dual-GPU MXFP4. Earlier workers and manual site configurations without `layerCounts` keep the fixed alpha.4 splits of 7/7/14 for MXFP4 and 14/7/7 for IQ2.

One duplex connection carries the intermediate state between sites. Local GPUs use IPC. Prompt processing defaults to `--pipeline auto`. Frames use up to 16 rows each, falling back to eight rows at contexts over 524,288 positions or with legacy workers. Decoding verifies one batch at a time with up to seven speculative tokens per sweep. The [offline planner](gpu-placement.md) can model additional devices and shared experts. The [per-layer store](expert-layers.md) can verify and fetch expert data. These tools do not change the trial's device requirements.

With [one file per layer](layer-files.md) on both sites these limits do not apply. A [site](hierarchical-placement.md) can offer up to 28 Nano GPUs. Each active GPU gets at least one layer. The planner then finds the best split directly, by the same criteria as below, within the files that both sites hold. The rest of this page describes sessions with the four segment files.

## Automatic placement on a registered pair

For an approved two-GPU Linux worker with a verified MXFP4 cache, use the same registration state and profile as the [site runner](gpu-sites.md). On this branch, a fully native site measures layer times on first use and caches them for later sessions. This works with a fixed GPU list. See the [host trial](elastic-host.md) for coordinator setup and optional Linux GPU discovery.

~~~sh
./moenet --worker --profile mxfp4 --backend native --allow-inference --cache-only
~~~

To override automatic timing for a controlled test, pass each local GPU's milliseconds per routed layer to `--server` or the fixed `--worker`. For example, `--layer-ms Vulkan0=1.38:1.8,Vulkan1=1.38:1.8` supplies eight-row and 16-row costs in that order. A lone value only applies to eight-row runs. Use comparable measurements across both sites and exclude initialization and WAN traffic.

The standard two-card MXFP4 cache covers segments 1–3 on Linux. Windows has segments 0 and 1, the spine and the MTP head. Segment 1 is available on both sides, so Windows can take 7–14 routed layers without another transfer. For example, in a 9/9/10 split Windows takes segment 0 and two layers of segment 1. Linux A takes the remaining five layers of segment 1 and four layers of segment 2. Linux B takes the final three layers of segment 2 and all of segment 3. Dense blocks follow the preceding routed layer. Each GPU loads just its assigned spans, with a separate context for each span.

The standard planner checks 132 contiguous splits. After a [one-time cache upgrade](gpu-quickstart.md#expand-the-linux-cache), an alpha.10 resident session checks 222 splits. Windows can then host 1 through 14 routed layers. Each GPU can span at most three files. It rejects any split exceeding a card's budget. If none fits, admission fails. Among feasible splits it minimizes the slowest estimated stage, then total stage time, then the difference between fastest and slowest. Remaining ties favor the most spare bytes on the tightest card, then earlier cuts. Without both Linux timings it balances layer counts. With only Linux timings it estimates the Windows per-layer cost from their midpoint and leaves the overall `bottleneckMs` unset. The placement report records this assumption in `policy`. The estimate excludes the decoder, link and synchronization. Compare end-to-end prefill and generation rates and check factual quality and coverage before treating a new placement as faster.

The sites agree on exact block lists before loading. For cache-only execution they verify the required files before readiness and check for file changes around launch. Both Linux processes load concurrently after admission. Each local `MOENET_GPU_LOAD` line gives the device, routed layer count, elapsed launch time and host free bytes before and after loading. Overlapping launch times should not be summed. The host readings measure system RAM. Use the VRAM probe and driver counters to check GPU residency.

For repeated trials, append `--resident` to the cache-only worker command. Preserve prompt length, prefill width, pipeline depth, draft mode and warm-up policy. The output cap may change up to 4,096 tokens within the same context. The first selection uses actual free bytes limited by each operator's cap. A 512 MiB allowance per GPU is preferred when a valid split still fits. At a request boundary, the free counters exclude resident allocations, so the planner adds the estimated resident bytes back only for deciding whether to reload. It retains a balanced split on a tie, moves work away from a card short on free space when possible, and can restore balance when space returns. The same authenticated connection stays open.

After unloading, the planner samples all cards again and checks the chosen layout before launch. Failure to fit ends the session. Both sites must support the boundary check. The model remains stationary during a request. An idle session expires after five minutes.

Estimated examples for 16,384 input tokens, a 32,768-position allocation, equal speed and 32 GB free on each Linux card follow. GB is decimal. Each row assumes a verified four-shard Linux cache.

| Windows free GB | Routed layers on Windows / Linux A / Linux B | Windows estimated GB |
|---:|---|---:|
| 15 | 4 / 12 / 12 | 13.40 |
| 16 | 5 / 11 / 12 | 15.22 |
| 22 | 8 / 10 / 10 | 20.80 |
| 24 | 9 / 9 / 10 | 22.62 |

The policy uses available memory and supplied costs. An unrelated GPU workload can still slow execution. A placement estimate cannot predict that contention.

## Start with capacity

Budget each physical device independently. Collapse duplicate adapter IDs, account for the other processes sharing the device and refuse an over-budget assignment. Default to the free bytes reported by the driver. A local operator can set a lower maximum. The smaller number wins. Deduct the full context state and scratch estimate before assigning replicas. Recheck before loading. Do not borrow another GPU's spare memory unless the plan explicitly moves data and compute there.

These MXFP4 estimates use decimal GB and reserve 256 output tokens. They use alpha.10 defaults with adaptive drafting and 16 prefill rows at 16K or eight at one million. A 1,024-token output uses the same allocations for these prompts. The context includes room for generation and rounds up to a power of two. The budget counts the assigned tensor spans, each GGUF header once per GPU, the target and draft state and a score buffer per worker context plus one for the coordinator. Driver allocations, workspace, fragmentation and competing applications can raise the peak. The 5090 runs the spine, MTP head and first worker.

| Prompt tokens | Allocated positions | Split | Windows | Linux A | Linux B |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16,384 | 32,768 | 9/9/10 | 22.617 | 16.594 | 18.484 |
| 16,384 | 32,768 | 8/10/10 | 20.799 | 18.412 | 18.484 |
| 16,384 | 32,768 | 7/10/11 | 18.925 | 18.435 | 20.302 |
| 16,384 | 32,768 | 7/7/14 | 18.925 | 12.855 | 25.848 |
| 1,000,000 | 1,048,576 | 9/9/10 | 29.328 | 20.201 | 23.392 |
| 1,000,000 | 1,048,576 | 8/10/10 | 27.510 | 22.019 | 23.392 |
| 1,000,000 | 1,048,576 | 7/10/11 | 23.832 | 23.342 | 25.210 |
| 1,000,000 | 1,048,576 | 7/7/14 | 23.832 | 15.959 | 32.056 |

With 33 GB available per Linux card and equal assumed speeds, a Windows budget of 23 GB fits 9/9/10 at 16K with about 383 MB to spare. A 22 GB budget selects 8/10/10 and 20 GB selects 7/10/11. At one million tokens 23 GB falls short by 832,163,616 bytes even at seven layers. A 23 GiB cap equals 24,696,061,952 bytes and fits the 7/10/11 estimate. Neither cap is a default.

Reproduce the fixed layout with `node tools/gpu-plan.mjs 16384 2 mxfp4 256`. To simulate automatic placement with 26 GB available on Windows and 33 GB per Linux card, run this from a source checkout without loading weights.

~~~sh
node --input-type=module -e "import {chooseGpuLayout} from './tools/gpu-plan.mjs'; const devices=['Vulkan0','Vulkan0','Vulkan1'].map((id,i)=>({id,freeBytes:i?33e9:26e9})); for (const tokens of [16384,1000000]) console.log(chooseGpuLayout({tokens,profile:'mxfp4',outputCap:256,devices,flexible:true}))"
~~~

When the PCI address matches, Moenet also takes the lower of Vulkan's reading and NVIDIA's free MiB or [Linux AMDGPU total minus used VRAM](https://docs.kernel.org/6.7/gpu/amdgpu/driver-misc.html). Unknown devices retain the Vulkan estimate. The [Vulkan memory budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html) changes with other workloads. The pinned backend may report the total heap if the extension is unavailable. Treat equality between free and total as ambiguous. Use a conservative cap on those drivers. Keep a high-water mark of resident, shared and host memory and PCIe copies during qualification. A hard allocator limit would require tracking every Vulkan allocation in a shared per-device ledger across the worker and decoder. Admission alone cannot force residency.

## Extending placement beyond the current two sites

1. Identify a physical GPU by site, host and device ID. Pin its model digest, format, driver, backend, kernel build and available operators. Require the target graph to pass on the device with no CPU substitutions. A device that fails the full graph may still qualify separately for an expert-only kernel later.
2. Measure prefill and decode separately. Record per-layer time for both prefill widths and verification widths 1 through 8, head and tail costs, cache size and peak scratch at each context class. Separate warm-up from steady batches. Reserve 32- and 64-row trials for the lab. Changing rows may change numerics and scratch. Record measured and assumed samples separately.
3. Build a directed graph of links. Measure transfer time at actual frame sizes, goodput both ways, p50/p95 RTT, loss, jitter and copy overhead under simultaneous traffic. Distinguish IPC, peer DMA, host staging, local fabric and WAN. Count shared links and the coordinator GPU once each, including concurrent users. One eight-row frame is 294,928 bytes including its header. Five in flight move the same bytes per token.
4. Enumerate contiguous ranges and legal device orders. Keep one contiguous visit per remote site by default. A full batch must also return to the coordinator. Model an extra hop as its measured directed transfer and queue cost. It need not add a whole round trip. For prompt throughput, bound the batch interval below by the busiest shared resource and the serial batch latency divided by the allowed in-flight count. Replay the queue on held-out traces to include fill, drain and stragglers. Score interactive generation by sequential latency per accepted token, including rejected drafts. Report TTFT, p95 decode time, peak memory and WAN bytes alongside throughput.
5. Filter for feasibility before ranking. Compare only layouts the running worker can load. Try reversing local GPU order if that puts the larger shard on a roomier card. If none fits, report the deficit and require a smaller context, another legal layout or additional capacity. Do not silently requantize, truncate a prompt or fall back to host compute.
6. Freeze and hash the session plan. Every host confirms model, layer ranges, owners, replicas, reduction order, profile revision and memory limits before committing its reservation. Release on timeout. Change placement between sessions so the KV and recurrent state stay with their owning layers.

## Then consider expert helpers

Keep attention, routing, shared weights, nonlinearity and state with the lead card. Treat same-host GPUs as the first helper pool. Send selected token rows once per helper with slot indices and perform a fixed-order reduction on the lead. Test cross-host helpers only on a measured low-latency private fabric with explicit trust. A WAN helper on the critical path can stall the entire batch for a single rare route. For example, under independent routing a pool with 4% of selections is touched with probability `1 - 0.96^80`, about 96% in eight top-10 rows. Real expert choices correlate, so measure batch hit rates.

Profile exact-format kernels at 1, 2, 4, 8, 16 and 32 rows per expert and a scattered 64-expert single-row workload. Measure gather, unpack, memory reads, compute, dispatch, copies and reduction. Count all three projections and any repack expansion. Replay real co-activation patterns privately. For each candidate assignment minimize the p95 time to the last helper reply, including the lead's own work. Assign high-demand groups first, try pair swaps and compare with no sharing. Spend leftover bytes on replicas only if they reduce measured tails on unseen data. [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB/blob/main/README.md) provides a useful reference for hierarchical balancing and redundant experts. Here each device also needs its own speed curve and memory constraints.

| Hardware to qualify | First candidate role | Deciding test |
| --- | --- | --- |
| RTX 5090 and two R9700s | Coordinator and consecutive remote stages | Compare 7/7/14 and 7/10/11 MXFP4 trials at depths 1 and 5, then compare both Linux orders |
| RTX 6000 and RTX A6000 | Capacity for whole stages or shared experts | Record exact product, generation, free bytes and actual quantized kernel path. Keep distinct profiles even for similar names |
| RTX 4090 and RTX 3090 | Shorter stages or high-demand experts | Compare small and large routed batches and copy contention at the same context |
| Instinct MI50 | Trial same-host helper for low-row experts | Confirm OS, driver, device-local buffers, subgroup behavior and correctness first. Compare against running on the lead. Test a whole stage separately if the graph works |

Lack of dedicated matrix hardware does not prevent matrix multiplication. Cold experts are useful candidates when memory bandwidth and capacity offset per-dispatch cost. The [AMD ROCm 7.2.2 Linux support table](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.2/reference/system-requirements.html) marks MI50 unsupported. Vulkan qualification is independent. Never infer FP4 acceleration from the file format or device name.

## Statistics, privacy and acceptance

Keep counters off by default. Locally aggregate by model, layer, expert, phase, row bucket and physical owner. Track selected rows, executed rows, helper-hit batches, bytes, queue/service/copy time histograms, fallback count and replicas used. Track only frequent co-activations within a cohort. Separate prompt, verification, rejected work, replay and warm-up. For each routed layer the selections before replication should equal ten times the number of evaluated target rows. Count accepted output tokens separately. No token IDs, prompt text, ordered routes or timestamps per user leave the host. Suppress tiny cohorts and export only approved aggregate profiles. TLS protects the link. Participating hosts can still see activations and routing information.

Start with two repeat profiles per device and a held-out workload. Validate same-layout, same-batch hashes at depths 1 and 5, identical token choices and recovery after forced rejections. For changed placements or row widths also compare generated tokens, checkpoint top choices, and logit or perplexity deltas on a fixed corpus. A single matching prompt is insufficient. Set quality thresholds before accepting a placement. Record a new baseline only after passing. Test memory pressure and disconnects. An initial scheduling policy can require a repeatable 10% gain or a newly feasible fit before changing the next session.

The next steps are calibrated stage profiles, flexible site boundaries, a multi-site plan handshake, aggregate counters, two-R9700 local helpers and mixed-card replicas. Keep simulated WAN results separate from measured throughput, and collect routing frequencies for each model build.
