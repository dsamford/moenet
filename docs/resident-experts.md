# Hardware-aware resident expert placement

An optional coordinator policy for MXFP4 Nano and Flash. It uses the existing automatic layout and native runtime. Omit `--resident-experts` to use the previous policy. No periodic migration runs. A plan places weights at load time and sends the selected work through the model's existing router. A loaded request keeps its assignment.

| Model | What the live optimizer can place |
| --- | --- |
| Nano | All 28 expert banks in contiguous layer ranges, with optional local native splits on the last routed layer of an owner. Works with two-site layouts, automatic GPU subsets and multi-machine chains. |
| Flash | All 36 banks as contiguous routed groups. A compatible local native pair can also split the last routed group of an owner. The helper stores the highest 32 through 480 expert IDs in steps of 32. |

With the original suffix policy a GPU can participate in at most one split. The [exact policy](expert-pools.md) also supports multiple helpers, multiple banks and non-contiguous IDs. The owner keeps attention, the router, shared computation and KV. The site validates capabilities against its current inventory. Native code checks the PCI identities and kernel paths again before loading. The helper holds the last 32 to 480 experts by ID, in steps of 32. Expert IDs stay in model order. Each helper also serves its own layers. No replication, inter-site expert calls or weight movement during generation.

## Numerical policy

Whole layers can run on different GPU families as before. For a single split layer, automatic selection normally requires matching native backend, architecture and kernel path. A price or a `split: true` link alone cannot opt into different arithmetic. Set **`"inexact": true`** in the coordinator's `nano` or `flash` object to permit such pairs for that model. This applies to both suffix and exact-ID assignments. Each mixed move carries a marker which the site checks against its local devices before launch. A mixed fixed map without permission fails. Matching pairs need no extra flag.

An exact ID list controls which weights each GPU stores. It does not guarantee identical arithmetic. A mixed pair can change hashes and sometimes generated tokens. The launcher prints a warning. Use a matched control and review whole answers before adopting a mixed layout.

For fixed Nano enrollments the remote probe can omit PCI identity. Use site, device ID and architecture to calibrate that roster when appropriate. If a PCI pin is required, keep it. Missing or changed identity prevents use of that calibration and a required fixed map fails.

## Use it

1. Collect **private native snapshots** from representative prompts using the [expert execution guide](expert-execution.md). Use one completed file per process run. Collect all worker blocks where possible. Include prefill and verification shapes in the mix you expect to serve. A coordinator report lacks the native per-batch histograms. Store profiles and settings outside Git.
2. Create a local JSON file using the structure below. Set the correct model digest, worker identities and measurements. Each model section is optional. The sample rates illustrate the units only. They are not benchmark results.
3. Check the settings offline with `node tools/resident-planner.mjs private/resident.json`. This command reads profiles and shows coverage without contacting a GPU or server. It does not check live memory.
4. Add `--resident-experts private/resident.json` to the coordinator's existing `--server` command. Keep the normal enrollment and automatic run commands. Use the same commit on the coordinator and Flash workers because they independently reproduce the assignment. Earlier #35 builds can advertise pool support yet select different kernels for equal HIP cards or reject the new `inexact` field. Rebuild and use a fresh route before comparing revisions. Workers need no private profile files.
5. Check the placement log for `expertCostMs` or the Flash resident estimates. Missing coverage or a changed hardware binding uses the standard planner for the whole comparison. Invalid settings, a mismatched model or a damaged profile stop the opt-in operation. To refresh calibration, start the next idle coordinator with the new file. Live VRAM probes remain independent of this snapshot.

```json
{
  "nano": {
    "modelSha256": "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
    "profiles": ["nano-local.json", "nano-worker.json"],
    "cards": [
      {"site":"coordinator","id":"Vulkan0","memoryGBps":900,"computeTops":80},
      {"site":"remote","id":"Vulkan0","arch":"gfx1201","memoryGBps":440,"computeTops":38},
      {"site":"remote","id":"Vulkan1","arch":"gfx1201","memoryGBps":425,"computeTops":37}
    ],
    "links": [
      {"site":"remote","from":"Vulkan0","to":"Vulkan1","bandwidthGBps":24,"latencyUs":38,"split":true}
    ]
  },
  "flash": {
    "modelSha256": "77f18527a223e373a93b3a8cf8c90fe5cc2a625545c573fa041f38d14537924a",
    "profiles": ["flash-local.json", "flash-first.json", "flash-second.json"],
    "minBatches": 20,
    "cards": [
      {"site":"coordinator","id":"Vulkan0","memoryGBps":900,"computeTops":80},
      {"site":"lab","id":"Vulkan0","arch":"gfx1201","memoryGBps":440,"computeTops":38},
      {"site":"lab","id":"Vulkan1","arch":"gfx1201","memoryGBps":425,"computeTops":37}
    ],
    "links": [
      {"site":"lab","from":"Vulkan0","to":"Vulkan1","bandwidthGBps":24,"latencyUs":38,"split":true}
    ]
  }
}
```

The partial inventory above illustrates configuration only. Size actual deployments for the model, context, draft cache, head, workspace, runtime reserves and live VRAM limits. Keep automatic layout enabled.

Flash workers signal pricing support on the cold inventory refresh. A legacy worker or an out-of-range live calibration triggers standard automatic placement for that comparison. Without a supplied RTT, the coordinator takes the median of three round trips to each priced site on the enrollment connection. This measures the control path. The data sockets still run their own startup checks. The coordinator uses the whole-layer residual only at a width present in the calibration. A Nano PCI binding requires a roster that reports PCI addresses. With multiple workers connected use their enrollment IDs instead of the single-site alias.

* Profile paths resolve relative to the JSON file. The Nano digest identifies the selected source model, including the distinction between MXFP4 and MXFP4-Q8. Flash uses the split manifest SHA-256. The recorder must declare a complete, lossless sample with a run ID and the matching digest. Warm-up does not contribute.
* Nano uses `coordinator` and the remote enrollment IDs for a chain. For a single remote machine its matching enrollment ID takes priority over `remote`. Use the alias only for a fixed single-worker setup. Flash uses the site names in its probes, including the local site. IDs are scoped to sites. Pin `pci` and/or `arch` when available to distinguish devices after reordering.
* Use effective decimal GB/s for GPU weight reads and host staging. Use effective trillion operations per second for the expert shape and path. Count multiply-add as two operations. Prefer measurements at representative batch widths. `baseMs` optionally adds measured per-group nonexpert time. If omitted, the planner uses the positive residual of an available whole-layer timing over average predicted expert service. Without either, GPU pricing covers routed work only.
* Each directed local link charges one startup plus the bytes of a batch between adjacent stages. Supply reverse entries separately where needed. Set `split:true` on measured owner-to-helper paths to enable per-layer split pricing. Use effective aggregate staging bandwidth and round-trip overhead for those paths. Missing link evidence leaves that local hand-off unpriced. The existing WAN pipeline model separately prices remote links, transfer formats and relay costs when available.

## Native backend pairs

A fixed split loads weights once. With the suffix policy both Nano and Flash can place one contiguous suffix of one layer per disjoint pair. A card may own or help on that pair and still execute its ordinary layers. The [exact policy](expert-pools.md) extends this with #52 lists and v2 admission on the same backend pool ABI.

Use matching native host and backend builds on the same machine. Owners and helpers may use HIP, CUDA or Intel SYCL with the INT8 expert path and MXFP4 weights. Both endpoints must advertise `expertPoolV1` for the new path. Two equal HIP cards use it too. Unpriced automatic Flash and compatible legacy pairs keep the original HIP kernel. For priced Flash, a legacy probe omits the kernel path. If just one endpoint supplies its path, the planner skips that optional split. Two legacy probes can still use the original kernel after local checks confirm both paths match. CUDA NVFP4, Metal, CPU and Vulkan are outside this pool. A GPU ordinal is local to a backend. Two different devices can both be device 0. The site pins physical PCI identities independently and rejects self-pairing. No direct vendor-to-vendor DMA is required. Compact inputs and returned products pass through host memory. Weights stay on the assigned GPU.

For Flash, opt into resident pricing and set `split:true` on each measured direction. Keep local expert IPC enabled. The Flash site and coordinator negotiate pool support during cold placement. Unpriced automatic Flash retains its existing HIP capacity policy. On a mixed pool host, `MOENET_EXPERT_OVERLAP=1` enables mixer overlap only on supported CUDA and HIP workers. SYCL runs its own queue without that setting. Pool placement and mixer overlap are separate features. Compare runs with identical overlap settings.

For a fresh Linux test directory, run the following commands from one checkout. The first build produces the host tools, CPU reference and HIP library. The others add the CUDA and SYCL libraries. Use the resulting directory for the isolated checks. Preserve the existing deployment and record the revision with each run. The Windows build supplies native CUDA. Linux is the mixed-vendor qualification target.

```sh
git rev-parse HEAD
out=$(mktemp -d) &&
bash runtime/backend/build-linux.sh "$out" &&
bash runtime/backend/cuda/build-linux.sh "$out" &&
bash runtime/backend/sycl/build-linux.sh "$out" &&
"$out/moenet-segment-native" --devices
```

## Enable a local Nano split

1. Use `mxfp4` or `mxfp4-q8` with one file per layer. Build the native segment and all required libraries from this branch. Put the matching libraries alongside the segment. Other workers can keep their own whole layers.
2. Set `MOENET_EXPERT_OVERLAP=1` on a host offering a pair before starting its normal native worker or coordinator. Both cards must advertise split capability. Leave the variable unset for the default execution path. The coordinator also needs the pricing file, an enabled directed link and sufficient profile coverage. Omit `--resident-experts` to return to standard automatic placement.
3. Reconnect and use the normal automatic run command. A worker that lacks the capability continues with whole layers. The coordinator scopes each assignment to the receiving machine. It sends logical device IDs, the layer number and first helper expert with a model digest. Only that host resolves native ordinals and PCI addresses. The owner reads both partitions from its existing layer file. No extra files are fetched for a helper.
4. Check `expertMoves` on the placement and the owner's `MOENET_GPU_EXPERT_MOVE` startup record. For example, `firstExpert:256` assigns IDs 256 through 511, or 816 MiB of packed weights. Memory reporting charges these bytes to the helper. Each process must confirm its allocation before the first prompt. If a binding changes or exceeds its launch budget, admission fails. Correct the roster or limits before retrying.

## Validate the execution path

The native checker can exercise both halves of the pool on one idle GPU with two sessions. Use a fresh matching build and allow for the full generated expert bank in host and device memory. For example, on CUDA run the following from the binary directory.

```sh
./moenet-native-check --backend cuda --device 0 --path matrix --check-expert-pool --threads 2 --no-speed
./moenet-native-check --backend cuda --device 0 --path matrix --check-expert-pool --threads 2 --no-speed --flash
```

The checker compares a generated layer against itself with half the experts delegated, including rollback and continued execution. It cannot qualify interconnects or mixed-vendor output. For an actual pair, check the owner's `MOENET_GPU_EXPERT_POOL` line for the intended backend and helper, confirm nonzero helper selections, then measure peak VRAM and staging costs on both cards.

A **whole-layer control** has an empty `placement.expertMoves`. If the model cannot fit, report that control as infeasible. Save the normal automatic plan as a **fixed-split capacity control** and record every split. Verify zero live weight migration in both control and candidate. Reuse the same revision, model, prompts, context, rows, draft policy, pipeline and overlap setting. Compare checkpoint and generated tokens, rejected drafts and rollback, then alternate warm measurements. Report the actual layout and helper counts, including any unused or unsupported pair.

## Reading a choice

### Shared helpers in exact mode

Nano and Flash use the same accounting for the [exact policy](expert-pools.md). This applies to automatic and fixed lists. The unpriced and original suffix paths keep their previous behavior.

The planner first compares the owner's retained work with each helper's work at **each recorded batch width**. It takes the longest of these concurrent branches and adds staging once. It then averages elapsed times by observed batch count separately for verification and prefill. Averaging loads first would underprice a layer when the slower card changes with the width. The coordinator selects the measured 8- or 16-row prefill width when available. Otherwise it uses the observed prefill mix. A missing phase uses unmarked inference, then the available phase. Warm-up stays out. Live layer timings add only the residual above modeled expert work.

| Planner output | Meaning in milliseconds per batch |
| --- | --- |
| `expertCostMs` | Elapsed verification time for each stage. Sum once for generation. |
| `expertPrefillMs` | Elapsed prompt time for each stage including its handoff and waits for helpers. |
| `expertServiceMs` | Prefill work on each physical GPU, including its retained layers and jobs from **all** owners. Excludes transfers and waiting on other GPUs. |

For example, a GPU with 200 µs of its own work and two incoming jobs of 80 and 120 µs needs 400 µs per prompt batch. If its own split saves 60 µs of physical work, the demand falls to 340 µs. The owners already wait for those incoming jobs, so adding them again to a generation round would overstate latency.

When link timings are available, the prefill period is the largest of the slowest elapsed stage, busiest GPU, busiest link and elapsed loop time divided by pipeline depth. The loop includes stage and network time once. Mandatory VRAM relief can still use a busy helper. Optional speed splits must improve generation without raising the prefill compute bottleneck above the feasible memory layout. Fixed lists keep their approved owners and IDs while the layer planner can rebalance surrounding whole layers. Weights stay resident throughout the request.

The Flash exact planner negotiates version 2 for consistent replay, independently of the native pool ABI. Older sites can use compatible whole layers. Fixed maps require matching planners. Single-shape prices keep their original storage format. Multi-shape prices use bounded compressed usage vectors and still have to fit the 48,000-byte Flash pricing limit. These are estimates from aggregates. Bursty arrivals and overlap within one width still need validation on the target machines. Use fresh directed link rates that exclude kernel time, and keep the existing trust restrictions on sharing workload-derived data.

### Common assumptions and suffix splits

Each native block is priced by phase and batch width. Estimate the time to read both MXFP4 projections once per distinct expert and the operations needed for every selected row including rejected drafts. Use the larger time. This approximation assumes overlap between compute and memory and is sensitive to cache behavior. The estimator pools samples by batch count and uses a common shape mix across cards. The default `minBatches` excludes shapes with fewer than 20 observed batches per block. A missing block uses the observed mean at the corresponding shape. Missing split histograms never imply zero helper traffic.

Both models price all 15 legal suffixes from observed helper selections, distinct expert touches and the fraction of batches that activate the helper. The original HIP path stages 95,312 bytes per Nano row or 190,544 bytes per Flash row even on helper misses. Pool v1 stages the latent and top-10 IDs for every row and only expands delegated jobs. Estimated bytes are `4 × (rows × (latent + 10) + helperJobs × (3 × latent + 2))`. A miss still costs 3,112 bytes per Nano row or 6,184 bytes per Flash row. The coordinator charges the slowest concurrent branch for pools. Nano offers the original HIP split only with mixer overlap enabled. Flash does not advertise the remote overlap setting, so the original HIP Flash estimate conservatively adds owner and helper execution times. This may overestimate a legacy worker running with overlap enabled. Do not add a serial-execution penalty a second time to link measurements. Measured service can differ because of contention, synchronization and idle clocks. A fixed layout uses exact matching of disjoint helper pairs. The overall search is a heuristic. It chooses whole-layer cuts first, searches for capacity relief when needed, and reserves 16 MiB for IPC and a 512 MiB margin on both split devices. Larger chains shortlist candidate machine orders and can miss a feasible order.

The normal pipeline and memory planners remain authoritative. Estimates use integer microseconds for agreement across machines. In suffix mode only derived prices for the roster are included in the Flash assignment. Exact mode also shares a workload-derived tile map or fixed ID sets with the Flash participants. These prices can reveal workload characteristics. Use trusted enrolled sites. Private activation vectors, histograms, raw profiles and paths stay on the coordinator. Flash prices are capped at 48,000 serialized bytes within the existing control frame. Supply a smaller set of candidate local links if that limit is reached.

Before adopting a policy, use separate training and held-out prompts. Compare the stock and scored layouts at identical model digest, context, prompt, draft depth, row count and format. Check output quality, rollback, peak VRAM, p50/p95 round latency, prompt throughput and per-hop bytes. Repeated requests should retain their placement under the same conditions. A forced capacity change requires fresh admission. Estimated costs are not performance guarantees.
