# Hardware-aware resident expert placement

An optional coordinator policy for MXFP4 Nano and Flash. It uses the existing automatic layout and native runtime. Omit `--resident-experts` to use the previous policy. No periodic migration runs. A plan places weights at load time and sends the selected work through the model's existing router. A loaded request keeps its assignment.

| Model | What the live optimizer can place |
| --- | --- |
| Nano | All 28 expert banks as part of contiguous layer ranges. Prices reflect the actual routed blocks on each card. Works with two-site layouts, automatic GPU subsets and multi-machine chains. |
| Flash | All 36 banks as contiguous routed groups. A compatible local HIP pair can also split the last routed group of an owner. The helper stores the highest 32 through 480 expert IDs in steps of 32. |

A GPU can participate in at most one Flash split. The owner keeps attention, the router, shared computation and KV. Native HIP validates the PCI identities, architecture and kernel path again at load time. Nano has no native helper path. This version does not scatter arbitrary expert IDs, replicate weights or call a remote site inside a layer.

## Use it

1. Collect **private native snapshots** from representative prompts using the [expert execution guide](expert-execution.md). Use one completed file per process run. Collect all worker blocks where possible. Include prefill and verification shapes in the mix you expect to serve. A coordinator report lacks the native per-batch histograms. Store profiles and settings outside Git.
2. Create a local JSON file using the structure below. Set the correct model digest, worker identities and measurements. Each model section is optional. The sample rates illustrate the units only. They are not benchmark results.
3. Check the settings offline with `node tools/resident-planner.mjs private/resident.json`. This command reads profiles and shows coverage without contacting a GPU or server. It does not check live memory.
4. Add `--resident-experts private/resident.json` to the coordinator's existing `--server` command. Keep the normal enrollment and automatic run commands. Use matching #35 builds on Flash workers because they independently reproduce the assignment. Workers need no private profile files.
5. Check the placement log for `expertCostMs` or the Flash resident estimates. Missing coverage or a changed hardware binding uses the standard planner for the whole comparison. Invalid settings, a mismatched model or a damaged profile stop the opt-in operation. To refresh calibration, start the next idle coordinator with the new file. Live VRAM probes remain independent of this snapshot.

```json
{
  "nano": {
    "modelSha256": "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
    "profiles": ["nano-local.json", "nano-worker.json"],
    "cards": [
      {"site":"coordinator","id":"Vulkan0","memoryGBps":900,"computeTops":80},
      {"site":"remote","id":"Vulkan0","memoryGBps":440,"computeTops":38}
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
* Each directed local link charges one startup plus the bytes of a batch between adjacent stages. Supply reverse entries separately where needed. Set `split:true` on measured Flash owner-to-helper paths to enable per-layer split pricing. Use effective aggregate staging bandwidth and round-trip overhead for those paths. Missing link evidence leaves that local hand-off unpriced. The existing WAN pipeline model separately prices remote links, transfer formats and relay costs when available.

## Reading a choice

Each native block is priced by phase and batch width. Estimate the time to read both MXFP4 projections once per distinct expert and the operations needed for every selected row including rejected drafts. Use the larger time. This approximation assumes overlap between compute and memory and is sensitive to cache behavior. The estimator pools samples by batch count and uses a common shape mix across cards. The default `minBatches` excludes shapes with fewer than 20 observed batches per block. A missing block uses the observed mean at the corresponding shape. Missing split histograms never imply zero helper traffic.

Flash prices all 15 legal suffixes from observed helper selections, distinct expert touches and the fraction of batches that activate the helper. Its host-staging implementation copies 190,544 bytes per row even on helper misses. The estimate charges that traffic and the slower of the two simultaneous branches. Measured service can differ because of contention, synchronization and idle clocks. A fixed layout uses an exact disjoint matching of feasible helper assignments. The overall search is a heuristic. It chooses whole-layer cuts first and keeps the existing capacity fallback for mandatory splits. It reserves 16 MiB for IPC and a 512 MiB margin on both split devices.

The normal pipeline and memory planners remain authoritative. Estimates use integer microseconds for agreement across machines. Only derived prices for the roster are included in the Flash assignment. These prices can reveal workload characteristics. Use trusted enrolled sites. Private activation vectors, histograms, raw profiles and paths stay on the coordinator. Flash prices are capped at 48,000 serialized bytes within the existing control frame. Supply a smaller set of candidate local links if that limit is reached.

Before adopting a policy, use separate training and held-out prompts. Compare the stock and scored layouts at identical model digest, context, prompt, draft depth, row count and format. Check output quality, rollback, peak VRAM, p50/p95 round latency, prompt throughput and per-hop bytes. Repeated requests should retain their placement under the same conditions. A forced capacity change requires fresh admission. Estimated costs are not performance guarantees.
