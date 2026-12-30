# GPU placement

The placement planner reads a JSON description of cards and links. It prints which card should run which routed layers, the predicted speed and the reasons. It opens no sockets and loads no weights.

~~~sh
npm run gpu:place -- examples/placement-1r9700.json
npm run gpu:place -- examples/placement-2r9700.json --counts /path/to/expert-counts
npm run gpu:place -- examples/placement-1r9700.json --splits rtx5090,r9700-a
npm run gpu:place -- examples/placement-2r9700.json --layers rtx5090=14,r9700-a+r9700-b=14
npm run gpu:place -- examples/placement-1r9700.json --set coordinator.fixedMs=60
npm run gpu:place -- examples/placement-mxfp4.json --no-sharing --set model.cutEvery=7 --layers rtx5090=7,r9700-a=7,r9700-b=14
~~~

`--help` lists the options. `--json` also gives the card of every shared expert. The exit code is 1 when nothing fits, including when every row of `--splits` fails. If search stops before it finds a plan, the planner reports that feasibility is unknown.

The MXFP4 example budgets a 32,768-position window. It distributes the estimated file sizes across each group of seven layers. The coordinator still needs its spine, prediction head and caches when all routed layers run remotely. Recalculate both `model.stateBytes` and `coordinator.bytes` for longer windows. MXFP4 timing inputs are assumptions.

## Input

Write each number bare, as `{ "measured": 25, "note": "..." }` or as `{ "assumed": 25, "note": "..." }`. A bare number counts as measured. The planner lists every assumed input under its predictions.

| Field | Meaning |
|---|---|
| `model.layers`, `experts`, `expertsPerToken`, `batchTokens` | Shape of the routed model and of one batch |
| `model.wireBytes` | Bytes per batch, each way, between two stages |
| `model.formats.F.layerBytes`, `expertBytes` | Bytes per layer, and the part that is experts. One number, or one per layer |
| `model.stateBytes` | Cache per layer for the planned window. It grows with the window, so set it for the longest one |
| `model.overheadBytes` | Driver, scratch and alignment on every card. `cards.reserveBytes` adds to it for one card |
| `model.expertTimeFraction`, `expertWireBytes` | For shared layers: the part of a layer's time spent in experts, and the bytes per batch each way for each helping card |
| `model.cutEvery` | Allow cuts only at multiples of this many layers |
| `coordinator` | The card that starts and ends each batch, its fixed time per batch and its own memory |
| `cards` | `freeBytes`, `site` (cards behind one internet line), `system` (cards in one machine) and the measured `layerMs` per batch for each format the card can run |
| `cards[].vramLimitBytes` | Optional VRAM budget per card, in bytes. Use a positive safe integer. Omit it to use all reported `freeBytes`. |
| `links` | `rttMs`, `jitterMs`, `loss` and `mbps`, or a measured `transferMs` for one batch. Use `{ "ab": .., "ba": .. }` when the directions differ. Cards without a link cannot be neighbors |
| `pool.acrossSystems` | Default `false`: a layer stays on one system, though it may use several of its cards. A card with no `system` never shares. `true` or `--across-systems` overrides this |
| `pool.maxRttMs` | Cards share a layer only if RTT plus jitter between every pair is at most this. Default 1 |

## Per-card VRAM limits

The planner uses the smaller of `freeBytes` and `vramLimitBytes` before subtracting the card's reserve, runtime overhead and any coordinator memory. Layers, cache state and expert copies must fit in what remains. The report shows both the reported free memory and the effective budget. These settings apply only to the offline estimate.

For example, this command checks the 7/7/14 split with a 23 GB decimal budget on the RTX 5090 while leaving both Linux GPUs uncapped. The override works even if the input omits `vramLimitBytes`. There is no default limit.

~~~sh
npm run gpu:place -- examples/placement-mxfp4.json --no-sharing --set model.cutEvery=7 --set cards.rtx5090.vramLimitBytes=23000000000 --layers rtx5090=7,r9700-a=7,r9700-b=14
~~~

## Model

* **One batch at a time:** the cycle is the coordinator time, all stages, and latency plus transfer for every hop.
* **Pipeline:** the busiest card or site line sets the speed. The output says how many batches must be in flight. This helps prompt processing or several sequences, where the next tokens are known. It does not speed up one sequence that generates one token after another.
* **Shared layer:** one lead card does the work outside the experts. The time is the mean of the slowest card over random batches, including the exchange. Popular experts go to faster cards and rare ones to slower cards. Spare memory takes second copies of the hottest experts. The prediction leaves out the gain from copies.
* **Expert counts:** older files decide the placement and newer files judge it.
* **Consecutive layers:** the layers on one card, one `system` and one `site` always form one consecutive range. There is no override. Only the coordinator's own work at the start and end of each batch is exempt.
* **Search:** within that rule it tries all orders, pools and cuts, and says so if it had to stop early.

The search compares predictions, and a wrong input gives a wrong placement. Measure `layerMs` and `coordinator.fixedMs` separately on each card before relying on a split.

## Registered GPU trials in alpha.10

With alpha.10 at both sites and a standard cache, a registered MXFP4 trial with two Linux GPUs automatically places 7–14 routed layers on Windows and divides the rest between the Linux cards. All 132 candidate splits use files already present after a normal two-card sync. At 16,384 prompt tokens and equal assumed speeds, a typical split is 9/9/10. Windows is first. Less available VRAM can shift the cut to 8/10/10 or 7/10/11. IQ2 keeps 14 layers on Windows and balances the other 14 on Linux. A single Linux card uses 14/14 for either profile.

Alpha.5 routing fixes the Windows count at seven for dual-GPU MXFP4 and can still choose 7/10/11. Earlier workers and manual configurations without `layerCounts` retain 7/7/14. For a manual trial using upgraded binaries, set the same `layerCounts` on both sites to request a particular split.

The registered planner uses current free memory, local operator caps, the context needed for prompt and output, and optional per-layer timings. It does not read the offline `gpu:place` JSON. To supply timings for both eight-row and 16-row batches in that order, append `--layer-ms Vulkan0=1.38:1.8,Vulkan1=1.38:1.8` to the Linux `--worker` command. Those values illustrate the syntax. Omit the option if comparable measurements are unavailable. Resident sessions recheck placement between requests. See [the Linux cache upgrade](gpu-quickstart.md#expand-the-linux-cache) for the 90 additional valid splits when Windows has less than seven layers of headroom.

The trial keeps every routed layer intact. Sharing individual experts within a layer is an offline modeling option. Prompt processing defaults to five batches in flight with 16 rows per batch where supported. Generation verifies one batch at a time. The planner reserves rollback memory for seven proposals with the default fixed-4 policy or adaptive drafting. The legacy `--draft fixed` route reserves three. See the [mixed GPU placement plan](mixed-gpu-placement.md) for an example and memory estimates.
