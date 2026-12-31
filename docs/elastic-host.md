# Mixed Linux GPU host trial

Use a single Windows coordinator and a single Linux supervisor with one native worker process per selected card. Each process owns consecutive layers. The sites share one authenticated WAN connection. Worker handoffs inside the Linux host use [shared memory](mistral-5-flash.md#hand-over-between-local-cards) between native workers and local pipes otherwise. No extra inbound worker port is required.

## Choose a trial

* **Reproduce a selection.** Use the [layer file procedure](layer-files.md) and the agent's all-cards build at e50c5f8 or the converged branch. An explicit list in the enrollment selects the cards. Every selected card must fit at least one layer. Keep separate private state directories for separate enrollments. Test one selection at a time. The original two-card enrollment and four-segment format still work.
* **Automatic changes on one host.** Use this branch's JavaScript on both ends with the individual-layer native worker. Use one already approved host identity. The Linux operator opts in explicitly because additional devices on the host may be used. A smaller enrollment can offer additional cards without editing a certificate, replacing its original device list or gaining any additional right to receive files. The protocol requires the full set of 28 MXFP4 files on each site plus the Linux tail. File presence and size are checked up front and hashes before first use. There is no automatic sync. See [the layer instructions](layer-files.md) for offline splitting and verification.

Keep the original package to reproduce the earlier trial. For source use Node 22.21 or later and the normal Windows or Linux build. On Linux the source launcher looks for the built executables and their matching HIP, SYCL and CUDA libraries in `~/.cache/moenet-phase0-vulkan/build/bin`. Check the libraries, drivers and PCI IDs per [native backends](native-backends.md). Any discrete GPU with native kernels is eligible, see [which GPUs work](gpu-quickstart.md#which-gpus-work). Each vendor's native driver and a working Vulkan device listing are still needed. A missing runtime excludes that backend. Do not run manual and automatic workers against the same cards simultaneously.

In either Linux example, set `STATE` to the private directory of the approved enrollment and `LAYERS` to the verified layer directory. For fair comparisons, use the same timing method in every run.

### Coordinator

Use this branch on both hosts for automatic layer timing. The native server and worker measure each local GPU at 8 and 16 rows on first use, including a single RTX 5090 and a group of identical R9700s. Allow a few minutes on the first start. Each host caches its measurements under its own `--state`. The checker uses generated blocks, so its estimates exclude the decoder, output head, WAN and remote tail.

```powershell
node tools/gpu-cli.mjs --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --backend native --experts int8
```

In a second shell, run `node tools/gpu-cli.mjs watch`. Use the normal pinned enrollment and compare the approval code out of band before approving. Only expose the port on intended networks. Never copy the authority directory, enrollment keys or control token between sites. Worker GPUs see their input activations. TLS protects the transport and does not provide prompt secrecy from an authorized GPU host.

### Linux with the enrolled GPUs

For a repeatable test on exactly the four enrolled R9700s, start the worker with the existing enrollment and verified MXFP4 cache. The planner can move layers between these cards and Windows. It keeps the GPU list fixed.

```sh
node tools/gpu-cli.mjs --worker --state "$STATE" --model-dir "$LAYERS" \
  --profile mxfp4 --backend native --experts int8 \
  --allow-inference --cache-only --resident --tail
```

Check `placement.policy` and `placement.devices[].layerMs` in the first run report. With costs for every GPU and a movable site boundary, expect `all-layer-ms`. An older Linux worker may omit timing data. For a fixed, fully native group the first request then uses `equal-stage-speed`. With shared reports enabled, a complete prompt of at least 32 full batches supplies median service times per layer on both sites. The coordinator can rebalance once from those observations before the next request, subject to current memory limits. Look for `timingSource` set to `resident-prompt` on a reloaded route. This estimate stays within the session. Prime again after a move before comparing warm timings. Use `list` to check the coordinator's `layerTiming` source and values. For a controlled experiment, the server or fixed worker can [override its local costs](mixed-gpu-placement.md#automatic-placement-on-a-registered-pair) with `--layer-ms`.

### Linux automatic mode

Automatic placement remains the default. In a two-site Nano session where both sides automatically measured every native card, the coordinator can refine the startup estimates once for the current return mode. It uses two consecutive complete prompt reports at the same row count and on the same layout. A card's two service times per layer must agree within 10% and both differ from its startup estimate by more than 10% in the same direction. Other cards retain their startup estimate. The normal memory and balance checks still decide whether to reload between requests. A missing report or a changed layout breaks the pair. Manual rates, separately priced expert placements, and elastic workers bypass this refinement. Older workers that supply timings without specifying their source keep their supplied rates.

Use `--auto-gpus` only when the Linux host may add or drop GPUs between requests. This mode measures each available card and accepts no manual `--layer-ms` on Linux.

```sh
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 node tools/gpu-cli.mjs --worker \
  --state "$STATE" --model-dir "$LAYERS" --profile mxfp4 --auto-gpus \
  --allow-inference --cache-only --resident --tail
```

* At startup and request boundaries the worker discovers available cards by physical PCI address, deduplicates aliases and matches the native backend and architecture. A card that is new to this release runs [the self-test](gpu-quickstart.md#which-gpus-work) once at the worker's start, then the native checker measures its costs. A new card that appears between requests is left out until the worker is started again, because the test takes minutes. Timing results are cached by library, driver, architecture, path and PCI address. A measurement that fails or takes longer than 15 seconds between requests excludes that card until the next connection. The other cards go on.
* Free VRAM is the default. A local `--vram-limit Vulkan0=23GiB,Vulkan3=14GB` sets persistent ceilings by Vulkan ID, and `--vram-limit auto` clears them. Verify these limits after driver renumbering. The launch check refuses changed PCI identities after assignment.
* The [planner](hierarchical-placement.md) compares feasible ordered subsets and their memory-aware splits. Above eight remote GPUs it bounds the search. It ranks predicted bottleneck time times total layer work and prefers the resident split within 3% if still safe. It attempts 512 MiB of additional physical headroom before using a tighter fit. Inspect `available`, `activeDevices`, `omitted`, `gpuWorkers` and `layerCounts` via `list` after submitting a request. Discovery alone does not imply that a card will receive layers.
* With a changed assignment both ends unload, probe again and load a new route. Changes are applied between requests. Loss mid-request fails that request and discards its KV state. The automatic launcher retries recognized transient disconnects with backoff and never submits a prompt again. Successful release stops it. No mid-generation migration or continuous idle polling is implemented.
* The check between requests adds back what the loaded session really holds: free memory before loading minus free memory at the first check. An estimate that is too high therefore never causes a reload. If a card uses more than estimated, the first check can cost one reload into the same assignment. The next check knows the real figure.

### Comparison

Prime the connection and compare the same prompt, output cap, transport, pipeline and policy on the pair, the four R9700s plus 4090, and the full host. Record assigned layers, real output length, time to first token, steady generation speed, per-worker timings and memory. Repeat in reversed order. Separately check the B50 and B70 with and without tail responsibility. A low-cost extra layer may still carry expensive final blocks. Use identical prefixes and batch sizes for logit comparisons. Compare free-running answers for quality.
