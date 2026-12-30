# Mixed Linux GPU host trial

Use a single Windows coordinator and a single Linux supervisor with one native worker process per selected card. Each process owns consecutive layers. The sites share one authenticated WAN connection. Worker handoffs inside the Linux host use local pipes. No extra inbound worker port is required.

## Choose a trial

* **Reproduce a selection.** Use the [layer file procedure](layer-files.md) and the agent's all-cards build at e50c5f8 or the converged branch. An explicit list in the enrollment selects the cards. Every selected card must fit at least one layer. Keep separate private state directories for separate enrollments. Test one selection at a time. The original two-card enrollment and four-segment format still work.
* **Automatic changes on one host.** Use this branch's JavaScript on both ends with the individual-layer native worker. Use one already approved host identity. The Linux operator opts in explicitly because additional devices on the host may be used. A smaller enrollment can offer additional cards without editing a certificate, replacing its original device list or gaining any additional right to receive files. The protocol requires the full set of 28 MXFP4 files on each site plus the Linux tail. File presence and size are checked up front and hashes before first use. There is no automatic sync. See [the layer instructions](layer-files.md) for offline splitting and verification.

Keep the unmodified package for the static trial. For source use Node 22.21 or later and the normal Windows or Linux build. On Linux the source launcher looks for the built executables and their matching HIP, SYCL and CUDA libraries in `~/.cache/moenet-phase0-vulkan/build/bin`. Check the libraries, drivers and PCI IDs per [native backends](native-backends.md). Any discrete GPU with native kernels is eligible, see [which GPUs work](gpu-quickstart.md#which-gpus-work). Each vendor's native driver and a working Vulkan device listing are still needed. A missing runtime excludes that backend. Do not run manual and automatic workers against the same cards simultaneously.

### Coordinator

Measure the local card with the native checker's `--backend cuda --path matrix --device 0 --layer-time`, after confirming its physical PCI address. Give the server its ms8 and ms16 results, in that order. These are generated-block estimates. They do not measure the decoder, head, network or remote tail cost. Without the option the server measures its card itself at the first start.

```powershell
node tools/gpu-cli.mjs --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --backend native --experts int8 --layer-ms "Vulkan0=$($timing.ms8):$($timing.ms16)"
node tools/gpu-cli.mjs watch
```

Use the normal pinned enrollment and compare the approval code out of band before approving. Only expose the port on intended networks. Never copy the authority directory, enrollment keys or control token between sites. Worker GPUs see their input activations. TLS protects the transport and does not provide prompt secrecy from an authorized GPU host.

### Linux automatic mode

Start from the private state directory of an enrolled worker. Specify the actual layer directory if different from its saved cache.

```sh
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 node tools/gpu-cli.mjs --worker \
  --state "$STATE" --model-dir "$LAYERS" --profile mxfp4 --auto-gpus \
  --allow-inference --cache-only --resident --tail
```

* At startup and request boundaries the worker discovers available cards by physical PCI address, deduplicates aliases and matches the native backend and architecture. A card that is new to this release runs the self-test once, then the native checker measures its costs. Timing results are cached by library, driver, architecture, path and PCI address. A test or measurement that fails or takes longer than 15 seconds between requests excludes that card until the next connection. The other cards go on.
* Free VRAM is the default. A local `--vram-limit Vulkan0=23GiB,Vulkan3=14GB` sets persistent ceilings by Vulkan ID, and `--vram-limit auto` clears them. Verify these limits after driver renumbering. The launch check refuses changed PCI identities after assignment.
* The planner compares feasible ordered subsets of up to eight remote GPUs and their memory-aware splits. It ranks predicted bottleneck time times total layer work and prefers the resident split within 3% if still safe. It attempts 512 MiB of additional physical headroom before using a tighter fit. Inspect `available`, `activeDevices`, `omitted`, `gpuWorkers` and `layerCounts` via `list` after submitting a request. Discovery alone does not imply that a card will receive layers.
* With a changed assignment both ends unload, probe again and load a new route. Changes are applied between requests. Loss mid-request fails that request and discards its KV state. The automatic launcher retries recognized transient disconnects with backoff and never submits a prompt again. Successful release stops it. No mid-generation migration or continuous idle polling is implemented.

### Comparison

Prime the connection and compare the same prompt, output cap, transport, pipeline and policy on the pair, the four R9700s plus 4090, and the full host. Record assigned layers, real output length, time to first token, steady generation speed, per-worker timings and memory. Repeat in reversed order. Separately check the B50 and B70 with and without tail responsibility. A low-cost extra layer may still carry expensive final blocks. Use identical prefixes and batch sizes for logit comparisons. Compare free-running answers for quality.
