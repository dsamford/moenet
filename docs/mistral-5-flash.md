# Mistral 5 Flash multi-host experiment

[PR #19](https://github.com/dsamford/moenet/pull/19) introduced the text-only Flash MXFP4 model and MTP. Nano and Flash can take turns on the same registration port and enrollments. Flash on an MI50, a three-site WAN run and one million positions still need validation.

## Outbound-only Flash relay

Follow the [package instructions and example settings](flash-packages.md#automatic-placement). Each Linux worker runs `flash connect` once. Windows checks `flashOffers` with `list`, then starts `flash auto local.json --settings policy.json --out report.json --wait`. Only Windows needs a forwarded port. A fresh placement uses live PCI-bound inventory, available VRAM and operator caps. The [planner](hierarchical-placement.md) considers up to 128 remote GPUs across 35 hosts and assigns at most 35 remote GPUs to a request. Each host owns a contiguous range, with same-host expert sharing where needed.

For an [MI50](mi50.md#first-flash-trial-on-a-shared-linux-host) between Windows and the lab, use `"include":["middle","lab"]` with the agreed site aliases to require both workers in order. Keep the tail at the lab. Only an intermediate worker may opt into [public layer downloads](flash-packages.md#download-permissions). Enable [direct links](#direct-worker-links) on all three hosts to try sending activations straight to the lab.

The worker authorizes its pinned coordinator to choose the placement. Each selected worker independently checks the local manifest digest, device inventory, VRAM, context ceiling, assignment and fingerprint. No operator exchanges route files. The coordinator report includes `automaticRoute`. For a roster or policy change, release resident workers between requests and reconnect. There is no in-flight migration. Use [manual diagnostics](#manual-route-diagnostics) if each site needs to approve the exact route before loading.

## Capacity and automatic placement

For offline estimates use Node 22 or later from the repository root. These commands do not contact workers or allocate GPUs. A plan that cannot fit exits with code 2. Invalid input returns 1.

~~~powershell
node tools/flash-plan.mjs examples/flash-lab.json
node tools/flash-plan.mjs examples/flash-capacity.json
node tools/flash-plan.mjs examples/flash-workers.json --context 32768
node tools/flash-plan.mjs examples/flash-workers.json --context 1048576 --whole-only
node tools/flash-plan.mjs examples/flash-workers.json --context 1048576
node tools/flash-plan.mjs examples/flash-workers.json --context 1048576 --no-mtp
node tools/flash-plan.mjs --run saved-private-run.json --context 1048576
~~~

**Live probes use currently free dedicated VRAM by default.** The planner takes the lowest applicable Vulkan, driver and native reading for each card. A zero native reading on SYCL means unavailable telemetry, so the Vulkan measurement applies. A lower operator limit is optional. Leave `vramLimit` unset or use `"auto"` to impose no cap. Probes exclude unsupported adapters. An explicit device request must match its PCI identity and backend. A new probe can give the same Windows GPU more layers without restarting the Nano server.

### One Windows card and ten Linux cards

[The two-site example](../examples/flash-lab.json) models one Windows RTX 5090 and one Linux machine hosting six R9700s, a desktop RTX 4090 and Arc Pro B50, B60 and B70 cards. It does not require three additional machines. Its local budget is a sample of 26,891 MiB free. For planning it assumes about 31.35 GiB per R9700 and leaves 1 GiB occupied on each other remote card. The device ordinals are synthetic. Use a fresh probe on each machine to learn the real order and free memory.

| At 1,048,576 total positions with MTP | Estimated usable VRAM | Estimated allocation | Smallest per-card margin |
|---|---:|---:|---:|
| Windows and all ten Linux GPUs | 306.38 GiB | 261.38 GiB | 2.24 GiB |
| Same host without the B60 | 283.38 GiB | 259.94 GiB | 0.55 GiB |

With all ten remote cards, whole groups fit. The example assigns the 5090 one routed group plus the spine and draft model. The B50 gets one group, B70 four, RTX 4090 three, B60 three and each R9700 four. The solver chooses these ranges from the snapshot. With the B60 omitted this particular order instead moves 192 and 160 expert pairs between local HIP cards. Both are capacity estimates. Neither proves residency or quality. Test the whole-group layout first.

Linux exposes **one authenticated link** for all ten workers. Neighbours [hand them on through shared memory](#hand-over-between-local-cards). The [hierarchical planner](hierarchical-placement.md) accepts up to 128 remote GPU offers across up to 35 worker sites, with up to 35 active remote GPUs. Intel lists the B60 as [PCI device E211](https://dgpu-docs.intel.com/overview/support-matrix.html). Flash requires a matching Intel SYCL G21 device at the same PCI address. A Nano self-test does not establish Flash support. Check the native library with `moenet-native-check --backend sycl --device INDEX --path matrix --flash --small --no-speed`, then without `--small`, using the native index and path from that machine. Confirm the device line and independently check a real block before authorizing the route.

### Other capacity examples

The two older examples exercise tight budgets with a historical 23 GiB free reading. `flash-capacity.json` models Windows and a Linux host with four R9700s, an RTX 4090, a B70 and a B50. `flash-workers.json` adds three hypothetical hosts with one 24 GiB card each. A capacity placeholder cannot participate in inference. Each site must supply an actual probe with matching native backends.

| Input at 1,048,576 positions with MTP | Result |
|---|---|
| Original eight cards, 223 GiB budget | Whole layers exceed individual budgets by a combined 33.38 GiB |
| Eleven cards, nominal remote memory, 295 GiB total | Whole layers exceed one R9700 by 0.734 GiB |
| Same eleven, local expert redistribution | Fits on paper by moving 128 expert pairs in the lab |
| Windows 24.84â€“25.44 GiB, each R9700 about 31.35 GiB, other remotes 1 GiB below nominal | Fits on paper by moving 192 expert pairs within the lab |
| Same remote assumptions with 30,000 MiB free on Windows | Windows takes two routed groups and the whole-layer plan fits |

In the fourth example the chosen counts are `1 / 5 4 3 4 2 4 4 / 3 / 3 / 3` in host order. The estimated 5090 footprint is 22.83 GiB, including MTP. The B50 has only 0.38 GiB spare after allowances. These counts are outputs, never configuration. The examples do not establish actual hardware residency. Use a new probe before each layout. The native startup rechecks free memory after hashing the files and validates reported weights, state, scratch and any expert move before inference. Confirm dedicated residency independently during the run.

Whole-layer placement uses the existing `chooseLayers` and `rankGpuSubsets` logic. It can omit cards. An ordered host owns a contiguous interval. Use `--run` only to study a saved placement. Never use Nano speed measurements as Flash timings. Route selection does not yet model the cost of extra network hops.

If no whole-layer plan fits, a second search considers alternative cuts and pairs of compatible GPUs in one host. The native transfer path currently supports HIP pairs of the same architecture and kernel path. It moves the last 32 to 480 experts of one routed group in multiples of 32. Each pair of MXFP4 projections takes 11,698,176 bytes. Each GPU can participate in one move. Allow 16 MiB for staging and 512 MiB additional free space on each partner. The owner opens the peer in its own process, loads each suffix once and stages only selected rows through host memory. The original top-k order, router, shared expert, KV and rollback state stay with the owner. No expert job crosses a WAN. Driver overhead and the second process context on the receiving GPU still require measurement.

## Model and engine

[Mistral 5 Flash](https://docs.mistral.ai/models/mistral-5-flash) has about 422B parameters, with 24B active per token. The [published checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) supports text and images. The first Moenet target is text only. The [model parameters](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/params.json) specify the following differences.

| Component | Flash requirement |
|---|---|
| Positions | Up to 1,048,576 including generated tokens. Reserve space for verification and rollback. |
| Residual | Three streams of width 5,632. A float32 input row occupies 67,584 bytes before framing. |
| Trunk | 92 operations map to 52 GGUF blocks, with 40 recurrent GDP blocks, 12 sparse attention blocks, 36 routed FFNs and four dense FFNs. |
| Attention | 32 query heads, one 256-dimensional KV head, 8 indexer heads of width 128 and top 2,048 positions. |
| GDP | 40 heads of 128 by 64, convolution width 28,160 and kernel length four. Check decay floor, gate and state precision. |
| Experts | 512 routed, 10 selected, one shared. Latent width 1,536, expert width 7,168, squared ReLU with clamp scale 16. |
| Routing | Apply correction bias in logit space for selection. Renormalize the original sigmoid weights and scale by 3.16. The existing Nano ABI uses score-space correction. |
| Output | 262,144 vocabulary entries, independent output matrix, FP32 logits, one MTP block with configured depth three. |

The [reference vLLM implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview) targets SM90 or SM100/103, with different expert, attention and GDP kernels on Hopper and datacenter Blackwell. Its roughly 241 GiB source checkpoint and tensor-parallel deployment guide describe a different artifact and hardware topology. Use its outputs and pinned llama.cpp b13735 NemoChonk as references. Keep the existing Windows and Linux worker architecture for SM120, HIP, SYCL and Vulkan. Every backend needs its own capability and correctness check.

## Files and memory accounting

Use the [pinned GGML revision](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF/tree/0ae3ff0111b4c61970dbc979d863cb626a465179). The exact filenames, source SHA-256, header lengths and header digests are in [flash-model.mjs](../runtime/wan/flash-model.mjs). The three text parts plus the MTP file total 242,782,041,504 bytes, about 226.11 GiB on disk. The planner charges aligned tensor payloads, including MTP's separate embeddings. It excludes metadata and vision weights. Retain the [model license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md) with the model. Moenet's MIT license covers the code.

~~~powershell
node tools/flash-split.mjs --from SOURCE_DIRECTORY --plan
node tools/flash-split.mjs --from SOURCE_DIRECTORY --out NEW_DIRECTORY
~~~

The first command verifies file lengths and header hashes only. The second requires all source files and `LICENSE.md` or `MISTRAL-LICENSE.md`. Allow another 227 GiB plus filesystem overhead beside the source. It streams a private staging tree, checks all source digests, verifies each output by reading it back, then renames the tree. The manifest is `flash-layout.json`. Block 24 crosses source shards. The spine owns blocks 0 through 2, token embeddings and output projection. Each of the 36 routed groups owns its block and intervening blocks before the next group. The tail owns blocks 50 and 51, final read and normalization. The draft file stays byte-identical. Independent full splits on Windows and Linux produced byte-identical manifests.

Budget 1,280 bytes per token per sparse layer for FP16 K, V and index keys, including a thirteenth layer with MTP. The recurrent estimate allows two FP32 matrix slots beyond the rollback window, plus a convolution ring with room for 16 rows and the kernel. Scratch defaults to 1 GiB per device on top of the backend reserve of 512 MiB for known Intel cards or 768 MiB otherwise. At one million positions the maximum transport batch is eight. Flash's separate MTP microbatch is two, bounding one 32-head FP32 attention score tensor to 256 MiB. This bound excludes all other workspace. The coordinator reports scheduler compute memory separately at startup. Actual peak allocations and WDDM residency still need testing.

## Build and prepare the chain

Build from the exact same reviewed revision on each machine. Follow [Windows setup](windows-build.md), [CUDA](native-windows.md) and the [Linux worker instructions](gpu-quickstart.md). The Windows coordinator requires a separate Vulkan build with `MOENET_FLASH`, plus the native CUDA worker. Run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File runtime/wan/build-flash.ps1 -Jobs 4` from the repo root after preparing the pinned llama.cpp archive and Windows DLLs. Use the printed fresh directory as `decoderBin`. The native worker directory `bin` must contain the matching `moenet-vulkan-info`, `moenet-segment-native` and backend libraries for that site. Old Nano executables cannot provide the Flash handshake. See [Flash trial packages](flash-packages.md) for matched binaries, local split verification and exact context coverage.

## Manual route diagnostics

The following optional workflow uses fixed route files in place of `flash connect` and `flash auto`. Keep probes, manifests, model data, endpoint addresses, keys, prompts and reports in private storage outside Git. Use absolute local paths. An operator creates a separate `local.json` per site. The minimal probe example is for Windows.

~~~json
{
  "site": "coordinator",
  "coordinator": true,
  "bin": "D:/private/flash/native",
  "vramLimit": "auto"
}
~~~

Use a distinct site name and `"coordinator": false` on every remote host. Omit `devices` to discover admitted GPUs, or supply explicit local Vulkan IDs as an array. Run the first command at each site. Collect its output privately. Only the coordinator assembles the route. Supply the probe files in network order, coordinator first. The site names and filenames below are placeholders.

~~~sh
node tools/flash-trial.mjs probe local.json --out site-probe.json
node tools/flash-trial.mjs assemble settings.json windows.json lab.json --out route.json
node tools/flash-trial.mjs plan route.json
~~~

The `settings.json` file specifies a positive `epoch`, total context and the SHA-256 of the verified `flash-layout.json`. Replace the placeholder with the real digest. Start with the short context.

~~~json
{
  "epoch": 1,
  "context": 32768,
  "manifestSha256": "REPLACE_WITH_64_LOWERCASE_HEX_DIGITS",
  "rows": 8,
  "pipeline": 5
}
~~~

Links use `float32` unless you choose otherwise, see [link formats](#link-formats). Private links with their own TLS endpoints use `float32` unless `"format"` is set. For three or more sites without `--relay`, assembly preserves the original private-chain behavior with a single fixed format.

Share the immutable `route.json` privately. The plan lists the participating sites, shard filenames, estimated allocations, expert ranges and fingerprint. Only those sites participate. On a membership or memory change, collect fresh probes, increment the epoch and recompute. A changed route requires new approvals. There is no in-flight migration. A disconnection ends the request. Start subsequent sessions with fresh state.
Newly assembled routes prefer whole groups. When a local expert split is necessary, the planner balances free memory between its two cards in 32-expert increments. Previously assembled routes keep their original cuts. Reassemble if the roster or available memory changes and approve the new fingerprint.

Each participating site extends its own local settings.

- Prefer existing local splits at both sites. Set `modelDir` before probing to include the SHA-256 of the verified layout in each snapshot. Each directory must contain the approved manifest, license and assigned files. Independently verify the manifest digest and binary checksums. Then run `node tools/flash-trial.mjs verify route.json local.json` and compare the fingerprint at every site.
- Each site checks the SHA-256 of its files before it loads them, four at a time. That suits an SSD. For files on a hard disk set `"hashThreads": 1` in the local config, because it reads one file at a time faster. The highest value is 16. `audit` takes `--hash-threads N`.
- Windows also sets `decoderBin`, a single-line `prompt` and `outputTokens` from 2 to 4,096. Use raw text for the initial test. The Flash chat template remains unvalidated. The current experimental chain uses head return, fixed depth three MTP and seven rollback positions. The context limit includes both input and output.
- After operator approval, set `approvedFingerprint` in each local config to the exact shared plan fingerprint. Then start the sites as described below. The output path must be new. An interrupted attempt can leave an empty file. A capacity run that ends early keeps a diagnostic report, and the command or the server log says so. Validate frame totals, memory evidence, token quality and rollback. The coordinator report includes text and must remain private.

### Manual outbound relay

For a manually approved route each Linux worker dials Windows over its own enrolled TLS connection. Use the same relay-capable revision everywhere. Leave `listen` and `next` unset.

1. On the third machine [qualify one idle MI50 offline](mi50.md#first-flash-trial-on-a-shared-linux-host). Keep the other cards serving their existing jobs. Confirm a gfx906 build and the PCI address. Enroll only after the Nano and Flash self-tests pass. Use a dedicated private state directory. Each operator supplies a fresh probe.
2. On Windows, assemble probes in order. Put the MI50 before the lab so the lab owns the final normalization and sends the shorter reply. `--with` requires both workers to own layers while leaving GPU selection and layer counts automatic. Omit it to allow an unnecessary site to sit out.

~~~sh
node tools/flash-trial.mjs assemble settings.json windows.json middle.json lab.json --relay --with middle,lab --out route.json
node tools/flash-trial.mjs plan route.json
~~~

3. Check `shards`, the selected devices, headroom and fingerprint. Provide only the license, verified layout and assigned files to a new worker through a trusted channel. The relay never sends weights. Keep existing verified splits in place. All participants check the same fingerprint independently and set `approvedFingerprint`. Peers see activations and metadata. Use trusted operators and a non-sensitive test prompt.
4. Start the enrolled workers in either order using the commands below. Wait for **all** selected sites to report ready under the same fingerprint. The coordinator matches each by approved enrollment, site name and fingerprint. To pin a site or disambiguate multiple matches, map each alias to its enrollment code under `workers` in the coordinator's **private** settings. Never put credentials in the route. If one worker is missing or ambiguous the run stops before loading the coordinator.
5. Run once with a short known prompt and inspect `completed`, output tokens, rollback and allocation records before increasing context. The relay requires matching drains and a coordinator completion message. A broken link ends the request. Resident sites rejoin for a fresh request. Releasing any member also retires the shared Windows allocation. Other remote sites remain available until separately released or timed out.

**Planning inputs.** The shared planner uses free VRAM with optional local caps and selects a feasible GPU subset. Flash supplies its own file sizes, KV, rollback and MTP costs. The [1M sample](../examples/flash-mi50.json) uses hypothetical capacity. Try `node tools/flash-plan.mjs examples/flash-mi50.json` offline. It assigns one group to the MI50. Never reuse a sample as a live probe.

For a more accurate comparison, a worker can supply measured Flash milliseconds per layer by batch size in its private settings, e.g. `"flashLayerMs":{"Vulkan0":{"8":1.2,"16":2.3}}`. Unmeasured cards use the median available remote rate, the local rate or equal weights. Nano timings are ignored. Optional coordinator settings such as `"links":{"lab":{"class":"internet","rttMs":42,"upMbps":250,"downMbps":500}}` describe each link from Windows. Use measured values. Missing estimates assume an internet link, 50 ms and 100 Mbps each way. The actual link class is negotiated at connection.

For whole-layer candidates, `networkEstimate` ranks the combined pipeline cycle and serial verification costs using Flash frame sizes, one RTT per machine and shared WAN capacity. It uses four verification rows and the supplied layer costs for both phases. It excludes decoder overhead and queueing. These figures are planning estimates. The emergency same-host expert redistribution search prioritizes fitting the weights and has no timing estimate. Reassemble with a new epoch and reapprove after changes to membership or capacity.

## Direct worker links

In the [four-site Mac trial](https://github.com/dsamford/moenet/blob/main/docs/macos-worker.md#four-site-trial), Windows coordinates the MI50 host, the Mac and the Linux lab. Both intermediate sites can fetch their assigned layers. With all peer introductions successful, the MI50 sends residuals to the Mac, the Mac forwards them to the lab, and the MI50–lab socket stays on standby. Check the two boundaries independently because either can use the relay.

With [automatic placement](flash-packages.md#automatic-placement), add `--peer-links` to the Windows **server** and each Linux `flash connect` command. Leave `flash auto` unchanged. Once the selected workers are ready, the coordinator introduces each consenting pair, including pairs that do not share a layer boundary. It prepares the next set of links when resident workers return between requests. No token waits for on-demand discovery. Initial placement and reconnects can still require setup before admission.

**Address visibility.** Each participating worker can learn every other consenting worker's public IP and, on a shared network, a local address. Enable this only among trusted operators. Temporary TLS identities travel over the enrolled channels. Idle connections carry setup and heartbeat messages only. They receive no activation, weight transfer or bulk speed probe. Peers check direction, the assigned route and wire format before any activation is sent.

**Which links carry data?** Each host owns a contiguous range of layers. Every batch traverses those ranges in order. Only the owner of the next range receives the residual. For Windows → MI50 → lab, the MI50 forwards activations to the lab and the lab sends the final vectors to Windows. Frame counts and completion checks still use the enrolled connections. Within a host, expert selection can move work to another local GPU. It cannot skip a transformer layer or select a different WAN peer per token. A worker sees the activations it processes.

For a manual route keep the `--relay` assembly and approved fingerprint. Enable `--peer-links` on the Windows server and both workers' `flash run` commands. Automatic discovery needs no new forwarding rule. Only in this manual workflow, a worker with an approved reachable listener can add `--peer-address HOST:PORT` and optionally `--peer-listen IP:PORT`. Keep addresses out of the shared route.

**Fallback.** If an endpoint opts out or a candidate connection fails during discovery or authentication, Windows forwards the activation over its existing channels. A failed peer confirmation can return the whole group to the relay before inference. If a live link fails after processing starts, the affected request fails. Resident workers rejoin and use the relay for the next submitted request before attempting a fresh direct link. This avoids replaying a batch against partially advanced caches. A lost coordinator connection still interrupts the run.

**Evidence.** Ready means loaded. In automatic placement, `peerSetup: prepared` means connection setup has finished. The coordinator confirms which boundaries will carry data at admission. Check `peerHops` in the coordinator report for each edge's `from`, `to`, `mode` and either direct format and RTT or the fallback reason. On a direct MI50-to-lab run, the MI50's `route.wire.direct.after.sentBytes` equals the lab's `route.wire.direct.before.receivedBytes` and both are positive. Windows reports zero activation bytes for `route.wire.peers[0].receivedBytes` and `route.wire.peers[1].sentBytes`. On the relay, both counters are positive. Account for different formats when comparing byte counts. Counters exclude connection setup, TLS overhead and control traffic. The planner's `networkEstimate` is still a relay estimate. Use the actual reports to compare timings.

### Start over the registration port

These steps apply only to manually approved routes. Repeat the worker steps at each selected site. Each worker uses its Nano address, port and certificate. For a new machine use `--join HOST --pin SHA256 --enroll-only`. See the [packaged service commands](flash-packages.md#serve-a-two-site-trial).

1. Release a loaded Nano session and end the Nano worker on that machine. A worker can serve only one of the two at a time. The server refuses the second one, and a lock file in the worker's state folder stops it before it loads a card. The registration server can keep running, but its version must support Flash. A new version doesn't need a new enrollment.
2. On the worker, run `node tools/flash-trial.mjs run route.json local.json --out NEW_REPORT.json`. It connects, verifies its files, loads its cards and prints `Ready. Waiting for the coordinator to start.` It waits for up to an hour.

   Loading takes minutes, so the worker keeps its cards loaded when a request ends, fails on the coordinator or loses its connection. It registers again by itself with the same route and prints `Ready` again. Your approval covers this fingerprint until the worker ends. The first report goes to the `--out` file, later ones to `NEW_REPORT-2.json` and so on. The worker unloads its cards and ends after an hour without a request, after a failed GPU stage, or when you press Ctrl+C once. With `--once` it ends after the first request.

   The coordinator says why it closes the connection: its decoder or GPU stage failed, the request failed for another reason, the server stops, or you released or revoked the worker. The worker prints that. The text of the error stays in the coordinator's server log. After a release or a revocation the worker unloads its cards and ends. A server of an older version closes the connection without a reason, so there stop the worker itself.
3. On the coordinator, run the same command with its own files while the registration server runs. The server checks the route, the approval and the free memory, loads its card and starts. Add `--wait` to wait for the final report and validate the outcome. Otherwise the command returns a request ID and `list` shows the latest status.

After every request, also a failed or interrupted one, every site prints and saves the same [run report](gpu-telemetry.md#flash-requests) in `reports` below their state folder: speed, rounds, each card's times and memory, the links, and every pause of 1 s or more with what it waited for. It contains no text and no token ids. The coordinator's `--out` file still has them and stays private. Turn reports off with `--no-report` on the worker's command or on the registration server.

Add `--state DIR` on a site whose Nano state is not in the default folder. The coordinator accepts only an enrolled worker that waits with the same fingerprint and site name. If several do, set `"worker"` in its `local.json` to the 16-character worker code. Nano runs are refused on a worker that waits with Flash, and everywhere while Flash runs. The coordinator checks its files, memory, decoder and draft model before it uses the connection, so a mistake there doesn't cost the worker its loaded cards. Every request starts with fresh state.

### Reuse the Windows GPU

An enrolled coordinator keeps one loaded local worker, decoder and MTP model by default. Run the same command again with a fresh report name when the worker shows ready. Each request starts from position zero and must drain before another starts. The local named pipe stays open. Each request still requires the enrolled peer and approved route. The operator can change the prompt and the normal output budget without reloading weights.

Use `moenet list` to see `flashResident` and its idle deadline. Use `moenet release CODE` between requests before switching to Nano. Release, revocation, server shutdown, a failed request, a failed process or one idle hour retire the coordinator. Changing worker, fingerprint, model location, local GPU budget, coordinator options or a capacity-fill prefix triggers fresh admission and loading. Release first if you replace weights or binaries in place. A worker using `--once` ends independently. Set `"resident": false` in the Windows settings for one-shot use.

The two models share the decoder, MTP verification, prefill pipeline, native stage interface, link codec and CUDA PCI checks. Flash supplies its own geometry, grouped layers, MTP projections, indexer kernels, rollback allocation and expert layout. To select the Windows CUDA coordinator in a package that includes it, merge these fields into the private coordinator settings and replace the path.

```json
{
  "decoderBin": "D:/moenet-flash/bin/cuda",
  "coordinatorBackend": "cuda",
  "draftKernels": "native-q8",
  "warmup": true,
  "warmPrefix": 16384
}
```

Keep `bin` pointed at the main package bin directory for the native worker. The default decoder is Vulkan with GGML MTP. CUDA also supports `"draftKernels": "ggml"`. A device or kernel mismatch fails before inference. The custom Q8 kernels accelerate draft projections only. They do not set the activation transport or expert weight format.

Warm-up runs once per load. It exercises the local pipeline, verification widths and MTP commits using synthetic return vectors without sending them to Linux. The optional warm prefix primes the sparse path using cache metadata. It must fit the context with room for rollback. Automatic Flash sessions warm a full batch starting at position 2,048 when the context has room. The default prefix is 2,056 with eight rows and 2,064 with sixteen. The first load may take longer while the driver compiles the kernels. Explicit values, fixed routes and capacity-fill requests retain their existing behavior. Set `"warmPrefix": 0` to disable the long prefix while keeping ordinary warm-up. Warm-up clears the contexts before the first prompt. Set `"warmup": false` and omit `warmPrefix` for a cold control.

Check `coordinator.backend`, `draftKernels`, `overlap` and `warmupMs`, then compare `residency.id`, `request` and `reused` across reports. Use `report.firstTokenMs` for prefill through the first output and divide the remaining generated token count by the remaining wall time for generation. Report process loading and warm-up separately.

### Link formats

Flash sends `float32` on every link by default, which is exact. This differs from Nano, where compatible internet links default to INT8. A choice always wins over the default:

* `assemble` accepts `--wan-format` for internet links and `--lan-format` for local ones.
* `flash auto` reads the same two choices from its policy file, for example `"formats":{"wan":"int8"}`.
* A `"format"` in either file applies to every link. Combining it with a choice per class is an error.

Both formats are part of the fingerprint, and each measured link picks one of them. INT8 sends 28% of the bytes. It rounds values, so later tokens can differ. Consider it if a slow upload limits long prompts. Routes that are already saved name their formats and keep them.

### Check the activation format

Inspect `link.format` on each worker. The coordinator's `links` and `route.wire.peers` list each enrolled connection in route order. The first also appears as `link` for compatibility. An intermediate worker forwards all three streams. The tail returns one. Equal formats preserve packed bytes across the relay. A change of format requires decoding and re-encoding. A direct hop encodes once using the approved format for its own link class. To compare formats use the same snapshot with a different fixed format and approve the new fingerprint everywhere.

Compare `route.wire.sentBytes` and `route.wire.receivedBytes` on the coordinator against the summed opposite counts on the enrolled workers. They count framed inter-site activations, including the 16-byte headers. They exclude TLS, TCP, heartbeats, handshakes and control messages. The older `route.sent` and `route.received` totals include local pipes. INT8 rounds activations, so compare generated tokens, rejection recovery and task results as well as byte counts.

### Start a longer chain

To keep using an existing private chain, omit `--relay` and use the adjacent TLS endpoints outside enrollment.

- Each worker sets `listen` with a bind IP in `host`, TCP `port`, PEM paths `ca`, `cert`, `key` and the predecessor's certificate DNS name in `clientName`. Each site except the last sets `next` with the successor's `host`, `port`, local PEM paths and the expected DNS name in `servername`. Use mutually authenticated TLS 1.3 over private routes with unique certificate names. For a shared enrollment name, also set the endpoint’s `peerSha256` to the exact peer certificate’s lowercase SHA-256 fingerprint without separators.
- Start the command above once per site in reverse order, starting at the tail. Wait for each listener before starting its predecessor. The coordinator starts last.

Peers can see activations and metadata. Only use trusted operators and non-sensitive prompts.

Each worker keeps its own ordered queue. The chain verifies the manifest, epoch, route, context, codec, rollback and ownership before the first frame. The final worker returns normalized hidden states. Intermediate sites relay the reply without re-encoding. The launcher handles one request with no live hot join. Model files stay local. The Flash trial does not start a file-sharing service or sync weights. For an exact capacity run see [the token budget and completion checks](flash-packages.md#capacity-runs).

## Hand-over between local cards

Neighbouring workers on a Linux machine pass batches through shared memory. The first worker copies its result into one of four slots and wakes the next one directly. The site process gets only a 16-byte notice from it, in order, for the timings and errors. No card reads another card's memory, so CUDA, HIP and SYCL workers can be neighbours in any combination. Cards that hold experts for a neighbour aren't affected.

* **Checks.** The sender checks every value for infinities and NaN. The receiver copies the batch, checks every value again and compares a sum over the whole batch, the slot number, sequence, position, row count and first block. A stale, repeated, damaged or misdirected batch ends the session with an error, as does the death of either worker. The site process still checks everything that leaves the machine.
* **Memory.** Each pair of neighbours needs 4.1 MiB in `/dev/shm` with 16 rows and 2.1 MiB with 8. A container has 64 MiB there by default. The area belongs to the worker account only. Its name is removed before a worker starts, so nothing stays behind after a crash.
* **Fallback.** A pair keeps the pipes through the site process if there is no room or if one of its workers is older. The log and the run report then say so. Windows always uses the pipes.
* **Comparison.** Set `MOENET_HANDOFF=0` for the site process to use the pipes everywhere. `MOENET_HANDOFF=check` also sends both ends of every hand-over to the site process, which compares them byte by byte. That is slower than the pipes.

## Coordinate a trial after PR #19

The original `tools/watch-flash.mjs` retired with PR #19. Check the exact release commit and archive digests, verify model files and agree on the GPU window before offering capacity. A GitHub release alone never authorizes a live session.

## Remaining validation

1. Verify the complete model split, Flash tokenizer, MTP and end tokens against the pinned original. Test matching GPU builds for all admitted hardware before a mixed run.
2. Capture teacher-forced target logits, routed IDs, recurrent state and rollback on a short reference. Compare the whole and split HIP paths. Check rejection recovery and the sparse attention threshold. A CPU router check cannot establish model quality.
3. Validate the multi-host path with a short float32 smoke test, then 16K, 32K, 128K, 256K, 512K and 1M total positions. Require dedicated VRAM, correct operator-approved routing and stable output at each step. Watch memory at every increase.
4. Compare forced prefixes, top-token agreement, task accuracy, instruction compliance, copying, contradictions and repetition before enabling compressed links. Verify Nano regression coverage and both package builds before any release.
