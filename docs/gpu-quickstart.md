# Moenet two-site GPU trial

One TCP port connects a Windows RTX 5090 coordinator to one Linux host with one or two Radeon AI PRO R9700 GPUs. The worker initiates both enrollment and its subsequent authenticated connection. Approval authorizes the worker to download the Linux layers. GPU execution requires a separate opt-in and a local run command.

**Testing alpha.12 on the RTX 5090 and both R9700s?** If already enrolled with MXFP4, [start a native session](#start-a-native-session) and [compare fixed three with adaptive](#compare-fixed-three-with-adaptive). For a new MXFP4 deployment, follow [the model preparation steps](#native-mxfp4-experts). Sections 2–4 below use IQ2, the default profile.

**Running this branch from source?** Follow the [mixed Linux host trial](elastic-host.md) for automatic native GPU timing on both sites. You can keep the enrolled GPU list or let Linux discover available devices between requests.

**Comparing return size and history drafting?** Follow the [tail sync and comparison guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-return-comparison.md) for the one-time 311 MB transfer and resident session. The server defaults to full returns. Use `--draft marginal` or `--draft history` with `--return full` or `--return head` to compare each change.

## 1. Extract the matching packages

Download the Windows x64 ZIP or Linux x64 tar.gz from [alpha.12](https://github.com/dsamford/moenet/releases/tag/v0.1.0-alpha.12). Compare the downloaded archive's SHA-256 with the release's `SHA256SUMS` before extracting. Run the commands below from the extracted directories. No compiler, separate Node installation or npm install is needed.

| Host | Prerequisites | Check files and identify GPUs |
|---|---|---|
| Windows x64 | Current Visual C++ x64 runtime with OpenMP and a working NVIDIA Vulkan driver | `.\moenet.cmd verify` then `.\moenet.cmd inventory` |
| Linux x86-64 | Ubuntu 24.04 or compatible, glibc 2.38+, GLIBCXX_3.4.32, libgomp, libvulkan.so.1 and an AMD Vulkan driver | `./moenet verify` then `./moenet inventory` |

Use x86-64 CPUs with AVX2, FMA, F16C and BMI2. Both packages include the same registration service. Running the service on Linux also needs the system OpenSSL 3 or 4 CLI. The Windows package includes OpenSSL. Only Windows hosts the strict decoder in alpha.12. Current source builds also support the [Linux coordinator](#which-system-can-do-what). Both sites use host buffers for IPC and TLS. Both operators see intermediate activations. Use trusted machines and public trial inputs.

## 2. Start the coordinator once

Current Windows builds prefer dedicated VRAM for the decoder and local GPU worker. The server writes timing diagnostics to standard error. No extra launcher is needed. To keep your own Vulkan settings, set `$env:MOENET_GPU_VRAM='0'` before starting the server. To turn off timing separately, set `$env:MOENET_GPU_TIMING='0'` before startup. Alpha.4 includes these defaults and the checkpoint JSON fix.

If the matching server is already running, skip straight to `list`. For an upgrade, stop the old server when idle and restart it from the new package with the same settings. The registration default is **TCP 18442**. For an internet trial forward just that TCP port to the Windows machine's LAN address. Prefer a private route or restrict the port to the expected peer. No inbound port is needed on Linux. Moenet does not modify the router or firewall.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442
~~~

The process runs in the foreground. In a second PowerShell window, use `.\moenet.cmd list` for the server certificate pin and `.\moenet.cmd watch` for a live view of pending requests and registered workers. Without `--bind`, the listener stays on loopback. A specific local IP can also be used. The worker uses the externally reachable port when forwarding maps two different ports.

The server uses the original split under `%LOCALAPPDATA%\Moenet\models\phase0\chain4` and the matching `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` under `%LOCALAPPDATA%\Moenet\models`. Override those paths with `--model-dir DIR --head FILE`. Set `--windows-device VulkanN` if the 5090 is not Vulkan0.

Only the server needs the original V4 split. Keep `manifest.json`, `MISTRAL-LICENSE.md`, `spine.gguf` and `segment-0.gguf` through `segment-3.gguf` together. If the split is missing, follow the [V4 preparation instructions](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/chain.md#reproduction). The included splitter runs with `.\bin\node.exe runtime/wan/split.mjs --model FULL.gguf --dir NEW_DIR --workers 4 --count 28 --chain`. Here four is the number of files. The trial runs only one process per participating GPU plus the coordinator.

## 3. Register the Linux host

Send the server's reachable hostname or IP, port and complete 64-character SHA-256 pin to the worker operator through an authenticated channel. Replace the example values below. For two Linux cards use `--linux-devices Vulkan0,Vulkan1` in execution order. Each must have a distinct physical device ID in inventory.

~~~sh
./moenet --join gpu.example.net --port 18442 --pin SERVER_PIN --hostname r9700-lab --linux-devices Vulkan0 --sync-only
~~~

The worker generates its private key locally and displays a 16-character approval code. The Windows operator sees the requested hostname, observed peer address, GPU IDs and code. Hostnames are self-reported. Confirm the code directly with the other operator before approving. Pending requests expire after five minutes. Replace `CODE` with the matching code.

~~~powershell
.\moenet.cmd list
.\moenet.cmd approve CODE
~~~

Use `.\moenet.cmd deny CODE` to reject a pending request. On approval, the worker gets its own certificate and the public CA certificate. It reconnects using mutual TLS on the same port. No one needs to copy CSRs, CA keys, worker private keys or handwritten JSON files.

The worker receives only the matching manifest, required model license and segments 2 and 3. The two GGUFs total **12,111,876,352 bytes**, about 11.28 GiB. Reserve at least 13 GiB on a local filesystem supporting hard links. Use `--model-dir DIR` at first join to choose the destination. Each chunk is checked in transit and both files must match their pinned hashes. The manifest is installed last. Keep partial files after an interruption. Run `./moenet --worker --sync-only` to resume or check an existing installation. A mismatched completed file is never overwritten.

`--sync-only` exits after transfer. Without that flag the worker remains connected with GPU execution disabled unless `--allow-inference` is present. Enrollment and syncing require no idle GPU. Review the [model terms](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/00-nano.md) before approving transfers. The public packages contain no model files.

## 4. Run one explicit trial when both sites are ready

On Linux, reconnect after syncing. If a previous idle connection is still open, stop that worker with Ctrl+C first.

~~~sh
./moenet --worker --allow-inference
~~~

On Windows, wait for `ready` with `allowInference` set to true, then choose one worker site. Each invocation covers all 28 routed layers. Start small and use a new report filename every time.

~~~powershell
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --out gpu-16384.json
~~~

The control command schedules one trial. Use `list` to see its last status, then inspect the saved report for the outcome. By default the session closes at completion. Reconnect before the next trial or use resident mode below. Either site can abort by stopping its process. Only one trial runs on the coordinator at a time.

After the request both hosts also save the same [run report](gpu-telemetry.md) with timings only. Print it on either host with `report`, or start a site with `--no-report` to turn it off.

Inspect the completion and the report's coverage and timing fields. The historical 16,384-token reference covers the original native CPU route. One two-site RTX 5090 and R9700 trial matched all 256 checkpoint choices and 16 generated tokens. Its FP32 logit hashes differed, so the report recorded `localParity: false`. Full-window GPU inference remains unverified. No matching million-token CPU reference ships with this release. See the [memory estimates and stage gates](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-sites.md#target-and-acceptance) before attempting a larger stage.

## GPU memory and prompt settings

The default on **each** GPU is the current driver-reported free VRAM. To reserve room for other applications, set a lower maximum on the machine that owns the GPU. These examples are independent. Omit the option for automatic budgeting on a new deployment.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --vram-limit Vulkan0=23GB
~~~

~~~sh
./moenet --worker --profile mxfp4 --vram-limit Vulkan0=16GiB,Vulkan1=28GiB --allow-inference
~~~

Use IDs from the local `inventory`. The same flag works with `--join`. Each list replaces that site's previous limits in its private `--state` directory. Unlisted local GPUs use their available memory. Use `--vram-limit auto` on startup or reconnect to clear all saved limits. Accepted units are bytes, MB, GB, MiB and GiB. 23 GB equals 23,000,000,000 bytes. For manual site JSON, use a local field such as `"vramLimitBytes": {"Vulkan0": 23000000000}`.

Check `inventory` for `memorySource`. When the PCI bus ID matches, the runtime takes the lower of Vulkan's free estimate and the NVIDIA driver or Linux AMDGPU counter. Without a matching counter it uses Vulkan alone. If the driver reports the full capacity as free, set a conservative limit.

The site compares estimated weights, context state and score scratch against the smaller of the limit and free VRAM. It checks again before starting workers. A shortfall stops the trial. Additional scratch, other programs and driver paging can affect actual usage. The driver retains control of actual allocation and residency. Inspect the reported slack and allow headroom.

Registered `run` chooses a [memory-aware prefill window](joined-prefill-telemetry.md) when the decoder and every site support it. The limit is **128 frames**, up to 2,048 outstanding prompt rows with 16 per frame. A capable worker may join up to 1,024 rows. `--pipeline auto` is the default. Use a number to cap the window, including `--pipeline 1` for serial prefill. Direct `execute` defaults to 16 frames. Older registrations allow up to 16 frames within peer limits. The default `--rows auto` selects 16 rows per frame where supported. Use `--rows 8` to force smaller batches. A registered worker running alpha.8 or earlier limits the request to eight rows and depth eight. At contexts above 524,288 positions, automatic selection uses eight rows and an explicit 16 is rejected. Manual sites must match row counts and depths above eight.

Warm-up runs automatically before the first prompt on a fresh route. Use `--no-warm-up` for a cold start or `--warm-up` to request it explicitly. Compare hashes only for the same model, assignment, driver, kernels and batch shapes. Check `prefillRows`, `pipeline`, `warmup`, `draftPolicy` and `rollbackWindow` in the report.

## Adaptive speculative decoding

See [GPU depth experiments](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-depth-experiments.md) for the Windows coordinator, verified history drafting, fixed widths, measured costs, quality gates and numerical replay.

The source build defaults to `--draft fixed-4` on a seven-slot route. Each verification batch has one pending token and up to four proposals. `draftPolicy` identifies the policy. The session can still advertise `adaptive` to negotiate seven rollback slots. A registered legacy worker or an existing three-slot session uses up to three proposals. The published alpha.12 coordinator defaults to adaptive, so pass `--draft fixed-4` explicitly with that binary.

Select `--draft adaptive` for dynamic depth. The Windows MTP head starts with three proposals and may extend to seven using confidence gaps, recent acceptance and measured sweep and draft times. A stop token or the remaining output budget can shorten the draft. Each sequential WAN round verifies the pending token and all proposals together. The target accepts the matching prefix, replaces a rejected token with its own choice and discards the remaining proposal state. Frequent early misses shorten subsequent drafts. Deeper batches can save round trips but cost more compute and bytes.

* Use `--draft fixed` for the alpha.9 policy of up to three proposals. An older registered worker selects fixed mode automatically. An explicit adaptive request fails if the worker cannot roll back seven proposals. Check `limits.drafts` in `list`.
* Manual sites must select the same draft mode. When connecting to an older direct worker, use `--draft fixed --rows 8` on the upgraded site and match the old worker's row count. Keep each package's binaries together.
* For a [matched comparison in one connection](#compare-fixed-three-with-adaptive), use `--draft fixed-3` and `--draft adaptive` on the registered coordinator. Keep prompt digest, row count, pipeline, layer placement and output limit identical. Compare warm runs using `decodeSweeps` per generated token after the first, generation speed, factual coverage and the text itself. `draftHistogram[d]` counts sweeps with exactly `d` proposals. See `steps` for accepted and discarded work. A lower sweep count alone cannot establish a speed or quality gain.

## Native MXFP4 experts

Use a build with `--profile` in its help on **both** hosts. This option first shipped in alpha.4. The default `iq2` profile preserves existing results. Selecting `mxfp4` uses the [ggml-org MXFP4 target](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b) with the same separate MTP head. All 56 routed expert matrices use MXFP4. Other tensors use Q8_0, BF16 or FP32. WAN frames remain FP32.

Skip preparation if the MXFP4 split already exists. For a fresh Windows source checkout, reserve about 107 GB for the full model and split plus space for the head. Run these commands from the repository root. If Python reports a redirected path, use that verified file as `--model`.

~~~powershell
$models = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$source = Join-Path $models 'mxfp4'
$model = Join-Path $source 'NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
python tools/download_gguf.py --profile mxfp4 --dir $source
& ./runtime/wan/fetch-mtp.ps1 -ModelDir $models
node runtime/wan/split.mjs --model $model --dir "$models\phase0\chain4-mxfp4" --workers 4 --count 28 --chain
node tools/gpu-plan.mjs 16384 2 mxfp4
~~~

With the standard cache and two enrolled Linux GPUs the RTX 5090 runs the spine, MTP head, segment 0 and optionally part or all of segment 1. The R9700s share segments 1 through 3 on disk. Alpha.5 can split a file between cards without duplicating its weights in VRAM. The three shards total **38,292,870,976 bytes**. Allow at least 40 GB free on a Linux filesystem that supports hard links. One Linux GPU uses the original 14/14 placement, which leaves very little Windows headroom at 16K. Use the two-GPU Linux enrollment for the full window. The planner estimates allocations and the real device limits still apply.

Stop an idle older server with `.\moenet.cmd stop` before starting the updated Windows package with the same state, bind and port. Keep the original credentials. Start the new server from the extracted Windows package.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4
~~~

From the updated Linux package, reuse the two-GPU enrollment and its original state directory. Run `./moenet verify` and `./moenet inventory` first. Confirm that both R9700s have distinct device IDs. With equal speeds and enough free memory the live planner assigns 9 and 10 layers to the R9700s. Budget about 16.59 and 18.48 decimal GB respectively at 16,384 tokens, plus allocator headroom. Use `--state DIR` if it was set at enrollment. The default MXFP4 worker cache adds `-mxfp4` to the original model directory name. If you override `--model-dir` at reconnect, pass the same separate directory for both sync and inference. For a fresh enrollment include `--profile mxfp4 --linux-devices Vulkan0,Vulkan1` on the join command.

~~~sh
# Only if the cache is missing or incomplete
./moenet --worker --profile mxfp4 --sync-only

# For a timed run with an existing cache
./moenet --worker --profile mxfp4 --allow-inference --cache-only
~~~

With `--cache-only` the two sites negotiate a dedicated TLS protocol on the same port. No manifest or model data is sent. A missing, changed or invalid cache stops the session. Run a normal sync separately if needed. The worker requires an existing enrollment and `--allow-inference`. Keep the model directories private and unchanged. Both hosts hash their local weights once before readiness and check file identity again before launch. These checks are local to one connection. Local disk reads and GPU loading still take time.

After Windows requests a trial, the worker reports the free byte count and optional local cap for each enrolled GPU. With alpha.12 on both hosts, the server searches contiguous cuts across all three cards. The resident route checks placement again when the next request arrives. The default assumes equal GPU speed. Optionally append `--layer-ms Vulkan0=1.38:1.8,Vulkan1=1.38:1.8` on Linux using your own measured milliseconds per routed layer for loaded eight-row and 16-row batches, in that order. A lone value per GPU only applies at eight rows. The server minimizes the estimated time of the slowest stage subject to memory constraints. Without Windows timings it estimates the Windows per-layer cost from the midpoint of the supplied pair. Both hosts recheck local admission. The one pre-existing TLS connection carries all WAN traffic. Both Linux workers can read disjoint spans from one cached file and use local IPC.

The generated site file shows the fallback assignment. The live assignment appears in the server log and the report's `placement.layerCounts` and `coverage`. Older binaries use the fixed layout on a regular sync connection. Cache-only needs both sites updated.

The `transfer` object records model bytes and pre-ready preparation time. `timings.routeStartupMs` includes segment launch on both hosts and the handshake. `timings.decoderReadyMs` includes `warmupMs`. `timings.inferenceMs` starts after warm-up, while `requestMs` covers planning through the result. Exclude the first `startupBatches` exchanges from throughput. Warm-up still uses the WAN. Each ordinary worker connection runs one trial. Resident mode extends this lifetime.

After the worker is ready, use a new output name. Long-output tests score facts against the source prompt. No reference is needed.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --out gpu-mxfp4-16384.json
~~~

## One file per layer

With [layer files](layer-files.md) on both sites, a split can cut between any two routed layers across the [selected GPUs](hierarchical-placement.md), and a new worker receives only the layers assigned to it. Make them on the coordinator from the four segment files. An MXFP4 set needs 51,539,466,336 bytes more. Such sessions can also use [several machines](more-machines.md). If only a worker has the files, the coordinator can [fetch them from it](fetch-models.md).

~~~powershell
.\moenet.cmd layers split --profile mxfp4 --from "$env:LOCALAPPDATA\Moenet\models\phase0\chain4-mxfp4"
~~~

Keep the segment files for sessions with alpha.12 or older. The rest of this guide describes the segment files.

## Expand the Linux cache

A standard two-card MXFP4 Linux cache holds segments 1, 2 and 3. Windows must then handle at least seven routed layers. When Windows has limited free VRAM, upgrade both sites to alpha.12 and use the existing enrollment to add segment 0. Reserve **12,786,216,512 additional bytes** on Linux plus filesystem overhead. The four shards total 51,079,087,488 bytes. Keep the same state and model directories. This is a separate operation before inference.

~~~sh
./moenet --worker --profile mxfp4 --sync-only --full-cache
~~~

This command verifies the original three files first. It resumes an incomplete segment 0 and skips a complete, verified copy. A repeat sends zero model bytes. For an empty cache, run the standard sync first. The expanded cache can store all 28 routed layers on Linux. Each GPU loads only its assigned span into VRAM. Inference never initiates a sync on a cache-only connection.

## Local networks and link formats

These options require a source build newer than the alpha.12 packages. For `bf16` or `int8`, both sites must support the format. An alpha.12 peer can still exchange `float32` frames.

Every connection counts as either local network or internet. The class only selects link settings. It never changes TLS, certificates or approval. Both sites work out the class for themselves, in this order:

1. **Peer override.** `--local-peer` and `--internet-peer` name a worker by its code, an address or a subnet. Repeat the option for several peers. On a worker, the coordinator's code is its certificate pin or the pin's first 16 characters. Use this for a machine with one network card that serves both local and remote peers.
2. **Bound address.** `--bind-internal IP` and `--bind-external IP` name the addresses of two networks. The server then listens on each of them instead of `--bind`. A connection over the internal address is local, one over the external address is internet. On a worker with one of them, the outgoing connection starts from that address. With both, the operating system's route decides.
3. **Automatic.** The link is local when both of its addresses are private and the median of five round trips is at most 5 ms.

**When the two sites differ:**

* A setting (1 or 2) on one site beats the automatic result of the other, in either direction. One site is enough to designate a peer.
* If both sites have a setting and the two disagree, the link counts as internet.
* If both are automatic, the link is local only when both find it local.

Both consoles print the class, the reason and which site decided. The run report shows the same without any address. An older release on the other side cannot answer, so only your own setting counts there.

~~~powershell
.\moenet.cmd --server --bind-internal 192.168.1.10 --bind-external 203.0.113.5 --port 18442 --profile mxfp4
.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --local-peer CODE --local-peer 192.168.1.0/24
~~~

~~~sh
./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident --local-peer SERVER_PIN
~~~

Each peer option replaces its own list in the private `--state` directory, where it survives a restart. Use `--local-peer auto` or `--internet-peer auto` to empty one. An exact code comes before an address, an address before a subnet, and a small subnet before a larger one. If equally specific aliases match opposite lists, the internet setting wins. The bound addresses are not saved. A container sees its own addresses, so name those.

**Formats.** `--wan-format` applies to internet links and `--lan-format` to local ones. Set defaults with `--server` or choose per request with `run`. A new format needs no reload. The `iq2` profile defaults to `float32`. You can override it if the worker supports the requested format.

| Format | Bytes per batch row, there / back with `--return head` | Values |
|---|---:|---|
| `float32` (default on local links) | 36,864 / 12,288 | Exact |
| `bf16` | 18,432 / 6,144 | Rounded to 16 bits |
| `int8` (default on internet links) | 10,368 / 3,456 | Rounded to 8 bits, with one float32 scale per 32 values |

Replies use the format of their request. The worker lists the formats it can read when it connects. An older worker always gets `float32`, and a request for another format is refused. **`bf16` and `int8` change the arithmetic.** Output hashes then differ from a `float32` run, and a later token can differ too. A `--reference` comparison checks tokens only and leaves `localParity` as `null`. Use `--wan-format float32` where hashes must match an exact run.

We compared `int8` with `float32` on 840 public questions with four answers each. 90.74% of the answers were correct with `int8` and 90.57% with `float32`, a difference of +0.18 points (95% interval -0.48 to +0.83). The rounding was simulated in an unsplit model, with short questions of one turn. Long documents and several turns are not covered yet.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --wan-format int8 --lan-format float32 --out int8.json
~~~

## Resident inference

Upgrade both hosts to alpha.12. Reuse the two-card enrollment and its MXFP4 cache. Use the original state and model directory options if needed. Start the worker once from Linux.

~~~sh
./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident 2>resident-linux.log
~~~

For shader diagnostics on Linux, prefix the worker command with `MOENET_GPU_SHADERS=1`. Use a fresh log path for each connection. The [shader guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/late-shaders.md) describes the pipeline records. The packaged Windows Vulkan library does not emit shader events. Normal GPU timings remain available on both platforms.

On newer source builds, `MOENET_ROW_GRAPHS=0` turns off [prepared graphs per row count](late-shaders.md#prepared-graphs-per-row-count) for a comparison. The alpha.12 binaries predate this option.

`MOENET_COORDINATOR_ROWS=64`, `128` or `256` is an experiment on newer source builds for Nano. The coordinator then computes that many prompt rows together in its first and last blocks and in the draft model. The workers still get frames of 16 rows. It needs `--rows 16` and a pipeline depth that covers one such batch, such as `--pipeline 16` for 256 rows. Output tokens and hashes can differ slightly from 16 rows. The Windows CUDA path reserves extra workspace for prompt batching and retains 16-row target arithmetic. Flash accepts the option only on a source-built Windows CUDA coordinator. See [local prompt batches](cuda-coordinator.md#local-prompt-batches).

Run the following commands from Windows. Wait for `ready` before the first request. Check `list` after each submission and wait for `resident` with an incremented `requests` counter before issuing the next command.

~~~powershell
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --pipeline 8 --draft adaptive --out first.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --out second.json
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

The first run selects the placement and context, loads all cards and primes the kernels. The session reserves the existing context's spare positions up to a 4,096-token output limit. Prompt length, batch width, pipeline depth, rollback window and warm-up policy stay fixed while resident. Policies within the seven-slot window can change between requests. Each placement is fixed for one complete prompt and generation. The decoder clears attention, recurrent and draft state for every request. Each GPU starts the real prompt at position zero. The second run repeats the full prompt. Both sites retain their loaded models unless the planner triggers a reload. A compatible run inherits the initial batching and warm-up settings. Specify the draft policy on each request. Adaptive estimates start fresh for each prompt. The worker releases VRAM on explicit release, a failed route, disconnect or five minutes of inactivity between requests. One session owns the coordinator while resident.

To compare 8 and 16 rows, use a separate resident connection for each width. Release the first connection and restart the Linux worker. Specify the same `--pipeline 8` and either `--rows 8` or `--rows 16` on each Windows run. Check `prefillRows` in both reports. At 16,384 prompt tokens the two widths produce 2,048 and 1,024 prompt batches respectively.

These examples use `--extended-handover` on Windows with an output limit above 16. It requests a field list, briefing and radio readback for each of the same 48 stations. It removes routine filler to preserve the requested token count. Use the same option for the primer and measurement in both sessions. Reports identify the variant and include the prompt digest. Always check `generatedTokens` and `stop`. The model can end early, and a capped extended answer can leave some stations uncovered.

With alpha.12 resident peers the next request triggers new free-memory probes on both hosts. The coordinator considers the verified cache, per-card limits and loaded weights. A stable placement keeps the native processes and uses no new warm-up. A move drains the route, frees both GPU pools, measures actual free bytes again, reloads a valid split and warms the fresh contexts on the same connection. It cannot move a running generation. Inspect the report's `rebalance`, `placement.layerCounts`, `residency.reused` and `timings.startupBatches` fields. An incompatible or older peer retains its original placement.

Since alpha.8, a balance-only reload must reduce the estimated cost of the slowest movable stage. With equal speeds, a warm 4/12/12 split stays in place if only 5/11/12 fits as an alternative. A move to 6/11/11 lowers the maximum from 12 layers to 11. If Windows is fixed, the planner compares the Linux stages. Pressure and changes to operator limits can still trigger a reload. The alpha.7 coordinator could reload for a tighter spread on a tied maximum.

To verify reuse, check that the second report has `residency.reused` set to true, the same decoder PID and layer counts, `rebalance.reload` set to false and zero startup batches, route startup, decoder startup and warm-up time. The two Linux worker PIDs should each appear once per connection in the worker startup log. A model cache hit alone cannot establish GPU residency. The 4,096-token limit allows an earlier natural end of generation.

For updated registered peers, warm-up is enabled by default. The coordinator and workers use cleared cache storage and synthetic positions near the requested prompt length to exercise long-context attention and every MTP commit width. No answer or real prompt state transfers into the measured request. Use `--no-warm-up` on the first run for a cold session. Manual long-output trials require matching output caps and warm-up settings on both sites.

The default 16-token task remains unchanged. Use `--output-tokens` from 2 through 4,096 within the context limit. Above 16 tokens the public fixture asks for a detailed handover covering all 48 stations, with padding adjusted to preserve the requested prompt length. Generation honors end-of-generation tokens. A token cap may cut off a sentence. The `quality` section checks the recovery words, station names, times, passenger and bay counts, ordering and repetition. Field accuracy counts only extracted values. Missing or unrecognized facts remain unknown. Inspect the generated text for paraphrases and context. The historical 16-token reference uses a different prompt.

Reports give prompt throughput, throughput after the first token and a sustained decode rate over complete sweeps after at least 32 generated tokens. The latter excludes the first sweeps, whose costs are still included in the overall rate. See `steps` for proposal, acceptance, draft, target and commit timing. `residency.reused` marks a warm route. Its startup times and warm-up batch count are zero.

## Native GPU workers

The alpha.12 Linux package includes HIP for AMD GPUs. The Windows package includes CUDA for NVIDIA GPUs. Check that `--backend` appears in the local help. Vulkan remains the default. Each site chooses its own workers, so a native site can connect to a Vulkan site running alpha.11 with the public `mxfp4` profile. Alpha.11 itself has no `--backend` option.

A native worker runs the routed layers and, with `--tail` on the last worker, blocks 38 and 39. The decoder, the rest of the spine and the MTP head stay on Vulkan. Use the same explicit `--profile mxfp4` or `--profile mxfp4-q8` on both sites. IQ2 requires Vulkan.

The Linux kernel self-tests passed on an R9700 with HIP and an RTX 4090 with CUDA. On Windows, the RTX 5090 passed both sizes of the standalone CUDA tests with int8 and hardware NVFP4. A live Windows CUDA session with Linux HIP workers remains unverified. Follow the [Windows checks](native-windows.md) before connecting. See the [support table](native-backends.md#support-table) for tested and compile-only targets.

| Option | Values | Default |
|---|---|---|
| `--backend` | `vulkan`, `native`, or a list such as `Vulkan0=native,Vulkan1=vulkan` | `vulkan` |
| `--experts` | `int8`, `nvfp4`, or a list per GPU. Needs a native worker | `int8` |

`--coordinator-device` and `--worker-devices` are other names for `--windows-device` and `--linux-devices`, which stand for the two roles and not for an operating system.

`--server`, `--join` and `--worker` accept `--backend` and `--experts`. They apply to one start and are not saved. A manual site file can contain the same strings as `"backend"` and `"experts"`.

* `int8` widens the 4-bit expert weights to 8-bit integers inside the GPU. The inputs of every product have 8 bits.
* `nvfp4` requires an RTX 50 GPU and a CUDA build targeting `sm_120a`. Look for `fp4` under the selected card's native paths in `inventory`. The worker converts the MXFP4 weights when it loads them. No weight changes its value. One of the 28,672 expert matrices cannot be converted exactly and stays on int8. **The expert inputs are rounded to 4 bits instead of 8, which costs accuracy.** In our simulation the answers moved measurably further from the original model than with int8, most of all when more layers used NVFP4. The hardware self-test checks kernel arithmetic. Model quality with NVFP4 on the 5090 still needs evaluation. Leave out `--experts nvfp4` to stay on int8.

### What each side needs

| Site | In addition to the Vulkan driver | Check |
|---|---|---|
| Linux, R9700 | ROCm 10.1 runtime. The worker account needs access to `/dev/kfd` and the render nodes | `./moenet inventory` |
| Linux, MI50 or another Vega 20 card | The same. Native workers only, and not tested on a real card yet: see [AMD MI50](mi50.md) | `./moenet inventory` |
| Linux, Arc Pro B70, or Arc Pro B50 beside a second card | Intel's SYCL runtime, Level Zero loader and driver. See [the installation](native-sycl.md#installation-on-ubuntu-2404) | `./moenet inventory` |
| Windows, RTX 5090 | NVIDIA driver 580 or newer. No CUDA toolkit | `.\moenet.cmd inventory` |
| Linux, any NVIDIA card from Ampere to Blackwell, for example RTX 5080 or RTX 4090 | NVIDIA driver 580 or newer with its Vulkan and CUDA libraries. No CUDA toolkit. Native workers only. **No RTX 5080 has run this yet** | `./moenet inventory` |
| Mac with Apple Silicon | macOS 14 or newer and a local build. Worker only. **Never run on a Mac yet**: see [a worker on a Mac](macos-worker.md) | `node tools/gpu-cli.mjs inventory` |
| Windows worker with such an NVIDIA card | The same driver. Not tested on Windows yet: see [a worker on Windows](#a-worker-on-windows) | `.\moenet.cmd inventory` |

On Ubuntu 24.04 the runtime package is enough, about 300 MB to download. The commands follow [AMD's installation guide](https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html), which also covers other distributions and the kernel driver.

~~~sh
sudo mkdir -p /etc/apt/keyrings
wget -qO- https://stable.repo.amd.com/rocm/gpg/packages.gpg | gpg --dearmor | sudo tee /etc/apt/keyrings/amdrocm.gpg >/dev/null
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] https://stable.repo.amd.com/rocm/core/packages/ubuntu2404 stable main" | sudo tee /etc/apt/sources.list.d/amdrocm-stable.list
sudo apt update && sudo apt install amdrocm-runtime10.1
sudo usermod -a -G render,video "$LOGNAME"   # then log in again
~~~

`inventory` now has a `native` object. Every GPU that should run a native worker must appear there with the same PCI address (`deviceId`) as in the Vulkan list. Moenet matches cards by that address, because the two drivers may number them differently.

### Which GPUs work

There is no list of allowed cards. A native worker accepts any discrete GPU for which its library reports kernels at the same PCI address, laptop models included, if the layers fit in the free memory. Integrated GPUs are refused, because they share the computer's memory and the reported free memory doesn't say whether the layers fit. The same rule applies to the Vulkan worker and to the coordinator's decoder. Vulkan is the fallback for cards without a native library.

A card, driver and library that have not run complete sessions with this release are checked first:

* **When.** Once, before the site connects. With `--auto-gpus` a card that is new between requests is left out with a message, because the test takes too long for that. Stop the worker and start it again to test the card.
* **What.** `moenet-native-check` compares the kernels with the CPU reference on generated models, first a small one and then one at full size. The small model finds most errors in seconds, but only the full size runs every part of the kernels, so only that counts. Then the time per layer is measured.
* **How long.** The processor's speed decides, because the CPU reference does most of the work. With an RTX 4090 and an EPYC 7532 the full size took 41 seconds with 16 threads, 87 with 6 and 241 with 2. It stops after 30 minutes. It used 1.1 GB of GPU memory and 0.7 GB of system memory.
* **Result.** A pass is kept in `self-test.local.json` in the private state folder. Another PCI slot, driver, library or worker file repeats the test. After a failure the card is not used and the message names the failed check.

A card that runs the Vulkan worker or the decoder has a shorter test. One model block runs on the card and in the CPU reference with the same made-up inputs, in batches of 8, 4, 3 and 1 rows with one rollback. After transfer, the launcher verifies the first assigned model file against its pinned size and SHA-256 before running the test. Each process has a five-minute timeout. A nonfinite result or a row with relative error over 5% fails the test. This check catches large errors and leaves room for rounding differences. The profile `iq2` has no CPU reference. With it only the RTX 5090 and the R9700 are accepted, which ran complete sessions.

The local list and the run report say `self-tested here` or `known card`. The self-test compares arithmetic. It doesn't show how fast or stable long sessions are.

### Which system can do what

Coordinator and worker are roles. Each runs on Windows or Linux, x64. The options `--windows-device` and `--linux-devices`, the site names `windows` and `linux` and the certificate names are older words for the two roles and stay in the protocol.

| Part | Linux | Windows |
|---|---|---|
| Coordinator with the Vulkan decoder | ran complete sessions on an R9700, with Vulkan and with native workers on other cards | ran complete sessions |
| CUDA decoder (`MOENET_COORDINATOR=cuda`) | missing | yes |
| Vulkan worker | ran complete sessions | ran complete sessions beside the coordinator |
| CUDA library | yes | yes |
| HIP library | yes | missing, there is no build script |
| SYCL library | yes | [build script](../runtime/backend/sycl/build.ps1) never run |
| Automatic discovery (`--auto-gpus`) | yes | missing |
| PCI ID of AMD and Intel cards | yes | not read, so such a card counts as unknown and is tested and timed |

A Linux coordinator uses the same commands with `./moenet`. Model files go to `~/.local/share/moenet/models/phase0`, or name them with `--model-dir` and `--head`. The local pipe is a Unix socket in the temporary folder, which only the same user can use. `fetch-mtp.ps1` needs PowerShell 7. The URL and hash in it also work with `curl` and `sha256sum`.

### A 16 GB card

An RTX 4090 with the rest of its memory occupied stood in for a 16 GB card. With 15,800 MiB free and 32,768 positions it ran 7 or 8 consecutive layers, and 9 were refused before loading. With 14,600 MiB free, as beside a desktop, it ran 7 and refused 8. The estimate for 7 layers is about 12.9 GiB, or 13.2 GiB with the tail. The planner uses the memory that is free when a session starts, so close other GPU programs first. With the four segment files one worker card has to hold 14 layers, so a 16 GB card needs a second one beside it. With [layer files](layer-files.md) it can hold as few as fit, but the coordinator's GPUs must have room for the rest: one 32 GB coordinator cannot hold 20 layers.

### A worker on Windows

The commands of a worker are the same on Windows, with `.\moenet.cmd` instead of `./moenet`: `--join`, then `--worker`. State goes to `%LOCALAPPDATA%\Moenet\trial`. The option `--linux-devices` and the certificate names keep the word linux, which means the worker role. The worker dials out, so it needs no open port. Choose a model directory whose path has only ASCII characters, and turn off automatic sleep in the Windows power settings, or the PC can fall asleep while the worker waits. **No worker has run on a Windows PC yet.** Registration, approval and an interrupted and resumed model download passed with Node.js for Windows under Wine.

~~~powershell
.\moenet.cmd inventory
.\moenet.cmd --join HOST --pin SHA256 --profile mxfp4 --sync-only
.\moenet.cmd --worker --profile mxfp4 --backend native --allow-inference --cache-only --resident
~~~

### Model files

Native and Vulkan workers share the same MXFP4 files. An existing MXFP4 installation needs no new download, except the tail if `--tail` was never synced. The source is the public [ggml-org repository](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b) at the pinned commit.

| Profile `mxfp4` | Bytes | SHA-256 | Where it comes from | Needed on |
|---|---:|---|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` | 53,382,640,032 | `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347` | `tools/download_gguf.py --profile mxfp4` | Windows, only to make the split |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` | 3,530,462,432 | `36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19` | `runtime/wan/fetch-mtp.ps1` | Windows |
| `spine.gguf` | 2,380,282,368 | `93a5c54f4546a8dd092882c05869154ff1e02d10a07733ca4f21ffbdb36c29d7` | `runtime/wan/split.mjs` | Windows |
| `segment-0.gguf` (blocks 3–11) | 12,786,216,512 | `099c5ebe37a9da4fc2182fcb7e7ed3ad4098c74391c0a63ca4b4d48f25717aee` | the same split | Windows. Linux only with `--full-cache` |
| `segment-1.gguf` (blocks 12–19) | 12,720,437,568 | `df2ac36d0f3490da55060b4eec66fba41c4b9eeb1c987ae6741f18c633b9d85b` | the same split | Windows and Linux |
| `segment-2.gguf` (blocks 20–28) | 12,786,216,704 | `698a3c4ce6cfc359217ffc240c5dd14f84e473e6ef2c488d34476d085fd93297` | the same split | Linux, and the Windows server that sends it |
| `segment-3.gguf` (blocks 29–37) | 12,786,216,704 | `0e9ed7aab5f27b9abf946eb3f45c0a5e6926cc411fc80bc1b6c79e33d433c6b1` | the same split | Linux, and the Windows server that sends it |
| `nano-tail-mxfp4.gguf` (blocks 38–39) | 311,211,040 | `21b9701a6f192adab905e1afa35bfaee3425bd27e379cb85737dcd9b5519a914` | made by the server | Linux, only for `--tail` |

[Native MXFP4 experts](#native-mxfp4-experts) has the download and split commands for Windows. Linux downloads nothing from Hugging Face: `--sync-only` fetches segments 1–3 from the Windows server, and `--sync-only --tail` the tail. Both sides check every hash. With enough free memory the RTX 5090 runs the first 9 of the 28 routed layers and the two R9700s run 9 and 10.

#### Calibrated profile `mxfp4-q8`

A third profile has the same experts. Outside the experts, its Q8_0 tensors were not simply rounded but solved against calibration text, and `token_embd` stays in BF16. It works with Vulkan and native workers. **These files are not published yet.** The defaults do not change.

| Profile `mxfp4-q8` | Bytes | SHA-256 | Needed on |
|---|---:|---|---|
| Complete model, not needed for a session | 54,137,614,752 | `6abdca52ee5db052907890cdff35285d7d67b234e27f82c216920b3c2710403b` | |
| `mtp.gguf` | 4,285,437,152 | `839d3fdb0ddebfb1094908ea9d03aaaddeb1e7343b9027da227b0b0b423211e2` | Windows |
| `spine.gguf` | 3,135,257,088 | `1f5b1087a38a7139bd85948dc1ac61262482dc343913855effdb3635eb94f7bc` | Windows |
| `segment-0.gguf` | 12,786,216,512 | `485210d53cf21062fd256421896885d0f191f7172bea26a400b37b3336dac5fe` | Windows. Linux only with `--full-cache` |
| `segment-1.gguf` | 12,720,437,568 | `ddb1db59ee93024c1ce9d3a0503266edccbf4829c52b518abdbda61ab1bcba95` | Windows and Linux |
| `segment-2.gguf` | 12,786,216,704 | `c6a8c7cfc25bb8609b9bb3b08ac3accfbf5a4c7c52873d85dce31ef932d1732b` | Linux, and the Windows server that sends it |
| `segment-3.gguf` | 12,786,216,704 | `e2d96c124a79c49ecfdf0b9264854d72667b9bfcb39ac0ded345d28ca7a47e05` | Linux, and the Windows server that sends it |
| `nano-tail-mxfp4-q8.gguf` | 311,211,040 | `00fe06c58eaaeca3e920ec14a8cf3eece4e0441a975e1a66e8b7b196e186bafb` | Linux, only for `--tail`. The server makes it if it is missing |

These files are already split. Put all of them with `manifest.json` and `MISTRAL-LICENSE.md` into `%LOCALAPPDATA%\Moenet\models\phase0\chain4-mxfp4-q8` on Windows, or name another folder with `--model-dir`. The head is read from the same folder unless `--head` is given.

* Use `--profile mxfp4-q8` in **every** command on both sites, for syncing too. A different profile on the other site is refused, and so are files of another profile.
* An existing enrollment stays valid. Linux needs its own sync of 38,292,870,976 bytes into its own folder, `chain4-mxfp4-q8` in the state directory by default, plus the tail.
* The RTX 5090 needs 1,509,949,440 bytes more than with `mxfp4`, because the target and the head each hold `token_embd` in BF16. At 16,384 prompt tokens with 9 routed layers and head returns the planner estimates 24.1 instead of 22.6 GB. With less free memory it moves layers to Linux.
* A saved reference or report belongs to one profile. Do not compare hashes between profiles.

### Start a native session

For the alpha.12 trial, use the [matching packages](https://github.com/dsamford/moenet/releases/tag/v0.1.0-alpha.12), the public `mxfp4` model and the existing two-card [enrollment](#3-register-the-linux-host). Keep the enrollment account, state, cache paths and VRAM limits. Repeat any custom `--state DIR` on server, worker and control commands, including `list` and `run`. Keep custom `--model-dir DIR` and `--head FILE` settings on the host that uses them.

#### Windows coordinator

If the alpha.12 server is already running with native int8, go straight to the Linux steps. When upgrading, stop the old server **once idle**. From the new Windows package, start the coordinator with its usual bind address and port. Keep the terminal open.

~~~powershell
.\moenet.cmd verify
.\moenet.cmd inventory
.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --backend native --experts int8
~~~

Check for `native cuda worker`, `path matrix` and `int8 expert inputs` on the RTX 5090. Run control commands from a second PowerShell in this package directory.

#### Linux operator with two R9700s

Use the same worker account and enrollment. After the previous worker exits, download into a fresh folder and verify the archive before extraction.

~~~sh
base=https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.12
name=moenet-v0.1.0-alpha.12-linux-x64
curl -fLO "$base/$name.tar.gz" && curl -fLO "$base/SHA256SUMS" &&
  awk -v file="$name.tar.gz" '$2 == file {print}' SHA256SUMS | sha256sum --check - &&
  tar -xzf "$name.tar.gz" && cd "$name" &&
  ./moenet verify && ./moenet inventory
~~~

Continue only if verification succeeded and both R9700s appear under Vulkan and HIP with matching PCI addresses, distinct cards and the `matrix` path. Check [runtime requirements](#what-each-side-needs) if a card is missing. One Linux supervisor runs both native workers.

**Skip all sync commands for a complete cache.** For a missing or incomplete cache, run only the applicable steps before starting the resident worker.

| Files needed | Separate Linux command |
|---|---|
| Public MXFP4 segments 1–3 and manifest | `./moenet --worker --profile mxfp4 --sync-only` |
| Segment 0 for [expanded placement](#expand-the-linux-cache), only if needed | `./moenet --worker --profile mxfp4 --sync-only --full-cache` |
| Tail for head returns | `./moenet --worker --profile mxfp4 --sync-only --tail` |

Start one inference connection and leave it open across all requests. Keep both cards free. The worker checks the local cache and transfers zero model bytes.

~~~sh
log="alpha12-hip-$(date +%s).log"
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker \
  --profile mxfp4 --backend native --experts int8 \
  --allow-inference --cache-only --resident --tail 2>"$log"
~~~

Tell the Windows operator when both cards print `native hip worker`, `path matrix` and `int8 expert inputs`. Save the Linux timing log for the [two-site timing analysis](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-telemetry.md). Review it for local details before sharing.

### Compare fixed three with adaptive

Windows controls the draft policy. Use `--draft fixed-3` to test up to three proposals in the same seven-slot rollback window as `--draft adaptive`. The legacy `--draft fixed` reserves only three slots and would require a separate connection. Both policies verify the proposed tokens with the target. Keep head returns, 16 prompt rows and pipeline depth 12 throughout.

Run `.\moenet.cmd list` and find the enrolled two-card worker ID. Wait for `status` to become `ready`. Confirm `allowInference`, `cacheOnly`, `resident` and `tail` are true, `limits.drafts` equals 7 and `transfer.transferredBytes` equals 0. Expect one server CUDA entry and two worker HIP entries under their respective `gpuWorkers` lists.

Run the commands below **one at a time**. Replace `CODE` with that ID and use fresh output names. Each `run` only submits a job. Before continuing, wait for `list` to show `resident` with an incremented `requests` count and the expected report in `last`. The idle session expires after five minutes. The first request loads and primes the route. Discard its timing. The next four requests give a pair in each order to check drift.

~~~powershell
$trial = @('--tokens','16384','--extended-handover','--rows','16','--pipeline','12','--return','head','--warm-up')
.\moenet.cmd run CODE @trial --output-tokens 256 --draft fixed-3 --out prime.json
.\moenet.cmd list

.\moenet.cmd run CODE @trial --output-tokens 4096 --draft fixed-3 --out fixed-a.json
.\moenet.cmd list
.\moenet.cmd run CODE @trial --output-tokens 4096 --draft adaptive --out adaptive-a.json
.\moenet.cmd list
.\moenet.cmd run CODE @trial --output-tokens 4096 --draft adaptive --out adaptive-b.json
.\moenet.cmd list
.\moenet.cmd run CODE @trial --output-tokens 4096 --draft fixed-3 --out fixed-b.json
.\moenet.cmd list
~~~

After the last completed report, release the connection and rescore the four extended handovers with the packaged Node executable.

~~~powershell
.\moenet.cmd release CODE
.\bin\node.exe tools\gpu-quality.mjs fixed-a.json adaptive-a.json adaptive-b.json fixed-b.json
~~~

* Confirm `draftPolicy` is `fixed-3` with `rollbackWindow: 7` or `wan-v1` with `maxDraft: 7`. Keep only warm measurements with `residency.reused` true, the same decoder PID, zero startup batches and zero warm-up time. Require the same model, head and prompt hashes, `workers`, `placement.layerCounts`, `returnMode` and coverage of all 28 routed layers. If placement changes or a worker reloads, prime the stable route again and repeat the series with new filenames.
* Compare `rates.decodeTokensPerSecond`, `rates.sustained.tokensPerSecond`, `rates.acceptedFraction`, `decodeSweeps` and `draftHistogram`. Record `generatedTokens` and `stop`. The 4,096-token cap permits an earlier natural end. Report shortened outputs separately.
* The quality command exits 1 on a failed gate. Report instruction compliance, prompt copying, contradictions and repetition alongside recovery words, fully correct stations and actual readbacks. Inspect the text for missing facts and truncation. The return-mode comparison tool is for the separate marginal/history trial.

### Optional NVFP4 run

After the int8 comparison, stop the idle Windows server with `.\moenet.cmd stop`. Restart it with `--experts nvfp4` and reconnect the Linux worker using the same HIP command. Prime a fresh session before measuring.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4 --backend native --experts nvfp4
~~~

The updated coordinator's `workers` list identifies each GPU and its backend. Native entries also record kernel `path`, `experts`, GPU architecture, driver version and the SHA-256 of the worker and its library. A Linux site running alpha.11 is listed as `unreported`. Compare output hashes only between sessions with the same workers. Different kernels round differently, so a later token can differ.

### Back to Vulkan

Start the site again without `--backend` or `--experts`. The enrollment, model files and caches stay the same. Alpha.11 can reuse the public `mxfp4` cache.

A native worker never falls back to Vulkan by itself. A missing library, card or kernel path stops the site with a message.

| Message | What to do |
|---|---|
| `hip: library missing, or its GPU runtime is not installed` | Install the ROCm runtime as above |
| `hip: no supported device` | Check that this account may open `/dev/kfd` and the render nodes of **all** AMD cards, and that the card is in the support table. In rootless Podman see [the MI50 guide](mi50.md#isolate-the-card-and-check-the-build) |
| `visible to Vulkan but not to a native backend` | The card is missing from the native list. The message gives the reason per backend |
| `Blackwell GPU with FP4` | This GPU cannot run NVFP4. Use `--experts int8` |
| `mismatch` for a native file | Extract the release again |

## Operations

* Use `.\moenet.cmd revoke CODE` to close a worker's connection and block its certificate. Previously downloaded files remain on the worker. Use `.\moenet.cmd stop` to stop the server.
* Private state defaults to `%LOCALAPPDATA%\Moenet\trial` on Windows and `~/.local/share/moenet/trial` on Linux. Set `--state DIR` consistently on every command if overriding it. Protect the entire directory, including the server's retained CA signing key and local control token. Never send this folder or include it in an archive.
* The coordinator keeps a generated configuration for each worker under `workers/CODE.local.json`. The Linux config is `site.local.json` in its private state. Use `describe --config FILE --tokens 16384` for a preview or `check --config FILE --tokens 16384` for local GPU, artifact and credential checks.
* The server remembers approvals across restarts with the same state. Use the same model and device arguments on restart. To change identity, device count or hostname, revoke the old registration and join with fresh worker state. Reuse the old files with `--model-dir`. Certificates last up to 30 days. For a new server identity or certificate rotation use a fresh server state directory, distribute its new pin and enroll each worker again.
* Use `setup --help` for the optional offline certificate exchange and original Windows-to-Linux connection direction. That mode is independent of the registration server. The [manual deployment guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-sites.md) describes its settings.
