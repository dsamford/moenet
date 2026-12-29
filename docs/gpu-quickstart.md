# Moenet two-site GPU trial

One TCP port connects a Windows RTX 5090 coordinator to one Linux host with one or two Radeon AI PRO R9700 GPUs. The worker initiates both enrollment and its subsequent authenticated connection. Approval authorizes the worker to download the Linux layers. GPU execution requires a separate opt-in and a local run command.

**Upgrading a two-GPU worker to MXFP4?** Extract alpha.9 on both sites. Keep the existing enrollment and go to [Native MXFP4 experts](#native-mxfp4-experts). Sections 2–4 below use IQ2, the default profile.

## 1. Extract the matching packages

Use the Windows x64 ZIP on Windows and the Linux x64 tar.gz on Linux. Compare the downloaded archive's SHA-256 with the release's `SHA256SUMS` before extracting. Run the commands below from the extracted directories. No compiler, separate Node installation or npm install is needed.

| Host | Prerequisites | Check files and identify GPUs |
|---|---|---|
| Windows x64 | Current Visual C++ x64 runtime with OpenMP and a working NVIDIA Vulkan driver | `.\moenet.cmd verify` then `.\moenet.cmd inventory` |
| Linux x86-64 | Ubuntu 24.04 or compatible, glibc 2.38+, GLIBCXX_3.4.32, libgomp, libvulkan.so.1 and an AMD Vulkan driver | `./moenet verify` then `./moenet inventory` |

Use x86-64 CPUs with AVX2, FMA, F16C and BMI2. Both packages include the same registration service. Running the service on Linux also needs the system OpenSSL 3 or 4 CLI. The Windows package includes OpenSSL. Only Windows hosts the strict decoder for this trial. Both sites use host buffers for IPC and TLS. Both operators see intermediate activations. Use trusted machines and public trial inputs.

## 2. Start the coordinator once

Current Windows builds prefer dedicated VRAM for the decoder and local GPU worker. The server writes timing diagnostics to standard error. No extra launcher is needed. To keep your own Vulkan settings, set `$env:MOENET_GPU_VRAM='0'` before starting the server. To turn off timing separately, set `$env:MOENET_GPU_TIMING='0'` before startup. Alpha.4 includes these defaults and the checkpoint JSON fix.

If the registration server is already running, skip straight to `list`. The registration default is **TCP 18442**. For an internet trial forward just that TCP port to the Windows machine's LAN address. Prefer a private route or restrict the port to the expected peer. No inbound port is needed on Linux. Moenet does not modify the router or firewall.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442
~~~

The process runs in the foreground. In a second PowerShell window, use `.\moenet.cmd list` for the server certificate pin and `.\moenet.cmd watch` for a live view of pending requests and registered workers. Without `--bind`, the listener stays on loopback. A specific local IP can also be used. The worker uses the externally reachable port when forwarding maps two different ports.

The server uses the original split under `%LOCALAPPDATA%\Moenet\models\phase0\chain4` and the matching `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` under `%LOCALAPPDATA%\Moenet\models`. Override those paths with `--model-dir DIR --head FILE`. Set `--windows-device VulkanN` if the 5090 is not Vulkan0.

Only the server needs the original V4 split. Keep `manifest.json`, `MISTRAL-LICENSE.md`, `spine.gguf` and `segment-0.gguf` through `segment-3.gguf` together. If the split is missing, follow the [V4 preparation instructions](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/chain.md#reproduction). The included splitter runs with `.\bin\node.exe runtime/wan/split.mjs --model FULL.gguf --dir NEW_DIR --workers 4 --count 28 --chain`. Here four is the number of files. The trial runs only one process per participating GPU plus the coordinator.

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

`--sync-only` exits after transfer. Without that flag the worker remains connected with GPU execution disabled unless `--allow-inference` is present. Enrollment and syncing require no idle GPU. Review the [model terms](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/00-nano.md) before approving transfers. The public packages contain no model files.

## 4. Run one explicit trial when both sites are ready

On Linux, reconnect after syncing. If a previous idle connection is still open, stop that worker with Ctrl+C first.

~~~sh
./moenet --worker --allow-inference
~~~

On Windows, wait for `ready` with `allowInference` set to true, then choose one worker site. Each invocation covers all 28 routed layers. Start small and use a new report filename every time.

~~~powershell
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --reference results/native-stage-16384.json --out gpu-16384.json
~~~

The control command schedules one trial. Use `list` to see its last status, then inspect the saved report for the outcome. By default the session closes at completion. Reconnect before the next trial or use resident mode below. Either site can abort by stopping its process. Only one trial runs on the coordinator at a time.

The 16,384-token reference covers the original native CPU route. One two-site RTX 5090 and R9700 trial matched all 256 checkpoint choices and 16 generated tokens. Its FP32 logit hashes differed, so the report recorded `localParity: false`. Full-window GPU inference remains unverified. No matching million-token CPU reference ships with this release. See the [memory estimates and stage gates](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/gpu-sites.md#target-and-acceptance) before attempting a larger stage.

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

Windows `run` and direct `execute` default to **five in-flight prefill batches** of up to eight rows. Use `--pipeline 1` for a serial comparison or `--pipeline N` for depths 1 through 16. `--rows 16` sends 16 rows per batch. Both also accept `auto`. Registered peers negotiate their maximums. A worker running alpha.8 or earlier limits the request to eight rows and depth eight. Direct site files require matching row counts and matching depths above eight. At contexts above 524,288 positions, `--rows auto` chooses eight and an explicit 16 is rejected. Generation and verification remain sequential. Both commands warm up automatically before the prompt. Use `--no-warm-up` for a cold start. Explicit `--warm-up` still works. Compare hashes only for the same model, assignment, driver, kernels and batch shape. The report records the confirmed row count, pipeline depth and warm-up. Use alpha.9 at both sites for 16 rows.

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

From the updated Linux package, reuse the two-GPU enrollment and its original state directory. Run `./moenet verify` and `./moenet inventory` first. Confirm that both R9700s have distinct device IDs. With equal speeds and enough free memory the live planner assigns 9 and 10 layers to the R9700s. Budget about 16.56 and 18.45 decimal GB respectively at 16,384 tokens, plus allocator headroom. Use `--state DIR` if it was set at enrollment. The default MXFP4 worker cache adds `-mxfp4` to the original model directory name. If you override `--model-dir` at reconnect, pass the same separate directory for both sync and inference. For a fresh enrollment include `--profile mxfp4 --linux-devices Vulkan0,Vulkan1` on the join command.

~~~sh
# Only if the cache is missing or incomplete
./moenet --worker --profile mxfp4 --sync-only

# For a timed run with an existing cache
./moenet --worker --profile mxfp4 --allow-inference --cache-only
~~~

With `--cache-only` the two sites negotiate a dedicated TLS protocol on the same port. No manifest or model data is sent. A missing, changed or invalid cache stops the session. Run a normal sync separately if needed. The worker requires an existing enrollment and `--allow-inference`. Keep the model directories private and unchanged. Both hosts hash their local weights once before readiness and check file identity again before launch. These checks are local to one connection. Local disk reads and GPU loading still take time.

After Windows requests a trial, the worker reports the free byte count and optional local cap for each enrolled GPU. With alpha.9 on both hosts the server searches contiguous cuts across all three cards. The resident route checks placement again when the next request arrives. The default assumes equal GPU speed. Optionally append `--layer-ms Vulkan0=1.38,Vulkan1=1.38` on Linux using your own measured milliseconds per routed layer for loaded eight-row batches. The server minimizes the estimated time of the slowest stage subject to memory constraints. Without Windows timings it estimates the Windows per-layer cost from the midpoint of the supplied pair. Both hosts recheck local admission. The one pre-existing TLS connection carries all WAN traffic. Both Linux workers can read disjoint spans from one cached file and use local IPC.

The generated site file shows the fallback assignment. The live assignment appears in the server log and the report's `placement.layerCounts` and `coverage`. Older binaries use the fixed layout on a regular sync connection. Cache-only needs both sites updated.

The `transfer` object records model bytes and pre-ready preparation time. `timings.routeStartupMs` includes segment launch on both hosts and the handshake. `timings.decoderReadyMs` includes `warmupMs`. `timings.inferenceMs` starts after warm-up, while `requestMs` covers planning through the result. Exclude the first `startupBatches` exchanges from throughput. Warm-up still uses the WAN. Each ordinary worker connection runs one trial. Resident mode extends this lifetime.

After the worker is ready, use a new output name. Long-output tests score facts against the source prompt. No reference is needed.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --out gpu-mxfp4-16384.json
~~~

## Expand the Linux cache

A standard two-card MXFP4 Linux cache holds segments 1, 2 and 3. Windows must then handle at least seven routed layers. When Windows has limited free VRAM, upgrade both sites to alpha.9 and use the existing enrollment to add segment 0. Reserve **12,786,216,512 additional bytes** on Linux plus filesystem overhead. The four shards total 51,079,087,488 bytes. Keep the same state and model directories. This is a separate operation before inference.

~~~sh
./moenet --worker --profile mxfp4 --sync-only --full-cache
~~~

This command verifies the original three files first. It resumes an incomplete segment 0 and skips a complete, verified copy. A repeat sends zero model bytes. For an empty cache, run the standard sync first. The expanded cache can store all 28 routed layers on Linux. Each GPU loads only its assigned span into VRAM. Inference never initiates a sync on a cache-only connection.

## Resident inference

Upgrade both hosts to alpha.9. Reuse the two-card enrollment and its MXFP4 cache. Use the original state and model directory options if needed. Start the worker once from Linux.

~~~sh
./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident 2>resident-linux.log
~~~

For shader diagnostics on Linux, prefix the worker command with `MOENET_GPU_SHADERS=1`. Use a fresh log path for each connection. The [shader guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/late-shaders.md) describes the pipeline records. The packaged Windows Vulkan library does not emit shader events. Normal GPU timings remain available on both platforms.

Radeon cards clock down between generation rounds, which makes small batches slower. `MOENET_GPU_WAKE=1` on the Linux worker is an experimental option against that. It gives each card a short separate load just before its next batch, at most 60 ms per card and round. It uses 64 MiB more VRAM per card and more power, and stays off during the prompt. The Windows site needs no change. See [GPU wake](https://github.com/dsamford/moenet/blob/main/docs/gpu-wake.md) for measurements and limits. Set `MOENET_GPU_FRAMES=1` to log the time each frame spends in every step on the Linux site.

Run the following commands from Windows. Wait for `ready` before the first request. Check `list` after each submission and wait for `resident` with an incremented `requests` counter before issuing the next command.

~~~powershell
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --pipeline 8 --out first.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --out second.json
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

The first run selects the placement and context, loads all cards and primes the kernels. The session reserves the existing context's spare positions up to a 4,096-token output limit. Prompt length, batch width, pipeline depth and warm-up policy stay fixed while resident. Each placement is fixed for one complete prompt and generation. The decoder clears attention, recurrent and draft state for every request. Each GPU starts the real prompt at position zero. The second run repeats the full prompt. Both sites retain their loaded models unless the planner triggers a reload. A compatible run inherits the initial pipeline and warm-up settings. The worker releases VRAM on explicit release, a failed route, disconnect or five minutes of inactivity between requests. One session owns the coordinator while resident.

To compare 8 and 16 rows, use a separate resident connection for each width. Release the first connection and restart the Linux worker. Specify the same `--pipeline 8` and either `--rows 8` or `--rows 16` on each Windows run. Check `prefillRows` in both reports. At 16,384 prompt tokens the two widths produce 2,048 and 1,024 prompt batches respectively.

For a longer writing task, append `--extended-handover` to Windows `run` with an output limit above 16. It requests a field list, briefing and radio readback for each of the same 48 stations. It removes routine filler to preserve the requested token count. Use the same option for the primer and measurement in both sessions. Reports identify the variant and include the prompt digest. Always check `generatedTokens` and `stop`. The model can end early, and a capped extended answer can leave some stations uncovered.

With alpha.9 resident peers the next request triggers new free-memory probes on both hosts. The coordinator considers the verified cache, per-card limits and loaded weights. A stable placement keeps the native processes and uses no new warm-up. A move drains the route, frees both GPU pools, measures actual free bytes again, reloads a valid split and warms the fresh contexts on the same connection. It cannot move a running generation. Inspect the report's `rebalance`, `placement.layerCounts`, `residency.reused` and `timings.startupBatches` fields. An incompatible or older peer retains its original placement.

Since alpha.8, a balance-only reload must reduce the estimated cost of the slowest movable stage. With equal speeds, a warm 4/12/12 split stays in place if only 5/11/12 fits as an alternative. A move to 6/11/11 lowers the maximum from 12 layers to 11. If Windows is fixed, the planner compares the Linux stages. Pressure and changes to operator limits can still trigger a reload. The alpha.7 coordinator could reload for a tighter spread on a tied maximum.

To verify reuse, check that the second report has `residency.reused` set to true, the same decoder PID and layer counts, `rebalance.reload` set to false and zero startup batches, route startup, decoder startup and warm-up time. The two Linux worker PIDs should each appear once per connection in the worker startup log. A model cache hit alone cannot establish GPU residency. The 4,096-token limit allows an earlier natural end of generation.

For updated registered peers, warm-up is enabled by default. The coordinator and workers use cleared cache storage and synthetic positions near the requested prompt length to exercise long-context attention and every MTP commit width. No answer or real prompt state transfers into the measured request. Use `--no-warm-up` on the first run for a cold session. Manual long-output trials require matching output caps and warm-up settings on both sites.

The default 16-token task remains unchanged. Use `--output-tokens` from 2 through 4,096 within the context limit. Above 16 tokens the public fixture asks for a detailed handover covering all 48 stations, with padding adjusted to preserve the requested prompt length. Generation honors end-of-generation tokens. A token cap may cut off a sentence. The `quality` section checks the recovery words, station names, times, passenger and bay counts, ordering and repetition. Field accuracy counts only extracted values. Missing or unrecognized facts remain unknown. Inspect the generated text for paraphrases and context. The historical 16-token reference uses a different prompt.

Reports give prompt throughput, throughput after the first token and a sustained decode rate over complete sweeps after at least 32 generated tokens. The latter excludes the first sweeps, whose costs are still included in the overall rate. See `steps` for proposal, acceptance, draft, target and commit timing. `residency.reused` marks a warm route. Its startup times and warm-up batch count are zero.

## Operations

* Use `.\moenet.cmd revoke CODE` to close a worker's connection and block its certificate. Previously downloaded files remain on the worker. Use `.\moenet.cmd stop` to stop the server.
* Private state defaults to `%LOCALAPPDATA%\Moenet\trial` on Windows and `~/.local/share/moenet/trial` on Linux. Set `--state DIR` consistently on every command if overriding it. Protect the entire directory, including the server's retained CA signing key and local control token. Never send this folder or include it in an archive.
* The coordinator keeps a generated configuration for each worker under `workers/CODE.local.json`. The Linux config is `site.local.json` in its private state. Use `describe --config FILE --tokens 16384` for a preview or `check --config FILE --tokens 16384` for local GPU, artifact and credential checks.
* The server remembers approvals across restarts with the same state. Use the same model and device arguments on restart. To change identity, device count or hostname, revoke the old registration and join with fresh worker state. Reuse the old files with `--model-dir`. Certificates last up to 30 days. For a new server identity or certificate rotation use a fresh server state directory, distribute its new pin and enroll each worker again.
* Use `setup --help` for the optional offline certificate exchange and original Windows-to-Linux connection direction. That mode is independent of the registration server. The [manual deployment guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/gpu-sites.md) describes its settings.
