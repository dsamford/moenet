# Two-site GPU trial for Mistral 5 Nano

**Start with the [prebuilt registration flow](gpu-quickstart.md) for a Windows listener on TCP 18442.** It issues certificates and sends layers after approval. The manual route below keeps the original Linux listener for operators who manage the files themselves. Use one mode per session.

The mixed native CPU route has [exact parity at 16,384 tokens](../results/native-stages.md). A live registration trial split all 28 routed layers evenly across a Windows RTX 5090 and one Linux Radeon AI PRO R9700. All 256 checkpoint predictions and 16 generated tokens matched the CPU reference. FP32 logit hashes differed and the exact parity check reported `false`. This result covers one prompt and the 14/14 layout.

## Windows GPU defaults

Current builds apply the same policy to the strict Vulkan decoder and the local segment worker, in registration and manual modes. There is no system-wide environment change. Linux workers and CPU runs keep their existing memory settings. Alpha.4 includes the native timing and checkpoint JSON changes.

* Both Windows GPU processes set `GGML_VK_ENABLE_MEMORY_PRIORITY=1` and `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. They remove `GGML_VK_ALLOW_SYSMEM_FALLBACK` and `GGML_VK_PREFER_HOST_MEMORY` because the pinned Vulkan backend checks for presence, even when the value is `0`. Windows can still page allocations under memory pressure. Leave headroom and monitor both dedicated and shared GPU memory.
* Set `$env:MOENET_GPU_VRAM='0'` to inherit your own Vulkan settings instead. This option leaves strict GPU execution checks in place.
* Timings go to the Windows coordinator's standard error. In registration mode, capture that stream on the `--server` command with `2> trial.log`. The separate `run` command schedules the trial. Set `$env:MOENET_GPU_TIMING='0'` to suppress per-batch and summary timings for long runs. Set either override in the launching shell **before** starting the server or manual coordinator.

`MOENET_GPU_SEGMENT` measures local segment processing. `MOENET_GPU_EXCHANGE` reports frame sizes and elapsed milliseconds for the local worker, socket write, reply read and validation. The reply interval includes remote computation, network transit and local buffering. Chunk timings describe application reads. `MOENET_GPU_PREFILL_MS` and `MOENET_GPU_GENERATED` summarize prefill and the complete request, including MTP timings. Linux also writes local per-worker and slice timings to stderr. Set MOENET_GPU_TIMING=0 on that host to disable per-batch logs.

## MXFP4 placement

For a registered worker, follow the [MXFP4 quickstart](gpu-quickstart.md#native-mxfp4-experts). For manual deployment, add `"profile": "mxfp4"` to both site configurations and use the matching MXFP4 manifest, model files and notice in separate directories. With a standard two-GPU Linux cache the coordinator owns segment 0 and Linux owns segments 1–3. Alpha.7 resident sessions can also use [an expanded Linux cache](gpu-quickstart.md#expand-the-linux-cache) and move layers at prompt boundaries. A single Linux GPU uses 14/14 for either profile. The original examples use IQ2. For a manual MXFP4 split set the same layerCounts array on both sites, for example [7,10,11]. Without it the manual route retains 7/7/14. Alpha.6 also moves the Windows boundary at run time when the files and memory permit. The table illustrates the 7/10/11 option. See the [live placement policy](mixed-gpu-placement.md).

| GPU in enrollment order | MXFP4 segments | Routed layers | 16,384 input tokens | 1,048,576 positions |
|---|---|---:|---:|---:|
| Windows RTX 5090 | Spine, MTP, 0 | 7 | 17.63 GiB | 22.20 GiB |
| Linux R9700 first | 1 and blocks 20-23 of 2 | 10 | 17.17 GiB | 21.74 GiB |
| Linux R9700 second | blocks 24-28 of 2 and 3 | 11 | 18.91 GiB | 23.48 GiB |

These estimates include weights, logical state and one score matrix per attention graph. Leave room for additional allocations. The Windows portion ran a 128-token diagnostic at both window sizes. The remote stages were omitted and no generated output was evaluated. A full prompt at one million tokens is still unverified.

Any other split, more than two Linux GPUs or more than one Windows GPU needs [one file per layer](layer-files.md) on both sites. The layouts below use the four segment files.

## Manual mode with a Linux listener

Windows opens one bidirectional TLS 1.3 connection to Linux. It carries requests and results for the whole session. Linux needs one reachable address and one inbound TCP port for either GPU layout. Windows needs no inbound firewall rule. Restrict the Linux port to the Windows peer on a trusted private network or overlay.

~~~
Windows RTX 5090                                  Linux R9700 or pair of R9700s

decoder + MTP
      | named pipe
site process  <====== one duplex mTLS session =====>  site process
      | local pipes                                      | local pipes
      +-- W0 (segments 0 and 1)                          +-- W1 (segments 2 and 3)
                                                         or
                                                         +-- W1 (segment 2)
                                                         +-- W2 (segment 3)
~~~

Each host runs one site command. Each GPU worker is a separate native process that loads its own assigned layers. The site process sends residuals to its workers in order through their standard input and output pipes. A worker with two segments passes residuals between its contexts in memory. In the two-GPU Linux layout the site process forwards W1's result to W2 through local pipes. There are no worker sockets, local TCP hops or per-worker certificates in the GPU route.

## Choose a configuration pair

| Linux cards | Windows config | Linux config | Routed layers on W0 / W1 / W2 |
|---|---|---|---|
| One, start here | [gpu-windows.json](../examples/gpu-windows.json) | [gpu-linux.json](../examples/gpu-linux.json) | 14 / 14 |
| Two | [gpu-windows-2gpu.json](../examples/gpu-windows-2gpu.json) | [gpu-linux-2gpu.json](../examples/gpu-linux-2gpu.json) | 14 / 7 / 7 |

Copy the matching pair to private files named `site.local.json`, one per host. Set `dir`, `tls` and the Windows-only `head` to absolute local paths. Use the same `windowsDevice` and ordered `linuxDevices` list on both hosts. Indices are local to each host, so both can use `Vulkan0`.

To add a second Linux GPU, change `linuxDevices` in both configs from `["Vulkan0"]` to the two enumerated IDs, for example `["Vulkan0", "Vulkan1"]`. Restart both sites. Site certificates and firewall rules stay the same. When adding a second Linux GPU under MXFP4, also stage segment 1 on Linux. This trial checks for two discrete R9700 cards with different physical PCI IDs. The Linux Vulkan driver must expose `VK_EXT_pci_bus_info` for the dual-card check.

**Upgrading from alpha.1** requires rebuilding both native targets. Replace `linuxHost` and `linuxDevice` with `network` and `linuxDevices`. Retire the worker credentials and use the [two site identities](#private-network-and-certificates). The four V4 segment files can be reused. The legacy four-worker CPU experiments keep their original network protocol.

## Set the remote hostname and local port

The example below is the `network` value in each config. Replace the private IP and example hostname with your own settings. The application takes all site ports from configuration.

~~~json
{
  "linux": {
    "bind": { "host": "10.42.0.2", "port": 18442 },
    "advertise": { "host": "gpu-linux.example.net", "port": 18442 }
  }
}
~~~

| Setting | Purpose |
|---|---|
| `network.linux.bind` | Linux listens on this local IP and TCP port. Use its private interface address when available. |
| `network.linux.advertise` | Windows dials this DNS hostname or IP and port. For direct routing, use the same Linux IP and port as the bind endpoint. |
| `network.windows.bind` | Optional local source IP and port for the **outbound** connection. Omit this object to let Windows choose both. |

Use integer ports from 1 through 65535. Windows also accepts source port 0 to request an ephemeral port. To select a specific Windows interface, add a sibling of `linux` such as `"windows": { "bind": { "host": "10.42.0.1", "port": 0 } }`. The optional source IP must match the destination address family. The two-GPU examples show an IPv4 source binding, which is optional for either layout.

Use literal IPv4 or IPv6 addresses for binding. Write IPv6 without brackets or zone identifiers. Wildcards such as `0.0.0.0` and `::` bind all interfaces of the corresponding family and cannot be advertised. The advertised hostname must resolve on Windows. It does not need to match the certificate's role name.

For private forwarding, set `advertise.port` to the reachable port, for example 28442, and `bind.port` to its destination, for example 18442. Configure the forward separately. Moenet does not change DNS or firewall rules. No return port is required.

Preview the configuration on either machine without a GPU, weights, keys or network access. This checks syntax, worker assignments and estimated memory. DNS resolution and connectivity are checked only during execution.

~~~sh
node tools/gpu-sites.mjs --describe --config site.local.json --tokens 16384
~~~

## Target and acceptance

The target is a 1,048,576-position window with a **1,048,560-token prompt and 16 generated tokens**. A separate 1,000,000-token prompt fits in the same window. Both public fixtures were tokenized with the pinned vocabulary. This is a length check only.

| IQ2 site | Roles | Routed layers | Estimated weights and state at full capacity |
|---|---|---:|---:|
| Windows x64, [GeForce RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) | Coordinator, MTP, W0 | 14 | 23.30 GiB |
| Linux x64, one [Radeon AI PRO R9700](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) | W1 | 14 | 16.32 GiB |
| Linux x64, two R9700s | W1, W2 | 7 each | 8.53 GiB and 7.78 GiB |

A worker with two segments holds one model context per file. Both contexts use the same GPU in sequence. They exchange residuals in process and roll back to the same retained token position after a draft rejection. Each segment still needs its own state and graph buffers.

The estimates assume nominal 32 GiB cards and include GGUF file sizes and logical cache state. Free VRAM, driver reservations, buffer alignment, scratch, repacking and the Vulkan allocator determine whether the model fits. The planner illustrates one attention score matrix per active attention graph. Each dense 16-head FP32 score buffer at full length would occupy 4 GiB for a 64-row batch. At full context strict mode limits prefill and native graph allocation to eight rows, reducing a single score buffer to 512 MiB. With `--rows 16` the buffer doubles, so 16 rows are refused above a context of 524,288. The sparse indexer's mask still leaves dense score computations in the pinned graph. Verify that the actual driver accepts the required operator shapes and buffer sizes.

The [planner](../tools/gpu-plan.mjs) counts one request and one reply per sweep. Raw FP32 prefill at full capacity takes 131,070 sweeps. Each direction carries an estimated 38,656,212,960 bytes, about **72.00 GiB total** across both directions. This excludes the 224-byte application handshake, TLS, retries and generation. Adding a second Linux GPU leaves WAN traffic unchanged. A disconnected session needs fresh prefill. Check data allowances and free VRAM before launching.

The optional second planner argument selects the Linux GPU count. The third selects the model profile. The site runner uses `linuxDevices` and `profile` from its configuration.

~~~sh
npm run gpu:plan
npm run gpu:plan -- 1000000 1
npm run gpu:plan -- 1048560 2
npm run gpu:plan -- 16384 2 mxfp4
npm run native:stage:check
~~~

These commands load no model and open no listeners. Use the same source tag at both sites. The release contains no weights, drivers or credentials. Use Node.js 22.21.1 or a newer compatible 22.x release and OpenSSL 3.

See [GPU placement](gpu-placement.md) to compare other layer splits, cards and networks before trying them.

## Execution boundary

The strict [coordinator and worker](../tools/gpu-sites.mjs) request exactly one discrete Vulkan device per process. The [guard](../runtime/wan/gpu-guard.hpp) inspects the backend assigned to active model operations before each scheduled graph. A CPU math operation, another adapter, an unassigned operation, or an incompatible worker stops the run. A strict handshake cannot join the old automatic GPU or CPU mode. A driver may label the card differently. Validate its identity with the inventory utility before changing the name checks.

Host processes tokenize, move residuals, run TLS, manage cache positions and choose tokens from returned scores. The three explicitly identified transport callbacks use host buffers. **This is GPU model execution with host-staged transport.** No direct VRAM-to-VRAM WAN DMA or hardware attestation is claimed. Both trusted operators see plaintext intermediate activations. Do not run private prompts or expose this listener directly to the public internet.

## Build and stage files

1. Use the [Windows build requirements](speculation.md) and the [Linux Vulkan build guide](linux-vulkan.md). On Windows run the following from the checkout in PowerShell 7. The build fetches pinned dependencies as needed. The inventory helper loads no weights.

~~~powershell
& ./runtime/wan/build.ps1 -Jobs 1
& ./.cache/wan-engine/moenet-vulkan-info.exe
~~~

2. On Linux build with `JOBS=1 bash runtime/wan/build-wsl.sh --vulkan` using the [pinned source archive](linux-vulkan.md). Run `"$HOME/.cache/moenet-phase0-vulkan/build/bin/moenet-vulkan-info"`. Confirm every selected R9700 and its exact GGML device ID. Each site can use a different Vulkan index.

3. Use the [V4 direct split](chain.md#reproduction) and the [pinned MXFP4 prediction head](learned-drafting.md#reproduce). Preserve the original undeployed `manifest.json`. Keep model artifacts and their notices outside the source tree. Review the [model terms](00-nano.md) before transferring any shard.

| Site | Files in the configured `dir` | Other files |
|---|---|---|
| Windows | `manifest.json`, `spine.gguf`, `segment-0.gguf`, `segment-1.gguf` | MTP GGUF at `head` |
| Linux | `manifest.json`, `segment-2.gguf`, `segment-3.gguf` | No full model or MTP file |

## Private network and certificates

For a script-assisted **manual** setup, run the following commands from the extracted packages. Use new private output directories. Send only `request.json` to Windows and `response.json` back to Linux over an authenticated channel. Compare the printed file hashes or use `--sha256 HEX` when importing. Replace the addresses and paths with yours.

~~~sh
./moenet setup linux --out "$HOME/moenet-site" --model-dir /srv/moenet/models/chain4 --bind 10.42.0.2 --host gpu-linux.example.net --port 18442
~~~

~~~powershell
.\moenet.cmd setup windows --out "$env:LOCALAPPDATA\Moenet\manual" --request request.json --model-dir C:\Moenet\chain4 --head C:\Moenet\mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
~~~

~~~sh
./moenet setup finish --out "$HOME/moenet-site" --response response.json
~~~

Use each generated `site.local.json` for the stage commands. In a prebuilt package, substitute `./moenet check` or `.\moenet.cmd check` for `node tools/gpu-sites.mjs --check`, and similarly use `execute` for `--execute`. The remaining certificate instructions are an alternative for operators with an existing CA.

The advertised hostname selects the TCP destination. Mutual TLS authenticates the configured sites using fixed DNS SANs. The role names do not need DNS records. Use a dedicated trial CA. Place these PEM files in the local `tls` directory on each machine.

| Host | Files | Required SAN |
|---|---|---|
| Windows | `ca.crt`, `coordinator.crt`, `coordinator.key` | `coordinator.moenet.test` |
| Linux | `ca.crt`, `linux.crt`, `linux.key` | `linux.moenet.test` |

Keep private keys on their owning machine, the CA signing key offline and private configs and reports out of Git. The session handshake checks artifact hashes, worker order, devices, context and token stage. Use matching source revisions. A mismatch ends the session.

For a lab CA, generate each role's key and CSR in its own protected directory on the owning host. The following uses Bash or Git Bash with OpenSSL 3. Run the example for `linux` on Linux, then repeat with `role=coordinator` on Windows. Use the same role when signing each CSR. Do not overwrite existing identities.

~~~bash
umask 077
role=linux
MSYS2_ARG_CONV_EXCL='/CN=' openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -subj "/CN=$role.moenet.test" -keyout "$role.key" -out "$role.csr"
~~~

Send only the CSR to the CA operator. After checking its origin and requested role, the operator can issue the leaf directly under the dedicated CA. Use a new serial for each certificate. Return the public certificate and CA certificate to the role's host.

~~~bash
role=linux
printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' 'extendedKeyUsage=serverAuth,clientAuth' "subjectAltName=DNS:$role.moenet.test" > "$role.ext"
openssl x509 -req -in "$role.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -days 30 -sha256 -extfile "$role.ext" -out "$role.crt"
~~~

## Run one explicit stage

Use the same token count on both sites. Start with the 16,384-token fixture and inspect the output. The check command inspects each configured local GPU, its reported memory, model file hashes and role credentials locally. It does not establish operator support or measure network performance. On each host use its own config path.

~~~sh
node tools/gpu-sites.mjs --check --config site.local.json --tokens 16384
~~~

Start Linux once, even if it has two cards. Wait for `Linux site listening. Start the Windows site.`

~~~sh
node tools/gpu-sites.mjs --execute --config site.local.json --tokens 16384
~~~

On Windows choose a fresh report filename in an existing private directory.

~~~powershell
node tools/gpu-sites.mjs --execute --config site.local.json --tokens 16384 --out .cache/gpu-16384.json
~~~

Check that the expected adapters appear in `MOENET_GPU_DEVICE` messages and that each process reports `MOENET_GPU_GUARD` for its graphs. Preserve both sites' diagnostics privately. If a placement check fails, record the offending operator, shape and driver. Add a compatible device implementation or revise the graph before retrying. Never substitute a CPU worker to pass the trial.

See [GPU memory and prompt settings](gpu-quickstart.md#gpu-memory-and-prompt-settings) for per-device limits. A site checks its own devices only. The worker cannot set the server's limits.

### Pipelined prompt processing

Nano `execute` and registered `run` default to `--pipeline auto`. Direct execution accepts depths 1 through 16. Upgraded registrations can negotiate up to 128. Set `--pipeline 1` to wait for each reply before sending the next batch. With 2 or more, the coordinator sends later prompt batches while earlier ones are on the link or being computed. Each batch keeps the same rows, positions and wire format, and every stage handles batches in order. Any gap, repeat, wrong position or lost peer ends the session, including all batches in flight. Generated tokens and draft verification still run one batch at a time.

Rebuild the Windows decoder and worker together if building from source. The patcher accepts the previous pinned source cache. An alpha.3 Linux site using IQ2 serves the frames in order from its TCP stream. A newer Linux site also overlaps receiving, computing and replying. The gain is limited by the slowest stage, so compare depths 1 and 5 on the actual machines.

#### Batch size and depth

`run` and direct `execute` accept `--rows 8`, `--rows 16` or `--rows auto`, and `--pipeline N` or `--pipeline auto`. With upgraded registered sites and decoder the default is a [memory-aware window](joined-prefill-telemetry.md) up to 128 frames. A 16-row window can feed native batches of up to 1,024 rows. Direct execution uses 16 frames by default. Older registrations use the supported limit, up to 16 frames or eight with alpha.8. The default row setting is `--rows auto`. Automatic row selection uses 16 where possible and eight above a 524,288-position context or with an older registered worker. `--pipeline auto` takes the largest supported depth.

* **Registered pair.** The worker states its limits when it connects. The coordinator uses the smaller of its request and those limits, and prints the result when the trial starts. A peer up to alpha.8 states none and gets 8 rows and at most 8 batches in flight.
* **Draft mode.** Current source builds default to `--draft fixed-4`, using at most five rows per verification batch. They reserve seven rollback slots so a later request can select `--draft adaptive` and use up to eight rows without a reload. `--draft fixed` uses up to four rows. The first row is the pending token. Alpha.9 registered workers support 16 prefill rows and fall back to fixed drafting. Explicit adaptive mode requires both sites to support seven-proposal rollback. See [adaptive speculative decoding](gpu-quickstart.md#adaptive-speculative-decoding).
* **Manual site files.** Nothing is negotiated. Match `--rows` and `--draft` on both sites and match `--pipeline` above 8. For a direct pair spanning versions, set the same supported depth on both sites, for example `--pipeline 5`. Use `--rows 8 --draft fixed` on the newer site for an older worker using eight rows.
* **Rebuild both sites** for 16 rows, including the Windows `llama.dll` bridge. Keep native programs and libraries from the same build together. Use `describe --config FILE --tokens 16384 --rows 16 --pipeline 12` to inspect the local batch plan before connecting.
* **Memory.** Each attention score buffer doubles, and the site check counts this. Compute buffers grow too. Check the free memory of the fullest card first.
* **Hashes.** Results with 16 rows round differently from results with 8. The report records `prefillRows` and `pipeline`. With 16 rows or adaptive drafting it compares only tokens with `--reference` and leaves `localParity` as `null`. The `comparison.tokensMatch` field covers both sampled prompt decisions and generated IDs. Direct execution writes the report and exits with code 2 on a token mismatch. Hash differences alone do not fail this comparison. A registered run with a [rounded link format](gpu-quickstart.md#local-networks-and-link-formats) is compared the same way.
* **Timings.** On this branch, [fully native sites](elastic-host.md) automatically measure and cache per-GPU costs for both row counts. The server and fixed worker accept `--layer-ms` as an override. Supply both values for each local GPU, for example `--layer-ms Vulkan0=1.38:1.8,Vulkan1=1.38:1.8`. A lone value applies only at eight rows.

`MOENET_GPU_EXCHANGE` keeps its fields and their definitions at every depth. Without pipelining the intervals follow one another. With `--pipeline 2` or more they overlap between batches, so do not add them up:

* `gapMs` runs from the end of the previous batch to the arrival of this one. It is negative when this batch arrived before the previous one finished.
* `workerMs` runs from arrival to the local result, including any wait for earlier batches on the local GPU.
* `writeMs` runs from the local result to the completed socket write, including any wait for earlier writes.
* `replyMs` runs from the completed write to the complete reply, including the replies of earlier batches. `tailMs`, `maxGapMs` and `checkMs` cover only this batch's own reply.

The line then has four more fields. `depth` is the configured limit. `inFlight` counts the batches in the route when this one arrived, including itself. `queueMs` is the part of `workerMs` spent waiting before the first local GPU started. `cycleMs` runs from the end of the previous batch to the end of this one. Its mean over the prompt is the real time per batch. After the prompt, `cycleMs` also includes drafting and other coordinator work.

`MOENET_GPU_PIPELINE`, printed once after the prompt, sums the coordinator's own time in the first blocks, submitting, waiting for replies and the last blocks. `MOENET_GPU_TIMING=0` turns off these lines too.

Vulkan compiles shaders when an operation first needs them, so the first draft and verification batches after a prompt can stall. By default Windows warms up both sites. Use `--no-warm-up` for cold comparisons. Warm-up exercises prefill and a full rejection followed by verification and commit widths from eight down to one in a seven-slot session (including fixed-4) or four down to one with legacy `--draft fixed`. The long warm-up also exercises shapes near the prompt boundary on cleared cache buffers. The real request starts at position zero. The JSON report records the native decoder's confirmed `pipeline` and `warmup` settings.

When comparing trials, time each phase separately. For a registered cache-only trial, `transfer.prepareMs` covers verification before the worker becomes ready. The two hosts verify in parallel. The request clock starts after readiness. `timings.routeStartupMs` includes the handshake and segment startup on both sites. `timings.decoderReadyMs` includes `warmupMs`. Avoid counting warm-up twice. The first `startupBatches` exchanges use the WAN but do not count toward prompt or generation throughput. Alpha.5 writes the report before teardown.

The optional Linux tools under `tools/pipeline-lab` use separate `~/.cache/moenet-pipeline-lab` and `~/.cache/moenet-pipeline-lab-vulkan` builds. The simulator uses an ephemeral loopback port by default. For traffic shaping in an isolated container, set `MOENET_LAB_PORT` for both the shaping script and simulator.

When the smaller stage is verified, progress through 32,768, 65,536, 131,072, 262,144 and 524,288. The frame format switches at position 65,536. Use 1,000,000 for the exact million prompt or 1,048,560 for the full window. Restart both sites and repeat preflight for every stage. Nothing advances automatically.

## Evidence and release gates

* The `moenet-strict-gpu-v2` report records segment IDs and block coverage per physical worker. A completed run requires all 28 routed layers on every sweep, contiguous prefill, recovery at each retained position and 16 generated tokens. The full window requires 16,384 prefix checks and 131,070 prefill batches per worker. The report separates startup exchanges from request timing.
* `--reference` accepts a saved native stage report with the same prompt, model IDs, window and output cap. Only `--rows 8 --draft fixed` enables the historical exact comparison. Exact parity requires all prefix predictions, all generated token IDs, full FP32 logit hashes, text and stop reason to match. The last prompt checkpoint repeats the first output decision. A mismatch writes the report and exits with code 2. Differences between GPU kernels, batch shapes and the CPU reference are possible.
* Without an equivalent local reference, omit `--reference` and choose a new `--out`. The report marks `localParity` as `null`. A completed run alone cannot claim parity. No million-token local control is bundled. That comparison requires an independently prepared matching reference on a capable host.
* To qualify the release, validate the Linux binary and device inventory, guarded model operations on every selected GPU, rollback under the mixed route, increasing context sizes, full input completion and matched reference evidence. The current prerelease is preparation for these checks.
