# Two-site GPU trial for Mistral 5 Nano

This is an experimental source release. The mixed native CPU route has [exact parity at 16,384 tokens](../results/native-stages.md). The Windows GPU binaries compiled and the inventory tool identified an RTX 5090. The Linux Vulkan build configured in Ubuntu. Linking the Radeon build, running the full two-site graph and verifying GPU parity remain open.

## Target and acceptance

The target is a 1,048,576-position window with a **1,048,560-token prompt and 16 generated tokens**. A separate 1,000,000-token prompt fits in the same window. Both public fixtures were tokenized with the pinned vocabulary. This is a length check only.

| Site | Roles | Routed layers | Estimated weights and state at full capacity |
|---|---|---:|---:|
| Windows x64, [GeForce RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) | Coordinator, MTP, W0 and W1 | 14 | 23.29 GiB |
| Linux x64, [Radeon AI PRO R9700](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) | W2 and W3 | 14 | 16.31 GiB |

Both budgets assume nominal 32 GiB cards. They include GGUF file sizes and logical cache state. Free VRAM, driver reservations, buffer alignment, scratch, repacking and the Vulkan allocator determine whether the model fits. The planner illustrates one attention score matrix per active attention graph. Each dense 16-head FP32 score buffer at full length would occupy 4 GiB for a 64-row batch. Strict mode limits prefill and native graph allocation to eight rows, reducing a single score buffer to 512 MiB. The sparse indexer's mask still leaves dense score computations in the pinned graph. Verify that the actual driver accepts the required operator shapes and buffer sizes.

The [plan](../tools/gpu-plan.mjs) uses raw FP32 transport. The full prefill has 131,070 sweeps. There are two WAN crossings per sweep, W1 to W2 and W3 back to the coordinator. Estimated application traffic is 38,660,407,200 bytes outbound from Windows and 38,664,601,440 bytes back, approximately **72.01 GiB total** excluding setup, TLS, retransmissions and generation. A disconnected session loses its cache and needs fresh prefill. Check available data allowance and free VRAM on both systems before launching.

~~~sh
npm run gpu:plan
npm run gpu:plan -- 1000000
npm run native:stage:check
~~~

These commands load no model and open no listeners. Use the same source tag at both sites. The release contains no weights, drivers or credentials. Use Node.js 22.21.1 or a newer compatible 22.x release and OpenSSL 3.

## Execution boundary

The strict [coordinator and worker](../tools/gpu-sites.mjs) request one discrete Vulkan device at each site. The [guard](../runtime/wan/gpu-guard.hpp) inspects the backend assigned to active model operations before each scheduled graph. A CPU math operation, another adapter, an unassigned operation, or an incompatible worker stops the run. A strict handshake cannot join the old automatic GPU or CPU mode. A driver may label the card differently. Validate its identity with the inventory utility before changing the name checks.

Host processes tokenize, move residuals, run TLS, manage cache positions and choose tokens from returned scores. The three explicitly identified transport callbacks use host buffers. **This is GPU model execution with host-staged transport.** No direct VRAM-to-VRAM WAN DMA or hardware attestation is claimed. Both trusted operators see plaintext intermediate activations. Do not run private prompts or expose these listeners directly to the public internet.

## Build and stage files

1. Use the [Windows build requirements](speculation.md) and the [Linux Vulkan build guide](linux-vulkan.md). On Windows run the following from the checkout in PowerShell 7. The build fetches pinned dependencies as needed. The inventory helper loads no weights.

~~~powershell
& ./runtime/wan/build.ps1 -Jobs 1
& ./.cache/wan-engine/moenet-vulkan-info.exe
~~~

2. On Linux build with `JOBS=1 bash runtime/wan/build-wsl.sh --vulkan` using the [pinned source archive](linux-vulkan.md). Run `"$HOME/.cache/moenet-phase0-vulkan/build/bin/moenet-vulkan-info"`. Confirm a discrete R9700 and its exact GGML device ID. Each site can use a different Vulkan index.

3. Use the [V4 direct split](chain.md#reproduction) and the [pinned MXFP4 prediction head](learned-drafting.md#reproduce). Preserve the original undeployed `manifest.json`. Keep model artifacts and their notices outside the source tree. Review the [model terms](00-nano.md) before transferring any shard.

| Site | Files in the configured `dir` | Other files |
|---|---|---|
| Windows | `manifest.json`, `spine.gguf`, `segment-0.gguf`, `segment-1.gguf` | MTP GGUF at `head` |
| Linux | `manifest.json`, `segment-2.gguf`, `segment-3.gguf` | No full model or MTP file |

4. Copy [the Windows example](../examples/gpu-windows.json) and [the Linux example](../examples/gpu-linux.json) to private config paths on their respective hosts. Set the same `linuxHost`, `windowsDevice` and `linuxDevice` on both. Replace the example address with the Linux private network or overlay address. Use absolute local paths for the model and TLS directories. Keep configs, outputs and keys outside version control.

## Private network and certificates

Only the Windows host initiates inter-site TCP connections. Limit inbound TCP 18442 and 18444 on Linux to the Windows peer's private address. W0 and W1 listen on Windows loopback ports 18440 and 18441. W3 listens on Linux loopback port 18443 for W2 and on the private return port for the coordinator.

Use a dedicated trial CA and one endpoint identity per role. TLS 1.3 checks each peer's exact DNS SAN against its expected role. In each site's `tls` directory put the CA certificate `ca.crt` and the local roles' matching PEM certificate and private key files. Use `coordinator.crt`, `coordinator.key`, `w0.crt`, `w0.key`, `w1.crt`, `w1.key` on Windows and the corresponding W2 and W3 files on Linux. Use lowercase file names. The CA signing key stays offline.

For a lab CA, generate each role's key and CSR in its own protected directory on the owning host. The following uses Bash or Git Bash with OpenSSL 3. Repeat with the appropriate role name. Do not overwrite existing identities.

~~~bash
umask 077
role=w2
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -subj "/CN=$role.moenet.test" -keyout "$role.key" -out "$role.csr"
~~~

Send only the CSR to the CA operator. After checking its origin and requested role, the operator can issue the leaf directly under the dedicated CA. Use a new serial for each certificate. Return the public certificate and CA certificate to the role's host.

~~~bash
role=w2
printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' 'extendedKeyUsage=serverAuth,clientAuth' "subjectAltName=DNS:$role.moenet.test" > "$role.ext"
openssl x509 -req -in "$role.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -days 30 -sha256 -extfile "$role.ext" -out "$role.crt"
~~~

## Run one explicit stage

Use the same token count on both sites. Start with the archived 16,384-token fixture for a local comparison. The check command inspects the configured GPU, its reported memory, model file hashes and role credentials locally. It does not establish operator support or measure network performance. On each host use its own config path.

~~~sh
node tools/gpu-sites.mjs --check --config site.local.json --tokens 16384
~~~

Then start Linux. Wait for the message that its workers are listening.

~~~sh
node tools/gpu-sites.mjs --execute --config site.local.json --tokens 16384
~~~

On Windows choose a fresh report filename in an existing private directory.

~~~powershell
node tools/gpu-sites.mjs --execute --config site.local.json --tokens 16384 --reference results/native-stage-16384.json --out .cache/gpu-16384.json
~~~

Check that the expected adapters appear in `MOENET_GPU_DEVICE` messages and that each process reports `MOENET_GPU_GUARD` for its graphs. Preserve both sites' diagnostics privately. If a placement check fails, record the offending operator, shape and driver. Add a compatible device implementation or revise the graph before retrying. Never substitute a CPU worker to pass the trial.

When the smaller stage is verified, progress through 32,768, 65,536, 131,072, 262,144 and 524,288. The frame format switches at position 65,536. Use 1,000,000 for the exact million prompt or 1,048,560 for the full window. Restart both sites and repeat preflight for every stage. Nothing advances automatically.

## Evidence and release gates

* A completed run requires all 28 routed layers on every sweep, contiguous prefill, recovery at each retained position and 16 generated tokens. The full window requires 16,384 prefix checks and 131,070 prefill batches per worker. The runner saves no timing summary.
* `--reference` accepts a saved native stage report with the same prompt, model IDs, window and output cap. Exact parity requires all prefix predictions, all generated token IDs, full FP32 logit hashes, text and stop reason to match. The last prompt checkpoint repeats the first output decision. A mismatch writes the report and exits with code 2. Differences between GPU kernels, batch shapes and the CPU reference are possible.
* Without an equivalent local reference, omit `--reference` and choose a new `--out`. The report marks `localParity` as `null`. A completed run alone cannot claim parity. No million-token local control is bundled. That comparison requires an independently prepared matching reference on a capable host.
* To qualify the release, validate the Linux binary and device inventory, guarded model operations on both actual GPUs, rollback under the mixed route, increasing context sizes, full input completion and matched reference evidence. The current prerelease is preparation for these checks.
