# Moenet two-site GPU trial

One TCP port connects a Windows RTX 5090 coordinator to one Linux host with one or two Radeon AI PRO R9700 GPUs. The worker initiates both enrollment and its subsequent authenticated connection. Approval authorizes the worker to download the Linux layers. GPU execution requires a separate opt-in and a local run command.

## 1. Extract the matching packages

Use the Windows x64 ZIP on Windows and the Linux x64 tar.gz on Linux. Compare the downloaded archive's SHA-256 with the release's `SHA256SUMS` before extracting. Run the commands below from the extracted directories. No compiler, separate Node installation or npm install is needed.

| Host | Prerequisites | Check files and identify GPUs |
|---|---|---|
| Windows x64 | Current Visual C++ x64 runtime with OpenMP and a working NVIDIA Vulkan driver | `.\moenet.cmd verify` then `.\moenet.cmd inventory` |
| Linux x86-64 | Ubuntu 24.04 or compatible, glibc 2.38+, GLIBCXX_3.4.32, libgomp, libvulkan.so.1 and an AMD Vulkan driver | `./moenet verify` then `./moenet inventory` |

Use x86-64 CPUs with AVX2, FMA, F16C and BMI2. Both packages include the same registration service. Running the service on Linux also needs the system OpenSSL 3 or 4 CLI. The Windows package includes OpenSSL. Only Windows hosts the strict decoder for this trial. Both sites use host buffers for IPC and TLS. Both operators see intermediate activations. Use trusted machines and public trial inputs.

## 2. Start the coordinator once

Current Windows builds prefer dedicated VRAM for the decoder and local GPU worker. The server writes timing diagnostics to standard error. No extra launcher is needed. To keep your own Vulkan settings, set `$env:MOENET_GPU_VRAM='0'` before starting the server. To turn off timing separately, set `$env:MOENET_GPU_TIMING='0'` before startup. These defaults and the checkpoint JSON fix require a newer Windows build than the published alpha.3 archive.

If the registration server is already running, skip straight to `list`. The registration default is **TCP 18442**. For an internet trial forward just that TCP port to the Windows machine's LAN address. Prefer a private route or restrict the port to the expected peer. No inbound port is needed on Linux. Moenet does not modify the router or firewall.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442
~~~

The process runs in the foreground. In a second PowerShell window, use `.\moenet.cmd list` for the server certificate pin and `.\moenet.cmd watch` for a live view of pending requests and registered workers. Without `--bind`, the listener stays on loopback. A specific local IP can also be used. The worker uses the externally reachable port when forwarding maps two different ports.

The server uses the original split under `%LOCALAPPDATA%\Moenet\models\phase0\chain4` and the matching `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` under `%LOCALAPPDATA%\Moenet\models`. Override those paths with `--model-dir DIR --head FILE`. Set `--windows-device VulkanN` if the 5090 is not Vulkan0.

Only the server needs the original V4 split. Keep `manifest.json`, `MISTRAL-LICENSE.md`, `spine.gguf` and `segment-0.gguf` through `segment-3.gguf` together. If the split is missing, follow the [V4 preparation instructions](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.3/docs/chain.md#reproduction). The included splitter runs with `.\bin\node.exe runtime/wan/split.mjs --model FULL.gguf --dir NEW_DIR --workers 4 --count 28 --chain`. Here four is the number of files. The trial runs only one process per participating GPU plus the coordinator.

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

`--sync-only` exits after transfer. Without that flag the worker remains connected with GPU execution disabled unless `--allow-inference` is present. Enrollment and syncing require no idle GPU. Review the [model terms](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.3/docs/00-nano.md) before approving transfers. The public packages contain no model files.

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

The control command schedules one trial. Use `list` to see its last status, then inspect the saved report for the outcome. The session closes at completion. Reconnect before the next trial. Either site can abort by stopping its process. Only one trial runs on the coordinator at a time.

The 16,384-token reference covers the original native CPU route. One two-site RTX 5090 and R9700 trial matched all 256 checkpoint choices and 16 generated tokens. Its FP32 logit hashes differed, so the report recorded `localParity: false`. Full-window GPU inference remains unverified. No matching million-token CPU reference ships with this release. See the [memory estimates and stage gates](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.3/docs/gpu-sites.md#target-and-acceptance) before attempting a larger stage.

## Operations

* Use `.\moenet.cmd revoke CODE` to close a worker's connection and block its certificate. Previously downloaded files remain on the worker. Use `.\moenet.cmd stop` to stop the server.
* Private state defaults to `%LOCALAPPDATA%\Moenet\trial` on Windows and `~/.local/share/moenet/trial` on Linux. Set `--state DIR` consistently on every command if overriding it. Protect the entire directory, including the server's retained CA signing key and local control token. Never send this folder or include it in an archive.
* The coordinator keeps a generated configuration for each worker under `workers/CODE.local.json`. The Linux config is `site.local.json` in its private state. Use `describe --config FILE --tokens 16384` for a preview or `check --config FILE --tokens 16384` for local GPU, artifact and credential checks.
* The server remembers approvals across restarts with the same state. Use the same model and device arguments on restart. To change identity, device count or hostname, revoke the old registration and join with fresh worker state. Reuse the old files with `--model-dir`. Certificates last up to 30 days. For a new server identity or certificate rotation use a fresh server state directory, distribute its new pin and enroll each worker again.
* Use `setup --help` for the optional offline certificate exchange and original Windows-to-Linux connection direction. That mode is independent of the registration server. The [manual deployment guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.3/docs/gpu-sites.md) describes its settings.
