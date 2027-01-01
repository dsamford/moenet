# Flash trial packages

These text-only trial packages include Node 22, the Moenet CLI and registration server, the Flash commands and native binaries. Keep the separate Nano engine installation for Nano inference. Installing an archive starts no service. Use the same Flash revision at every site. Keep weights, TLS state, prompts and reports outside the installation. After verification, use [automatic placement](#automatic-placement) for both two-site and multi-site sessions.

## Before running a package

1. Get both archive SHA-256 values and the full 40-character Git commit from the trusted operator. Check the archive **before** extracting or running its Node executable. Use `Get-FileHash -Algorithm SHA256` on Windows or `sha256sum` on Linux. Extract into a fresh directory.
2. From inside the package run the verifier with the expected commit. It checks the script and binary inventory, runs a small synthetic CPU check, plans 1,048,576 positions with the example inventory, and checks the CLI. It opens no listener and allocates no GPU.
3. Use the packaged launchers for the remaining commands. On Windows set `bin` and `decoderBin` to the absolute path of the package's bin directory for the default Vulkan coordinator.

~~~powershell
.\bin\node.exe tools\verify-flash.mjs --source COMMIT --smoke
~~~

~~~sh
./bin/node tools/verify-flash.mjs --source COMMIT --smoke
~~~

The Windows x64 coordinator uses the MSVC x64 runtime, Vulkan and the native CUDA worker for SM 120. Linux x64 needs Ubuntu 24.04 or a compatible runtime, libgomp, a Vulkan loader with working device enumeration and a matching vendor runtime for each selected device. The Linux build requires SM 86 and 89, gfx906 and gfx1201, and includes Battlemage G21/G31 support. Install compatible NVIDIA drivers, ROCm and Intel Level Zero plus Intel oneAPI 2026.2, UMF and libhwloc15 as applicable. Only the plugins are bundled. Verify the driver, physical PCI identity, free VRAM and active kernel path on the machine running each card. WSL checks cannot establish hardware support in the lab.

### Offline CUDA checks on an RTX A6000

The RTX A6000 (Ampere SM 86) is a kernel test target. The current Flash site roster does not admit it for inference. On an idle Linux card, verify the archive and run the package smoke check above. Match the PCI address in `nvidia-smi` to `./bin/moenet-segment-native --devices`. Set `GPU` to the corresponding native CUDA ordinal and confirm it offers `matrix`.

~~~bash
set -euo pipefail
check() {
  ./bin/moenet-native-check --backend cuda --device "${GPU:?set the native CUDA ordinal}" \
    --path matrix --threads 2 --no-speed "$@"
}
{
  check --small
  check
  check --flash --small
  check --flash
} 2>&1 | tee a6000-selftest.log
~~~

Require four positive check counts with zero failures, the Flash logit router confirmation in both Flash checks and bit-identical rollback. Report the exact commit, driver, card, free memory, load and results. No weights or enrollment are needed. The [MI50 qualification command](mi50.md#qualify-offline) is specific to gfx906.

### Optional Windows CUDA coordinator

If the verified package includes `bin/cuda`, an RTX 5090 can run the coordinator and MTP on CUDA. Install the CUDA runtime and cuBLAS matching the coordinator build and ensure the registration server can find their DLLs on PATH. The tested CUDA 12.9 build imports `cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll`. Check other builds with `dumpbin /dependents bin\cuda\ggml-cuda.dll` in a Visual Studio developer shell. Keep Vulkan available for device discovery. Use the following fields in the Windows site's private `local.json`, replacing the example paths with absolute paths to the installation.

~~~json
{
  "bin": "C:/moenet/bin",
  "decoderBin": "C:/moenet/bin/cuda",
  "coordinatorBackend": "cuda",
  "draftKernels": "native-q8"
}
~~~

The worker stays in `bin`. The coordinator uses its own six files in `bin/cuda`. Select `"draftKernels": "ggml"` for standard CUDA MTP. To return to Vulkan, point `decoderBin` at `bin` and remove both `coordinatorBackend` and `draftKernels`. No Linux setting changes. Run the offline allocation check before requesting a session. Check the report's `coordinator.backend` and `coordinator.draftKernels`. Package verification checks the file set and compatibility markers. Only a real request tests GPU execution and output quality.

## Automatic placement

**Windows hosts the coordinator.** Use one server and the existing private Nano state directory at each site. Finish any Nano session first. A new coordinator needs OpenSSL 3 or 4 on PATH or Git for Windows. Set `$BIND_IP` to the coordinator's local bind address and `$STATE` to its private state directory. Forward TCP 18442 only to Windows and restrict access to intended peers. Skip startup if the matching server is already running.

~~~powershell
.\moenet.cmd --server --bind "$BIND_IP" --port 18442 --state "$STATE" --peer-links
~~~

**Linux offers capacity.** Use distinct site aliases. The following examples assume one enrolled lab with a [verified local split](#start-with-both-local-copies) and an optional new [qualified MI50](mi50.md#qualify-offline) on another machine. Each operator sets their own private `STATE`. Use separate model and state directories outside the package. On an enrolled worker, reuse its state and omit `--join`, `--port`, `--pin` and `--hostname`.

~~~sh
# Lab with all eligible cards available
./moenet flash connect --site lab --state "$STATE" --model-dir "$SPLIT" --peer-links
~~~

For first enrollment get the Windows host and 64-hex certificate pin over a trusted channel. The example below permits the intermediate worker to fetch its assigned public layers. Read [download permissions](#download-permissions) before enabling it.

~~~sh
# New intermediate worker with one approved GPU and an empty or reusable cache
./moenet flash connect --site middle --state "$STATE" --model-dir "$CACHE" \
  --devices "$VK" --peer-links --fetch-layers --join "$HOST" --port 18442 --pin "$PIN"
~~~

In another Windows shell, use `.\moenet.cmd watch --state "$STATE"` and compare the reported hostname (defaults to site alias) and code independently with the operator. Only then run `.\moenet.cmd approve CODE --state "$STATE"`. Connecting authorizes the pinned coordinator to schedule inference within the worker's limits. Use trusted operators and non-sensitive prompts. Workers see activations. [Direct links](mistral-5-flash.md#direct-worker-links) require `--peer-links` on the server and each participating worker. All consenting workers can learn each other's addresses, including those with standby links. Omit it to stay on the Windows relay. Linux needs no forwarded port.

By default workers offer all supported visible cards and free dedicated VRAM subject to saved caps. Specify `--devices Vulkan0,Vulkan1` or `--exclude-devices Vulkan2` to narrow the offer. A worker can lower its budget with `--vram-limit Vulkan0=14GiB`. The context ceiling defaults to 32,768 total positions. Larger tests require explicit `--max-context N` on each worker, up to 1,048,576.

**Windows starts inference.** Use a private `local.json` with absolute paths. For the [CUDA coordinator](#optional-windows-cuda-coordinator) change only the relevant fields. For stronger identity checks add a `workers` object mapping each site alias to its independently verified enrollment code. Omit `worker`, `approvedFingerprint`, `listen` and `next`.

~~~json
{
  "site": "coordinator",
  "coordinator": true,
  "bin": "D:/moenet/bin",
  "decoderBin": "D:/moenet/bin",
  "modelDir": "E:/flash-split",
  "prompt": "Explain in three short sentences why the sky is blue during the day and red at sunset.",
  "outputTokens": 32
}
~~~

Save the following as `policy.json`. Here `include` requires both workers in order, leaving GPU choice and layer counts automatic. Use `["lab"]` for only the lab. Omit `include` to consider all available offers and allow unused sites to sit out. The final site needs a local split with the tail. Without `format` every link uses float32. To send INT8 over internet links only, replace it with `"formats":{"wan":"int8"}`. See [link formats](mistral-5-flash.md#link-formats).

~~~json
{"context":32768,"rows":8,"format":"float32","include":["middle","lab"]}
~~~

Automatic placement defaults to the [negotiated prompt window](joined-prefill-telemetry.md). Omitting `pipeline` is equivalent to `"pipeline":"auto"`. To cap the window, use a number such as `"pipeline":12`. Flash requires at least two frames. Release a resident route before changing its depth.

Check `flashOffers` for the intended aliases, enrollment codes and GPU counts before running. The coordinator refreshes inventory, plans, provisions and waits for the GPUs to load. Each site independently checks the assignment and fingerprint. No probe or route files need to be exchanged.

~~~powershell
.\moenet.cmd list --state "$STATE"
.\moenet.cmd flash auto local.json --settings policy.json --state "$STATE" --out coordinator.json --wait
~~~

Use a new report path every time. Without `--wait`, the command returns after admission. Follow `flashRun` in `list`. Inspect `completed`, `automaticRoute`, `peerHops`, output quality and rollback before increasing context. Each reporting site saves the shared [run report](gpu-telemetry.md#flash-requests) in `$STATE/reports`. Use `./moenet report --state "$STATE"` to inspect the latest request. Workers keep separate private results in `$STATE/flash-reports`. Repeat with the same policy and ready workers to reuse the loaded route. For a new roster or policy, release each idle worker with `.\moenet.cmd release CODE --state "$STATE"` and reconnect to offer fresh capacity. Worker `--once` exits after one request.

### Download permissions

For the four-site experiment, follow the [Apple Silicon worker guide](https://github.com/dsamford/moenet/blob/main/docs/macos-worker.md) from the matching checkout. Use `"include":["p620","mac","lab"]` to require both intermediate workers and the final lab site. Leave layer counts to the coordinator. The Windows and Linux archives do not run on macOS.

When a single-GPU intermediate permits downloads, its offer includes the number of groups that fit in its cache and the indexes of reusable file candidates. The worker reserves space for metadata and 64 MiB of headroom, then prices new groups at the largest intermediate file size. Cached candidates still require full hash checks. A machine offering several GPUs performs the existing disk check after assignment. No filesystem paths or raw disk sizes are sent.

Local files are the default. Only an **intermediate** worker with `--fetch-layers` can download missing assigned groups via HTTPS ranges from the pinned public Hugging Face revision. Use a private cache on a filesystem supporting hard links with room for the assigned files and at least 64 MiB extra. The worker supplies pinned layout and license metadata, verifies SHA-256 before publication and refuses conflicting files. Verified layers are reusable. Neither the server nor a peer supplies download URLs, credentials or weights. Windows and the final worker must have their required files locally.

## Serve a two-site trial

**Optional manual diagnostics.** For a fixed reviewed route, use the [manual procedure](mistral-5-flash.md#manual-route-diagnostics) instead of `connect` and `auto`. Start the server as above. On a new worker use `./moenet --join "$HOST" --port 18442 --pin "$PIN" --enroll-only --state "$STATE"` and verify the hostname and code before approval. Compare the route fingerprint independently on each site and set `approvedFingerprint` before loading. For more workers see the [outbound relay procedure](mistral-5-flash.md#manual-outbound-relay).

~~~sh
./moenet flash probe local.json --state "$STATE" --out lab.json
./moenet flash plan route.json
./moenet flash verify route.json local.json
./moenet flash load route.json local.json --out load.json
./moenet flash run route.json local.json --state "$STATE" --out worker.json
~~~

Use a fresh report name for each step. The offline load only verifies the local allocation and exits. Wait until `list` shows the enrolled Flash worker as ready with the expected fingerprint. Then use a second Windows shell.

~~~powershell
.\moenet.cmd list --state "$STATE"
.\moenet.cmd flash run route.json local.json --state "$STATE" --out coordinator.json --wait
~~~

The coordinator returns after admission by default. `--wait` follows the request ID until the report closes and exits with an error on failure or incomplete capacity coverage. `list` exposes the latest `flashRun` status. Inspect `completed` in the private coordinator report. Workers normally reconnect with their cards loaded. Wait for all selected workers to be ready before starting a fresh request. `release CODE` disconnects an idle worker without revoking its certificate. Released workers and those started with `--once` need a new invocation.

`probe --state DIR` includes saved VRAM limits. Enrolled runs enforce the tighter of the operator budget and the trial configuration. Use available memory by default. Avoid concurrent launches from different state directories on the same physical card. Cross-enrollment collision detection relies on Linux boot IDs and PCI identities. Each side still checks the actual device and free memory at startup.

## Start with both local copies

Use the same [pinned GGUF and splitter](mistral-5-flash.md) at both sites. If the split already exists, keep it. The four source files occupy about 243 GB and the split takes a further 243.5 GB. The source files are divided by tensor size. A single upstream GGUF part cannot be substituted for a layer. The compact split contains the spine, MTP sidecar, **36** numbered groups, tail and license. Group 1 starts at block 3, group 2 at block 4. Groups include intervening dense blocks. Device assignments can change without rebuilding these files.

~~~sh
node tools/flash-trial.mjs layout SPLIT_DIRECTORY
node tools/flash-trial.mjs audit SPLIT_DIRECTORY
~~~

The first command checks the manifest structure and reports the SHA-256 of its exact bytes. Compare that digest, the source revision and the ordered block list between operators. A different digest requires investigating the split before proceeding. The second command rereads all 40 payload files. A digest alone cannot verify a disk copy. Keep the original split log with the source verification evidence.

Give each local probe its own `modelDir` so the digest travels with the hardware snapshot. Omit that field only for an inventory taken before the model arrives. Follow the [route procedure](mistral-5-flash.md) with the common digest. Assembly refuses a conflicting probe. `verify` reads just the assigned local files and reports local bytes and zero transferred bytes. `run` verifies these files again before opening GPU stages. Neither command fetches weights. A missing or changed file stops startup.

Leave sharing off. Different file hashes must be resolved by checking the pinned revision and the original split. Do not rename an upstream shard to a Moenet layer. A local split on exFAT needs no hard links. The [optional download cache](#download-permissions) does.

## Check actual allocations without a network session

After reviewing the route, set `approvedFingerprint` and run the following on each idle host. This loads the assigned native workers and, on Windows, the actual spine and MTP decoder. It rechecks model hashes, PCI identities, available memory, context, rollback and allocation reports before unloading. It does not bind a network port, contact a neighbour or generate tokens. The test can use most free VRAM. Check peak dedicated and shared GPU memory separately. The output file must be new.

~~~sh
node tools/flash-trial.mjs load route.json local.json --out load-report.json
~~~

## Capacity runs

Use the [staged trial sequence](mistral-5-flash.md) before a full run. Set the final route context to 1048576, eight transport rows, pipeline five and float32. On Windows use `"fillContextFromPrefix": true`, `"outputTokens": 4096` and a single line of raw UTF-8 text large enough to tokenize to at least 1,044,480 positions including tokenizer-added tokens. The limit is 16 MiB. This explicit mode takes the first 1,044,480 tokens, so any test instruction must be within the retained prefix. It rejects short input and requires at least five output positions. Without this option, input is never trimmed to fit.

The coordinator checks checkpoints every 64 prompt tokens and checks that the last one agrees with the first output decision. A full run requires 16,320 checkpoints, actual MTP proposals and all 4,096 outputs. Early EOG preserves a private diagnostic report and returns failure in capacity mode. The normal stopping rule stays active. The final output token is counted once, without a further forward pass. The full window therefore covers 1,048,576 tokens and 1,048,575 evaluated positions. Neither allocation nor a filled window establishes output quality. Check rejection recovery, teacher-forced scores, memory residency and the private per-site reports separately.

## Build both archives

Build the Flash-specific Windows coordinator and native workers using the guides in the repository. Use a clean, reviewed Git checkout and fresh staging folders. Windows needs the DLLs and executables listed in `tools/package-flash.py`. Linux needs the native worker, checker, Vulkan inventory, CPU, CUDA, HIP and SYCL libraries and LICENSE-hip. The packager reuses the existing Node, Vulkan and third-party notice pins from `tools/package-binaries.py`. Point `--cache` at the directory holding `release-deps` and `llama.cpp-b13735`. Python 3.13 is supported.

~~~sh
python tools/package-flash.py --windows WIN_BIN --linux LINUX_BIN --cache CACHE --lock INPUTS.json --record
python tools/package-flash.py --windows WIN_BIN --linux LINUX_BIN --cache CACHE --lock INPUTS.json --out NEW_OUTPUT
~~~

To include CUDA alongside Vulkan, build both Flash coordinators from the same revision. In a Windows x64 PowerShell 7 session with Visual Studio 2022 C++ and a full CUDA toolkit with cuBLAS (tested with 12.9.41), build the extra coordinator with `pwsh -File runtime/wan/build-flash.ps1 -CudaCoordinator -Jobs 3`. Pass its printed output directory as `--coordinator CUDA_BIN` to **both** commands above. The Windows input lock then includes `bin/cuda/moenet-decode.exe`, `llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll` and `ggml-cuda.dll` under the same subdirectory. The packager excludes NVIDIA runtime DLLs and all other build outputs. The verifier rejects partial sets, unlisted DLLs, stale Flash decoders and CUDA backends missing the Flash draft entry points. The Linux binary inventory stays unchanged.

Between commands, compare the recorded digests with the independently tested binaries and check the native sources against the recorded Git revision. Recording an input lock does not establish provenance. The second command rejects a changed lock, revision, dependency or executable. Repeat it into another new directory and compare SHA256SUMS. Extract both archives and smoke-test them on their respective platforms. Package verification, PR readiness, release publication and deployment are separate steps.
