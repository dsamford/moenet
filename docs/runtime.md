# Running Moenet Phase 0

[Measured runs](../results/README.md) · [Model design](00-nano.md) · [Worker ABI and builds](../runtime/native/README.md)

For full-model distributed generation see the [integrated WAN driver and graph audit](wan.md). The two original controls below remain available.

| Entry point | Work in one request | What qualifies as mixed |
|---|---|---|
| [text.mjs](../runtime/text.mjs) | Tokenize, prefill and stream a whole response from the local Nano GGUF using llama.cpp. Split contiguous blocks across Vulkan devices. | The requested AMD and NVIDIA adapters own trunk blocks in the requested order. The scheduler reports both IDs in the same graph during this request. |
| [bench.mjs](../runtime/bench.mjs) | Run the router, ten selected experts, projection and shared path at one MoE site with official checkpoint data. | Both vendors return useful results in the same forward pass, both report GPU time and all outputs pass the CPU tolerance check. |

The expert workers run independently of llama.cpp. A mixed text run tests block placement. A mixed site run tests parallel work inside one MoE layer. The current implementation uses local plaintext processes and fixed public inputs. It has no remote worker listener, privacy protocol, attestation or volunteer deployment.

## Reproduce on Windows

Run from the project root in PowerShell 7 with Node.js 22 or newer. There are no npm dependencies. Existing reports are protected against overwrite. Change the output names on repeat runs. The model and native builds are excluded from source control.

### Text generation

The [Windows setup script](../runtime/install-llama.ps1) checks the archive digest for [llama.cpp b13735](https://github.com/ggml-org/llama.cpp/releases/tag/b13735). On other platforms provide an equivalent Vulkan build using `--server PATH`. Placement evidence depends on this build's diagnostic format.

~~~powershell
& .\runtime\install-llama.ps1
$modelDir = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$model = Join-Path $modelDir 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
node runtime/text.mjs --list-devices
~~~

This machine already has the verified GGUF at that location. To fetch it on a fresh machine, use [download_gguf.py](../tools/download_gguf.py) with curl and a regular Python 3.11+ installation. The Windows Store build may redirect AppData. The following uses a local Python managed by uv. Allow at least 28 GB of disk space.

~~~powershell
& (uv python find 3.12) tools/download_gguf.py --dir $modelDir
~~~

The downloader persists completed ranges, checks the full length and SHA-256, and keeps the Mistral license alongside the model. The benchmark accepts a user-specified path, checks the header and requires the NemoChonk architecture, 40 blocks and an embedding width of 3,072 in the server logs. For an independently supplied model verify its digest separately. The [Unsloth IQ2_XXS conversion](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf) is a distinct artifact from the original checkpoint.

~~~powershell
$base = @('--model', $model, '--ctx', '1024', '--threads', '8', '--predict', '128', '--reasoning-budget', '0', '--show-text')
node runtime/text.mjs @base --mode cpu --runs 3 --out results/local/short-cpu.json
node runtime/text.mjs @base --mode nvidia --gpu-layers 4 --runs 3 --out results/local/short-nvidia.json
node runtime/text.mjs @base --mode cpu --runs 2 --prompt-tokens 512 --out results/local/sized-cpu.json
node runtime/text.mjs @base --mode nvidia --gpu-layers 4 --runs 2 --prompt-tokens 512 --out results/local/sized-nvidia.json
node tools/compare-text.mjs results/local/short-cpu.json results/local/short-nvidia.json
~~~

Add `--lesson` to the 512-token workload for a longer response likely to reach the generation limit. The short task permits an early natural stop. Always compare the measured input and output lengths, finish reason and visible answer before drawing a speed conclusion. A capped response is useful for throughput measurements and may be incomplete.

~~~powershell
# Larger offload sample. Confirm GPU headroom first.
node runtime/text.mjs @base --mode cpu --runs 3 --prompt-tokens 512 --lesson --out results/local/lesson-cpu.json
node runtime/text.mjs @base --mode nvidia --gpu-layers 26 --runs 3 --prompt-tokens 512 --lesson --out results/local/lesson-nvidia.json
node tools/compare-text.mjs results/local/lesson-cpu.json results/local/lesson-nvidia.json
~~~

[compare-text.mjs](../tools/compare-text.mjs) checks the recorded model name and size, engine, workload settings, visible completion evidence, measured lengths and finish reasons. It reports text equality when saved. It assumes the same verified artifact was used. Decode rates are weighted by server decode duration. End-to-end rates include every generated token and request wall time.

- `--mode auto` prefers one AMD and one NVIDIA adapter with proportional split weights from reported total memory. A single enabled vendor is eligible when alone. An explicit GPU mode fails if its required devices are unavailable. CPU is explicit.
- Check real free VRAM before choosing the split. Windows Vulkan budgets can differ from physical free memory. The default requests all layers and fitting is disabled. Use `--gpu-layers N` for partial residency or `--cpu-moe N` to keep expert weights in the first N blocks on CPU. The output stage can count toward requested layers. Read `placement.trunkLayerCounts` for each measured request.
- The first call starts with a fresh server process. The OS file cache can be warm. Later calls reuse the server with prompt caching disabled. The model runs offline on an authenticated loopback port for the benchmark lifetime. Only visible output is retained with `--show-text`.
- Each call uses greedy decoding, seed 42, low reasoning effort and MTP off. Request wall time includes prefill and streaming. Warm throughput divides total generated tokens by total warm wall time. Decode throughput comes separately from the server. First generated chunk can precede first visible text. Chunk gaps are streaming measurements and may span multiple tokens. Template calibration is outside request timing.

### Expert site

The [fixture fetcher](../runtime/fetch-experts.mjs) downloads about 96.4 MB of tensors for a fixed public route from the [original Mistral checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18). It checks tensor ranges, shapes and pinned hashes and saves the license. Skip fetching if the verified fixture is already present. Use `--weights DIR` for the original local consolidated checkpoint and index. A GGUF cannot supply those tensors.

~~~powershell
node runtime/fetch-experts.mjs
& .\runtime\d3d11\build.ps1
& .\runtime\native\build.ps1
node runtime/bench.mjs --list
node runtime/bench.mjs --mode matrix --runs 30 --warmup 3 --out results/local/matrix.json
node runtime/bench.mjs --mode matrix --api d3d11 --runs 10 --warmup 2 --out results/local/d3d11.json
node runtime/bench.mjs --mode cross-api --runs 30 --warmup 3 --out results/local/dual.json
node runtime/bench.mjs --mode cross-api-reverse --runs 30 --warmup 3 --out results/local/dual-reverse.json
node --test tools/feasibility.test.mjs test/*.test.mjs
~~~

DirectCompute uses the Windows SDK and Visual Studio C++ toolchain. The native Windows script builds CUDA. See the [native guide](../runtime/native/README.md) for ROCm/HIP and optional CUDA on Linux. The coordinator prefers HIP for AMD and CUDA for NVIDIA, then falls back to available DirectCompute adapters during discovery. It can combine backends in the same process tree. A running placement never silently replaces a failed GPU with CPU. Matrix mode records unavailable cases as skipped. The two cross-API controls use CUDA and DirectCompute on NVIDIA and cannot qualify as mixed vendors.

[prepare](../runtime/experts.mjs) binds one set of resident experts to persistent workers. For the public fixture, invoking `session.forward()` uses two deterministic 3,072-element pre-normalization residuals. For a caller-supplied row, pass its shortcut to `prepare(bank, devices, shortcut)` and both inputs to `session.forward({shortcut, ffnInput})`. Close the session in a finally block. Re-admit a new routing set with a new session and full local weights.

The CPU computes the biased top-10 selection and unbiased combination weights. A two-worker run assigns alternating ranks to the two queues, launches both queues concurrently, then gathers all ten outputs in router order. The host computes the output projection and shared branch. Workers use unpacked FP32 tensors, 24 MiB per expert. Preparation and a reference pass precede measured iterations. The reported site wall time includes host work and IPC, excludes post-run numerical comparison, and is expressed in milliseconds per row. Per-worker device times sum that worker's kernels and can overlap. Numerical checks include warmups, each expert and the combined result. The allowed absolute difference is `1e-4 + 1e-3 * abs(reference)`.

## Qualifying a real pair

Use a system with two active, supported GPUs and sufficient memory. No device configuration changes are part of the harness. The example assumes AMD is Vulkan1 and NVIDIA is Vulkan0. Verify IDs first. The split values are relative weights. Adjust both orders to the measured capacity of that machine.

~~~powershell
node runtime/bench.mjs --mode mixed --runs 30 --warmup 3 --out results/local/amd-first.json
node runtime/bench.mjs --mode mixed-reverse --runs 30 --warmup 3 --out results/local/nvidia-first.json
node runtime/text.mjs @base --mode mixed --devices 'Vulkan1,Vulkan0' --split '2,39' --runs 3 --out results/local/text-amd-first.json
node runtime/text.mjs @base --mode mixed --devices 'Vulkan0,Vulkan1' --split '39,2' --runs 3 --out results/local/text-nvidia-first.json
~~~

For each expert order require `mixedVerified: true`, positive GPU timing and five consumed experts per device. For each text order inspect the per-request layer counts, GPU order and `mixedGraphScheduled`. Scheduler traces show graph placement. Separate device profiling is needed for kernel times and cross-device transfer costs. Compare output quality against the same GGUF control and repeat under controlled host load before qualifying either order. Keep all runs internal under the [model experiment constraints](00-nano.md).
