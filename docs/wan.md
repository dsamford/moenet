# Full-model expert offload and WAN simulation

For compact per-host weights, speculative verification and independent TLS workers, use the [distributed decoder guide](speculation.md). This page documents the earlier full-file control and numerical audit.

[Measurements](../results/wan.md) · [Local engine setup](runtime.md) · [Graph patch](../runtime/wan/patch.mjs) · [Worker](../runtime/wan/bank.hpp) · [Experiment driver](../runtime/wan.mjs)

The Phase 0 driver runs the text-only 26.8 GB IQ2_XXS Nano GGUF through llama.cpp. A real graph operation sends the live top-10 route and latent to a worker. The worker's weighted result drives the rest of the network, including subsequent token decisions. The driver can move all 28 routed blocks or a chosen subset. One worker owns the entire routed branch of each assigned block. Consecutive routed blocks depend on one another, so two workers divide the weights but cannot run those blocks concurrently.

The earlier [single-site experiment](../runtime/bench.mjs) uses original Mistral tensors and can split one top-10 group between adapters. The full-model driver instead uses the checkpoint's own quantized matrices and ggml operators. This keeps the quantization aligned with the local control and sends one latent back per row.

## Build on Windows x64

Use PowerShell 7, Node.js 22, CMake, Visual Studio 2022 C++ with the Windows SDK, curl and tar. Follow the [model instructions](runtime.md) first. The script verifies the pinned [b13735 source archive](https://github.com/ggml-org/llama.cpp/tree/b13735), applies a guarded change to the cached graph and compiles the inference library and bank. It uses the corresponding release's server executable and ggml backend DLLs. The files in `.cache/wan-engine` are separate from the stock installation. Rebuild after changing native files and only when this engine has stopped.

~~~powershell
& ./runtime/wan/build.ps1
$model = Join-Path $env:LOCALAPPDATA 'Moenet\models\NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
node runtime/text.mjs --server .cache/wan-engine/llama-server.exe --list-devices
node --test tools/feasibility.test.mjs test/*.test.mjs
~~~

The build is tied to this release's ggml ABI and the benchmark checks the model size and architecture. Use the verified artifact. A size check alone cannot verify its contents.

## Reproduce the experiments

Use fresh output paths. The script rejects an existing report. For longer studies increase `--repeat`, which rotates the order of warm network profiles. Add `--repeat-local` to run another local control after the workers close. In that case the report keeps the two local series separately and pools their warm calls for comparisons. Only fixed public prompts are used. Without `--show-text`, the JSON retains a hash of the visible output.

~~~powershell
# Run an untimed graph audit, including prefill and decode.
node runtime/wan/audit.mjs --model $model --workers CPU,CPU --threads 4 --predict 4 --out results/local/audit-cpu.json

# Full offload at all 28 routed blocks.
node runtime/wan.mjs --model $model --workers CPU,CPU --threads 4 --profiles loopback,fiber,cable --repeat 1 --predict 12 --show-text --out results/local/all-sites.json

# Bound the remote work to two blocks. Allow the short answer to stop naturally.
node runtime/wan.mjs --model $model --workers CPU,CPU --blocks 3,4 --threads 4 --profiles loopback,cable --repeat 1 --predict 64 --show-text --out results/local/two-sites.json
~~~

- `--workers CPU,CPU` starts two independent CPU processes. The local control always runs first on the same patched engine with dispatch disabled.
- `--workers auto` is the default. It chooses one enabled AMD and one enabled NVIDIA Vulkan device if both exist. Otherwise it selects two CPU processes. Use `--workers mixed` to require both GPU vendors explicitly. An unavailable requested adapter is an error.
- `--workers CPU,Vulkan0` alternates block ownership between CPU and one enabled GPU. Explicit `Vulkan1,Vulkan0` and the reverse order are supported. Inspect the inventory and free memory first. Every accelerator holds its assigned quantized tensors in VRAM, about 11 GiB for half the bank on this checkpoint. The integrated Radeon remains disabled on the test host.
- The default numerical reference is CPU. With `--match-devices`, the local reference loads the assigned GPU expert tensors onto those same Vulkan devices. Each matrix override must appear in the model loader evidence. In audit mode the local reference and GPU bank coexist, increasing memory requirements. Start with `--blocks 3,4`.
- Use `--prompt-tokens 512 --lesson --predict 128` to scale the public workload once correctness and host load permit. This is a much longer test. `--worker-threads` defaults to the CPU spine's thread count. Both use passive OpenMP waiting.
- Benchmark exit code 2 flags a different visible answer or an excluded comparison. The JSON is retained. The audit returns 2 on a numerical mismatch. A process, framing, coverage or engine failure aborts the run. Neither tool substitutes a CPU response after a requested GPU fails.

### CPU and Vulkan comparisons

The test host enumerated the RTX 5090 as Vulkan0. These commands reproduce the cross-backend diagnostic and the matched-device controls. The first audit can report a mismatch because it compares a Vulkan worker against a CPU calculation. Review that result independently from the matched controls. Close other copies of this harness before allocating two sets of weights for the audits.

~~~powershell
$hybrid = @('--model', $model, '--workers', 'CPU,Vulkan0', '--threads', '4')
node runtime/wan/audit.mjs @hybrid --predict 4 --out results/local/audit-hybrid.json
node runtime/wan/audit.mjs @hybrid --predict 4 --match-devices --blocks '3,4' --out results/local/audit-pair.json
node runtime/wan/audit.mjs @hybrid --predict 4 --match-devices --blocks '3,4,5,7,8,9,10,12,13,14,15,17,18,19' --out results/local/audit-first.json
node runtime/wan/audit.mjs @hybrid --predict 4 --match-devices --blocks '20,22,23,24,25,27,28,29,30,32,33,34,36,37' --out results/local/audit-last.json
node runtime/wan.mjs @hybrid --match-devices --repeat-local --profiles 'loopback,fiber,cable' --repeat 1 --predict 12 --show-text --out results/local/matched.json
~~~

The text engine records CPU trunk placement even when individual expert tensors are on Vulkan. Inspect the local `placement.referenceTensors` for each override. For distributed calls use `network.workers` and the top-level adapter inventory. The original CPU and Vulkan processes are maintained separately from the additional matched-device controls in the reports.

## Request path

1. The original NemoChonk graph computes the shortcut, router probabilities, biased expert selection, normalized gate weights and projection to 768 dimensions. It keeps attention, KV, the shared branch and output sampling local.
2. The custom CPU operation sends a fixed header and a microbatch of 1–64 rows to the loopback coordinator. Each frame contains a 768-wide FP32 latent, ten int32 expert IDs and ten FP32 weights per row. ID tensors are made contiguous because top-k can be a strided view.
3. The [coordinator](../runtime/wan/transport.mjs) checks the session key and frame sequence, charges upload time, and forwards the frame to the owning persistent process using binary pipes. CPU workers memory-map the GGUF. Vulkan workers copy only the assigned expert matrices. No weights cross this timed link.
4. The bank evaluates both indexed projections with the selected IDs, applies the model's tanh-clamped squared ReLU between them, weights the outputs and sums them in router order. The coordinator checks the response header and finite values and charges download time. The caller consumes the 768-wide result before continuing with the model's original RMSNorm, projection and shared-path addition.
5. The [ledger](../runtime/wan/network.mjs) requires the selected blocks in order for every microbatch. Prefill rows must account for all prompt tokens, and decode must cover the remaining generated tokens after the first. Server startup probes are counted separately. The audit retains the original branch on the identical input and compares every returned scalar with the tolerance `abs(error) <= 1e-4 + 1e-3 * abs(local)`. Generation continues from the worker vector during the audit. The timed path omits this duplicate calculation.

## Network model and interpretation

| Profile | RTT | Client upload | Client download |
|---|---:|---:|---:|
| loopback | 0 ms | unshaped | unshaped |
| fiber | 12 ms | 1,000 Mbps | 1,000 Mbps |
| cable | 30 ms | 25 Mbps | 300 Mbps |
| slow | 60 ms | 5 Mbps | 50 Mbps |
| latency | 30 ms | unshaped | unshaped |
| bandwidth | 0 ms | 25 Mbps | 300 Mbps |

These are test settings. Use `--link 40,10,100` to add a custom link to the selected profiles. Include loopback in every list. The script charges the following delays **inside generation** for a frame containing R rows.

~~~text
request bytes = 16 + R * (768 + 10 + 10) * 4
reply bytes   = 16 + R * 768 * 4
upload ms     = RTT / 2 + 8 * request bytes / (1000 * upload Mbps)
download ms   = RTT / 2 + 8 * reply bytes   / (1000 * download Mbps)
~~~

The 16-byte little-endian header contains the MOE1 tag, sequence number, GGUF block index and row count. The persistent connection's local authentication exchange and worker readiness messages are outside the link budget. At one row per call this is 3,168 bytes up and 3,088 down. Only one call is outstanding. The timer yields through the event loop near each deadline to limit Windows sleep rounding. This consumes scheduler time. Compare the measured `shapedMs` against `propagationMs + serializationMs` to quantify timer overshoot.

The report separates local engine startup and bank preparation from warm requests. It includes measured wall time, first visible chunk, server decode rate, wait times, application bytes, site counts and worker service intervals including local pipe I/O. The first distributed request is a cold loopback control. Compare local to loopback for process overhead, then compare each shaped profile to loopback. Host load may vary across calls.

**Scope and privacy.** All worker processes run on one Windows host. The simulation models application framing and fixed directional delays. It excludes packet headers, packet loss, retransmission, congestion control, internet jitter, competing clients and remote weight provisioning. The coordinator accepts only loopback connections. Latents, IDs and route weights are plaintext inside this trusted experiment. The host retains the original GGUF mapping, so these runs cannot demonstrate a smaller client memory requirement or privacy from a worker. No internet service is opened.
