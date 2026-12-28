# Native Nano CPU correctness checks

[Short checks](../results/native.md) · [Long-context results](../results/native-long.md) · [Harness](../tools/native-parity.mjs) · [Windows and WSL setup](paired.md)

## Ownership of model state

Use the same [compact GGUFs](compact.md) and [direct GGUFs](chain.md) as before. Rebuild the decoder, workers and CPU library together. The [layer filter](../runtime/wan/local-state.mjs) checks for the actual attention normalization weight on each global trunk layer. The compact loader retains this tensor for every assigned layer, including dense layers with no routed experts. A process now allocates target KV tensors, sparse-attention index keys and recurrent state only for its own layers.

| Target process | Attention and index layers | V3 recurrent count | V4 recurrent count |
|---|---|---:|---:|
| Coordinator | None | 6 | 5 |
| W0 | 3, 7 | 6 | 7 |
| W1 | 12, 17 | 6 | 6 |
| W2 | 22, 27 | 7 | 7 |
| W3 | 32, 36 | 7 | 7 |

The coordinator still tracks sequence positions for the hybrid memory API. A callable filtering out all attention layers prevents the engine from applying its default attention allocation. The optional indexer can be absent entirely. The MTP context keeps its own attention and index layer. Position tracking, reset and rollback use the original global layer IDs. Local full-model execution and layouts that retain full weights use their original memory filters.

The worker startup record `RDY2` is 24 little-endian bytes. Its fields are a four-byte magic, 32-bit routed count, 32-bit context capacity, 32-bit CPU profile code and 64-bit allocated context bytes. The decoder identifies its own target and head allocations separately. This accounting uses the engine's context buffers. It excludes weight mappings, compute scratch and process overhead. Expert-only workers retain `RDY1`.

## Native arithmetic

Windows loads the locally compiled `moenet-cpu.dll` explicitly for CPU segments and the MTP verifier. The Linux worker links its CPU implementation statically. Both use the pinned GGML CPU sources and the `nano-avx2-v1` profile, targeting x86-64 with AVX2, FMA, F16C and BMI2. An unsupported CPU must use another appropriate build. The existing Vulkan path remains available for GPU workers. Its numerical results are outside this CPU profile.

The [CPU source patch](../runtime/wan/cpu-source.mjs) checks the four pinned source files before changing them. It preserves explicit SIMD intrinsics, fixes equal-score expert selection to prefer the lower index and replaces platform-specific scalar math for the relevant nonlinear operations. The [shared math functions](../runtime/wan/cpu-math.h) use fixed-order binary64 intermediates with binary32 results. Windows uses MSVC precise floating-point mode and Linux disables implicit FP contraction. The CPU reference switch in the decoder and workers remains enabled for MTP.

Regenerate the local control when moving to this profile. Reports from the earlier engine remain readable offline. The compact segment hello reserves byte 15 for the segment version and the direct chain hello uses version 2 at byte 4. A stale endpoint or mismatched context fails initialization. The handshake identifies compatible software conventions and supplies no attestation.

## Reproduce without benchmarking

From PowerShell 7 at the repository root with the verified model cache, split layouts, native build tools and Ubuntu-D installed, run the commands individually. The Windows and WSL builds use one compiler job by default.

~~~powershell
& ./runtime/wan/build.ps1 -Jobs 1
wsl.exe -d Ubuntu-D --exec bash -lc 'NODE=$HOME/.nvm/versions/node/v22.21.1/bin/node JOBS=1 nice -n 15 bash runtime/wan/build-wsl.sh'
& ./tools/cpu-math-test.ps1
npm.cmd run native:parity -- --segment-only --trace
npm.cmd run native:parity -- --probe-recovery
npm.cmd run native:parity -- --compact
~~~

The harness uses one thread by default. It validates the pinned manifest and file sizes in an already verified cache, avoiding multi-gigabyte rehashing, staging and eager model prefetch. Use the regular verified loader for new or untrusted files. The local model closes before mixed execution begins. Windows runs the coordinator, MTP head and workers 0 and 2. WSL runs workers 1 and 3 natively. Process pipes carry residuals through the assigned graph, with one request at a time. This isolates engine behavior from WAN conditions. No throughput or latency data is reported.

The default run checks a four-token completion. `--compact` exercises V3, where block 11 stays on the coordinator. `--probe-recovery` selects a 14-token completion and checks forced draft acceptance of 0, 1, 2 and 3 tokens. Add `--out` with a new filename to retain JSON. `--segment-only --trace` uses a three-row synthetic input on the same W1 shard and compares both native implementations. Debug fingerprints are collected only for this synthetic check. Always use trusted operators and public fixtures.

Use `node --test --test-concurrency=1 test/native-state.test.mjs` to validate the short checks without loading any weights.

## Long-context regression

Use `npm.cmd run native:long:check` to audit the [saved result](../results/native-long.json) offline. The checker needs only Node and the repository files. It rechecks the prompt, local and distributed outputs, layer assignments, per-worker sweep counts, state allocations and every speculative decision. To audit a new result, pass its path after `--`.

For a fresh correctness run, use the same verified cache and builds as above. The [public handover](../tools/paired-long.json) has 2,174 tokens. Its final two prefill batches begin at positions 2,048 and 2,112. The test therefore exercises contexts beyond the 2,048-key indexer threshold in a 4,096-position window. It covers all 48 generated positions of the original regression, including both earlier token differences. The full model runs greedy inference first. The distributed target then verifies proposals from the MTP head at depth three. No warmups, repeated samples or network shaping are requested.

~~~powershell
npm.cmd run native:parity -- --long --threads 2 --save-reference .cache/long-control.json --out .cache/long-mixed.json
npm.cmd run native:long:check -- .cache/long-mixed.json
~~~

Choose new output names for each run. If the mixed pass is interrupted after the local control is saved, resume with the following command.

~~~powershell
npm.cmd run native:parity -- --long --threads 2 --reference .cache/long-control.json --out .cache/long-retry.json
~~~

The reference is used only for comparison. Reuse checks the prompt, pinned model and MTP IDs, native decoder and library hashes, thread count, arithmetic profile and window size. It assumes trusted local files. To exercise the compact layout separately, add `--compact` and choose a new output name. Long mode excludes synthetic probes and operation tracing. It extends cold-worker deadlines and reports prefill milestones to stderr. The recorded comparisons cover committed tokens and SHA-256 hashes of full FP32 target logits. They exclude timing data, rejected tails' logits and intermediate activations.

## Progressive context checks

[Results](../results/native-stages.md) · [4,096 tokens](../results/native-stage-4096.json) · [8,192 tokens](../results/native-stage-8192.json) · [16,384 tokens](../results/native-stage-16384.json) · Run `npm run native:stage:check` to check all three stages offline.

The `--stage` option chooses an **actual prompt length**. Each request uses the direct V4 layout, the smallest supported power-of-two window that also holds 16 output tokens, and a fresh Windows greedy reference unless `--reference` is provided. The coordinator and four workers use the same window. W0 and W2 run on Windows, W1 and W3 in Linux under WSL2. The Windows decoder and native workers need the builds above.

The [fixture](../tools/native-long.mjs) extends the public handover with numbered inspection entries before dispatches 22 and 45. This separates the original three recovery words. The model receives the full text from position zero. The decoder tokenizes it and checks the requested token count before prefill. The supported lengths are 4,096, 8,192, 16,384, 32,768, 65,536, 131,072, 262,144, 524,288, 1,000,000 and 1,048,560. The last leaves exactly 16 positions in the 1,048,576-position window.

Each 64-token prefill batch already computes the last row's logits. The decoder records the prefix length, greedy prediction and SHA-256 of that complete FP32 logit vector without adding a token, branching or changing the KV cache. The final checkpoint also supplies the first generated token. The other checks cover all remaining committed tokens, verified MTP prefixes, corrections, worker positions and state ownership. An increasing prefill count renews the staged request deadline. There is no automatic escalation to larger runs.

To check one stage from PowerShell 7 at low priority, choose fresh output paths. This example sets idle priority inside a child shell.

~~~powershell
pwsh -NoProfile -Command {
    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = [System.Diagnostics.ProcessPriorityClass]::Idle
    node tools/native-parity.mjs --threads 2 --stage 16384 --save-reference .cache/control-16384-repeat.json --out .cache/mixed-16384-repeat.json
    exit $LASTEXITCODE
}
if ($LASTEXITCODE -eq 0) { npm.cmd run native:long:check -- .cache/mixed-16384-repeat.json }
~~~

If the worker pass is interrupted, replace `--save-reference` with `--reference` for that stage and use a fresh output path. Saved controls are tied to the actual input digest and length, decoder build, CPU profile, model identifiers, window, thread count and output cap. The original `--long` check remains a separate 2,174-token regression with 48 generated tokens.

The [vocabulary record](../results/native-stage-vocab.json) covers input size and admission only. To regenerate counts, compile the vocabulary helper using `./tools/token-window.ps1`, then run `node tools/stage-vocab.mjs --out .cache/stage-vocab.json`. This reads the existing local GGUF vocabulary and creates no model context. The [offline tests](../test/native-stages.test.mjs) compare all nine generated prompt digests against the saved counts.

### Limits of large windows

At 1,048,576 positions the current buffers alone require 10 GiB of target attention and index state across the four workers, about 71.5 MiB of recurrent state, and 1.25 GiB for the separate head. Mapped weights, process overhead and attention scratch add to this. The CPU attention path still materializes dense scores with a sparse mask, so memory and compute grow substantially with history. Confirm headroom separately before running a larger stage. A vocabulary count, a large allocation or a short request at an advanced position does not verify full-history parity.
