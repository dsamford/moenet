# Windows CUDA coordinator experiment

This experiment moves the decoder and MTP model onto the same NVIDIA card as the native Windows segment worker. The Linux workers can continue to use HIP. The default coordinator still uses Vulkan.

The decoder runs the target model on the pinned llama.cpp CUDA backend. The MTP graph uses native Q8_0 input and output projections with INT8 matrix products. The input node normalizes each token and its preceding hidden state. The output node selects the two highest scores on the GPU and copies just the winning token and integer confidence margin to the host. The normalized hidden state still travels through llama.cpp for the next proposal. Attention, indexing and MoE operations remain in the CUDA graph. The target alone accepts a draft, corrects the first rejected position and supplies output hashes.

The draft loader skips five tensors now owned by the native path so the embeddings and output weights are loaded once for that sidecar. The planner allows an extra 96 MiB on the coordinator for temporary allocations and CUDA graphs. It considers every supported layer split under the available VRAM on each card. During pipelined prefill the decoder queues a draft-model commit, lets the next head and ordered pipe work proceed, and drains pending GPU work before reusing the backing data. Decode and rollback remain ordered.

## Build the Flash coordinator on an RTX 5090

Use x64 PowerShell 7, VS 2022 C++, Ninja, CMake and a full CUDA toolkit with cuBLAS. The source build targets SM 120 and has been compiled with CUDA 12.9.41. The worker-only CUDA redistributable lacks cuBLAS. Keep the pinned b13735 source archive in `.cache/llama-src-b13735.tar.gz`. The build checks its SHA-256, stages a clean source tree and prints its six-file decoder directory. No GPU or model is needed to compile.

```powershell
pwsh -NoProfile -File runtime/wan/build-flash.ps1 -CudaCoordinator -Jobs 4
$env:Path = "$env:CUDA_PATH\bin;$env:Path"
```

Use the printed path as `decoderBin` in the Windows site's private configuration, with `"coordinatorBackend": "cuda"`. Select `"draftKernels": "ggml"` for the regular CUDA graph or `"draftKernels": "native-q8"` for the on-device input and output projections. Both use the same target and verification code. Leave the Vulkan device probe and native worker in `bin`. See [package selection and verification](flash-packages.md#optional-windows-cuda-coordinator).

For edits in the same checkout and toolkit, add `-ResumeStage fc-0123456789` using the actual stage name under `.cache`. Only reuse an idle build directory. Use a fresh stage for a release, a changed toolchain or a source tree with removed files. Omitting `-CudaCoordinator` builds the separate Flash Vulkan decoder using the pinned Vulkan dependency.

The Flash build selects 5,632-wide inputs and block 52 from the same geometry as the decoder. It adds the eight-head CUDA indexer for contexts past 2,048 positions. Test both a short prompt and a longer prefix. A short prompt alone never exercises this dispatch. In native mode check the report's `cudaDraftStats`. Input rows should equal confirmed synchronization rows plus output proposals. Local warm-up rows are cleared before each request.

For an independent projection check, compile `runtime/backend/cuda/draft/build.ps1 -Flash` with the standalone checker's CUDA 13 toolkit. After checking GPU availability run the printed `check.exe` with the Flash MTP GGUF and CUDA device index. This verifies the projection kernels only. Use the distributed trial for output quality and network timing.

## Build and check Nano on an RTX 5090

Use PowerShell 7 on x64 Windows with Visual Studio 2022 C++ and Ninja, CMake, a full CUDA toolkit including cuBLAS, and the normal [native worker setup](native-windows.md). This coordinator build targets SM 120. The full toolkit tested for it was CUDA 12.9. Keep the native worker, CPU plugin and Vulkan device probe in `.cache/wan-engine`. Keep the model, sidecar and segment cache in the usual local model directory. The new decoder goes into `.cache/cuda-coordinator/bin` separately from the Vulkan decoder.

```powershell
pwsh -NoProfile -File runtime/wan/build.ps1 -CudaCoordinator -Jobs 4
$env:Path = "$env:CUDA_PATH\bin;$env:Path"
node tools/cuda-lab/verify.mjs
node tools/gpu-cli.mjs report --state results/local/alpha12/native-mtp
node tools/gpu-cli.mjs report --compare --state results/local/alpha12/native-mtp
```

The check uses one real routed block plus the spine and MTP weights. It feeds a synthetic 2,112-token prompt in 16-row batches at pipeline depth 12, repeats fixed-4, exercises the cost policy and replays a prefix with rejection. It compares token IDs, checkpoint choices, logit digests and replay results with overlap off and on. It contacts no remote peer. Do not use this partial model to estimate answer quality or WAN speed. The CLI reads the last two local reports by default, which may have different warm-up or reuse status.

For a source-built server, select `--backend native` and set the environment in the process that launches the coordinator.

```powershell
$env:MOENET_COORDINATOR = 'cuda'
$env:MOENET_CUDA_DRAFT = 'native-q8'
$env:MOENET_CUDA_OVERLAP = '1'
```

Use `MOENET_CUDA_OVERLAP=0` for serial prefill. Overlap requires a pipeline depth above one. Use `MOENET_CUDA_DRAFT=ggml` to isolate the draft projection change on CUDA, or `MOENET_COORDINATOR=vulkan` for the original backend. The CUDA path checks the card's PCI address, the decoder's binding and its draft mode. On-device counters verify that each committed and proposed row ran the input projection and each proposed token ran the output projection. The released bundles do not contain this coordinator.

## Compare full sessions

Use the [resident trial harness](../tools/cuda-lab/TRIAL.md). Keep the control's model and prompt, CUDA/HIP/HIP INT8 workers, 16 rows, pipeline 12, head return, fixed-4, 16,384 input and 4,096 generated tokens. Leave placement automatic. The historical controls used 9/9/10. The comparison groups results by observed split and suppresses a combined speed delta when placement differs. Prime the resident chain first. Save the full private request JSON from each subsequent run. The shared telemetry reports omit the output tokens and cannot replace these files.

```powershell
node tools/cuda-lab/compare.mjs results/local/alpha12/fixed34-abba
node tools/cuda-lab/compare.mjs results/local/alpha12/fixed34-abba cuda-a.json cuda-b.json
```

### Isolate target arithmetic from draft prediction

Two identical outputs for the same prompt are one quality observation. Report repeatability and word-count failures separately. To investigate a changed answer, first check the earliest different prompt hash, output hash and token. The first output comes from the final prefill row, before any proposal.

Ordinary `--replay-prefix` recomputes the target on the recorded inputs, including rejected guesses, but skips MTP predictions. Add `--shadow-draft` when building a tape to exercise the drafter and its cache rollback. Its actual guesses go to `diagnostic.shadowProposals` in the private report. Only the recorded rows go to the target. The prefix contains 4,095 tokens for a 4,096-position diagnostic because prefill supplies the first prediction. The comparison checks the last prediction separately. A forced replay supplies no free-generation quality or speed measurement.

```powershell
node tools/gpu-replay.mjs --history cuda-a.json --prefix 4095 --shadow-draft --out shadow.json
node tools/cuda-lab/replay-compare.mjs cuda-a.json replay-a.json replay-b.json
```

For the Windows source experiment, build both coordinators from the same checkout as described above and in the Windows build guide. Save a copy of each freshly built `moenet-decode.exe` as `moenet-replay.exe` alongside its matching libraries in `.cache/wan-engine` and `.cache/cuda-coordinator/bin`. The separate name lets the probe coexist with the normal decoder. The one-block smoke test below uses the full prompt and 160 recorded positions. Its target omits 27 expert layers, so use it only to test the wiring.

```powershell
node tools/cuda-lab/verify.mjs --replay cuda-a.json
```

To run the complete test, start the Windows CUDA server with `MOENET_REPLAY_LAB=1` in its environment and connect the two original HIP workers in resident, cache-only, tail mode. From another shell run the following with the free-generation report and the enrolled worker ID.

```powershell
node tools/cuda-lab/replay-session.mjs cuda-a.json WORKER_ID
```

This session runs native Q8 on CUDA, GGML on CUDA and GGML on Vulkan. Only the first two keep the target backend constant. Switching the whole coordinator to Vulkan changes target arithmetic as well. The worker route stays resident, with an independent decoder and authenticated pipe per replay. Only the first decoder runs the startup warm-up. Placement stays automatic. If the planner chooses a different cut, the diagnostic stops to prevent a misleading comparison. Results are written to a fresh directory beside the source report. Include the private reports only in local comparisons, since a replay contains prompt-derived tokens.

The first command checks the two original controls. The second requires at least two distinct warm CUDA requests with the same settings, validates proposal recovery and coverage of all 28 blocks, and checks handover quality against the controls. The comparison flags regressions with exit code 2. Inspect the named failing gates even when unchanged. Token and hash repeatability are reported within each backend. Rotate trial order and record CPU load, GPU clocks, memory and link conditions before attributing a speed change to CUDA.

## Standalone draft kernels

Use `runtime/backend/cuda/draft/build.ps1` with the CUDA 13 toolkit used for the standalone checker. Run the resulting `check.exe` with the MXFP4 MTP GGUF path and the CUDA ordinal. The check uses real weights and synthetic inputs for normalization, projection, stable top-two selection and graph replay. The integrated build compiles the same kernels into the CUDA backend using a separate compilation unit with precise division and square root.
