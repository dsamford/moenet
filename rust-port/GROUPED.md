# Grouped CUDA execution and output quality

See the [hardware handoff](NATIVE.md) for other devices and the separate mainline segment host. The [Rust worker](src/cuda.rs) accepts `Kernel::Grouped`, `Direct` or `Auto`. Existing constructors select Direct. The checkpoint example defaults to Auto, which selects grouped execution on SM80+ for supported numerical profiles and native direct execution on the [older devices](cuda-driver/LEGACY.md). Explicit requests fail if unavailable. No changes to the deployed engine or normal CPU CLI.

## Execution

A wave admits only the distinct experts that fit together. Sorting a separate list of job indices by expert leaves cache access, routing, weights and the top-10 reduction in reference order. The [descriptors](cuda-driver/src/grouped.rs) name original input and output slots. The down projection reads the hidden vector of the same job. The driver checks that output slots are unique and dense and rejects missing inputs, foreign buffers and incompatible matrix layouts. Unused lanes participate with valid duplicated inputs and never store. [Retiling](cuda-driver/src/retile.ptx) converts a quantized weight matrix once per upload. Sixteen rows share a tile for each block of 32 inputs. Packed codes and scales occupy the original number of bytes. Staging a Flash Q8_0 matrix takes 11,698,176 bytes of reusable scratch, counted against the budget. Reloading an evicted pair incurs conversion again.

| Contract | Native execution | Numerical requirements |
| --- | --- | --- |
| CUDA MXFP4 and Q8_0 | [INT8 MMA](cuda-driver/src/group_mma.ptx), 16 output rows per warp, up to eight jobs per expert. Four K blocks in flight. | Expand signed MX codes or load signed Q8 weights. Multiply by packed INT8 activations. Scale each exact INT32 dot of 32 terms and preserve the ordered FP32 FMAs. |
| MXFP4 checkpoint, GGML arithmetic | [Eight partial sums per job](cuda-driver/src/group_ggml.ptx), one or two jobs per expert. | A full-block dot would change the FP32 reduction. A diagonal operand keeps each four-byte partial in its own MMA column. Share the same matrix fragment across two jobs. Preserve CPU packing, activation and reduction order. |
| CUDA FP16 weights | [Grouped reads](cuda-driver/src/group_half.ptx) on up to eight jobs. Use direct when all experts are distinct. | The fork takes FP32 activations and performs lane-local FP32 FMAs and ordered warp sums. Narrowing activations for FP16 MMA changes the contract. |

The integer kernels use `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`. CUDA 13.2.51 assembled the module for SM80 and SM120. SM120 disassembly contains `IMMA.16832.S8.S8` in both grouped quantized kernels. The final native loop has four such instructions and no spills. The 5090 runs driver-JIT PTX. Offline assembly alone does not demonstrate hardware execution, speed or utilization. There is no NVFP4, FP16 tensor-core or fully GPU-resident model claim here.

## Validation

Windows x64, Ryzen 9 9950X3D, 32 logical processors, physical RTX 5090 device 0, SM120, driver 610.88. Rust 1.97.1 release, native CPU target, all features. The local port was tested over `b29265ecdd7b9a0e8cfca670478910af71622c87`. The unrelated pipeline files were left alone. The [CUDA test adapter](tests/native/CUDA.md) uses unchanged fork sources compiled for SM120a with nvcc 13.2.51 and MSVC 14.44.35207. The checkpoint reference used the unchanged b13735 CPU backend. Source, binaries and raw output are recorded locally under `results/local/rust-pt9/`, `results/local/rust-pt10/` and `results/local/pt10-*/`.

Both Rust kernel paths matched the fork across 18 [edge fixtures](tests/native/vectors.json). For each model and format, shapes (rows, jobs per row, experts) were (8,8,15), (16,10,10) and (16,1,1). These cover partial groups, two full tiles per expert, and highly repeated experts. All 3,317,760 binary32 comparisons passed, counting both Rust arms. GPU activity reached 28% before one fork launch. That attempt stopped, and the FP16 set was rerun. The standalone [driver tests](cuda-driver/src/precision_tests.rs) also exercise INT8 and FP16 extremes. The edge tests establish operator parity only. No whole Q8_0 or FP16 checkpoint was tested.

[Verus checks](gpu_bounds.rs) bound groups and signed dot prefixes and relate MMA coordinates to their inverse. The [trace helper](trace_tile.rs) bounds a contiguous tile, its exact vocabulary and byte counts, and guarantees progress. The executable [harness](check.rs) enumerates all 128 coordinates, 695,520 legal group spans and 65,536 prefix/width pairs in a 4,096-position window. Floating point, PTX, the driver, the LRU and model quality remain outside the proof.

The [attention test](src/mixer.rs) populates 4,113 physical KV and index rows in uneven tiles, compares selection to stable full sorting and checks against independent two-head scalar expectations. There are 17 probes per arithmetic profile including the 2,048 transition, the 4,096 boundary and replacement of seven rejected rows. All 34 selections and 68 output bit checks passed. This is a CPU fixture.

### Full checkpoints and output quality

The two pinned MXFP4 checkpoints used a 256-token original passage with BOS. The CPU fork produced every vocabulary row for both models. The hybrid decoder used 16 rows per call, eight host threads and 16,384 MiB for CUDA cache and scratch. Routing, non-expert work and the head stayed on CPU. The test reused the prior verified shard hashes. The tested trace executable had SHA-256 `298cd9d07052b5072af19807f0b5fe3f71f58f1fac89c45a67443eb05deab60f`. Later layout guards, host copy removal and legacy selection changes are outside that trace. Subsequent operator tests cover the updated worker.

| Scored positions | Exact logits | Next-token hits, top 1 / top 5 | Mean NLL (nats) | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Nano 256 | 67,108,864 / 67,108,864 | 116 / 186 of 255 | 2.419513 | 11.2404 |
| Flash first 47 only | 12,320,768 / 12,320,768 | 15 / 28 of 46 | 3.266503 | 26.2195 |

The Flash GPU trace was interrupted during the fourth tile. Only its first 47 complete rows and the matching oracle prefix were extracted and scored. The partial row was excluded. A complete 256-row Flash comparison and a 4K checkpoint run are still required. The different lengths preclude comparing the models from this table.

Nano dispatched 71,680 jobs in 48,901 groups with 12,034 pair uploads. Perplexity was 18.3764 on the first 85 targets and 11.3462 on the last 85. Token 18677 (` blue`) appears at positions 12 and 141. Both implementations assigned it rank 6 and probability 0.02223 at the later mention. The [scorer](tests/quality.mjs) checks every logit including signed zeros and the final prediction. Ties favor lower token IDs. Perplexity is exp(mean negative log likelihood) on the observed next tokens. This teacher-forced smoke test measures agreement and preserves observed errors. It is too small to establish general answer quality.

## Reproduce

Follow the [fresh build instructions](CUDA.md#reproduce-on-windows-x64) and [fork CUDA adapter guide](tests/native/CUDA.md). Use Node 22+ and new output directories. Set `$bin`, `$id`, `$cargo` and `$oracle` as in the CUDA guide.

```powershell
node --test rust-port/tests/quality.test.mjs rust-port/tests/grouped-bench.test.mjs rust-port/tests/contention.test.mjs
$bench = @('--rust',"$bin/cuda_experts.exe",'--oracle',$oracle,'--device','0','--dtype','all')
node rust-port/tests/grouped-bench.mjs @bench --edges --out "results/local/$id-edges"
node rust-port/tests/grouped-bench.mjs @bench --wait 40 --rounds 2 --repeats 20 --out "results/local/$id-quiet"
```

For checkpoint comparisons use the [CPU adapter](tests/native/README.md) as `$cpuOracle` and unchanged CPU backend as `$cpuDll`, with the matching libraries on the process PATH. Set `$files` to an array containing Nano's one GGUF or all three Flash GGUFs in order.

```powershell
cargo +1.97.1 build @cargo --bin moenet-reference
$tokenizer = Join-Path $env:CARGO_TARGET_DIR 'release/moenet-reference.exe'
$family = if ($files.Count -eq 3) { 'flash' } else { 'nano' }
$action = if ($family -eq 'flash') { 'flash-logits' } else { 'logits' }
$tokens = node rust-port/tests/quality.mjs prepare --tokenizer $tokenizer --vocab $files[0] --rows 256
if ($LASTEXITCODE) { throw 'Tokenizer failed' }
$ref = "results/local/$id-$family-ref.f32"
if (Test-Path -LiteralPath $ref) { throw 'Use a fresh run ID' }
$env:MOENET_TRACE_PASSES = '1'
& $cpuOracle $action @files $tokens $ref $cpuDll 8
if ($LASTEXITCODE) { throw 'Reference failed' }
$env:MOENET_CUDA_ROWS = '16'
$env:MOENET_CUDA_KERNEL = 'grouped'
$dest = "results/local/$id-$family-grouped"
node rust-port/tests/cuda-trace.mjs --rust "$bin/cuda_trace.exe" --oracle-f32 $ref --family $family --mode local --device 0 --budget-mib 16384 --threads 8 --tokens $tokens --passes 1 --out $dest -- @files
if ($LASTEXITCODE) { throw 'Replay failed' }
node rust-port/tests/quality.mjs score --ids $tokens --oracle $ref --candidate "$dest/trace.f32" --probe 141
```

For a 4,096-position run, change `--rows` and reserve 8 GiB for one pass per side. `MOENET_CUDA_ROWS` ranges from 1 to 16 and defaults to 1. `MOENET_CUDA_KERNEL=direct` retains the direct control for a P40 or Quadro RTX 6000. All process and stream modes accept the same tile controls. Preserve forced tokens, ordering, checkpoint identity and context. Hashing touches the files before replay.

## Timing boundaries

The [three-way harness](tests/grouped-bench.mjs) rotates process order and reverses paired rounds, pins all processes to the monitored GPU, hashes fixtures and binaries, checks dispatch counters and complete outputs and records load, first call and warm distributions separately. Strict timing requires three consecutive one-second CPU readings at or below 35%, at most 10 percentage points of background spread, child intervals at or below 75%, and GPU activity at most 20% with room for the fixture and 2,560 MiB of headroom. Use `--allow-loaded --wait 3` only for diagnostics in a separate output directory. Timing covers a synchronous projection pair including host dispatch, transfers, synchronization and readback. Context creation and uploads are separate. No disk-cold or end-to-end token speed claim follows from these timings.

## Loaded comparison on the 5090

The first timing attempt timed out before executing a pair. The lowest of 40 background CPU samples was 97.1%. A separate diagnostic used `--allow-loaded --wait 3 --rounds 2 --repeats 20` under the same build conditions as the edge checks. It produced **2,488,320 exact binary32 comparisons** across all 24 trios. **Zero trios qualified for timing.** CPU use during the processes ranged from 89.2% to 100%. Other builds and model validation were active. See `results/local/pt10-strict/` and `results/local/pt10-loaded/` for the private recordings, including first calls, uploads and p95.

Each entry is the arithmetic mean of the two warm medians in microseconds. Each row routes to ten experts. One-row tests draw from ten experts and eight-row tests draw from twelve. All controls use the same input bytes.

| Model | Type | Rows | Grouped Rust | Direct Rust | Unchanged fork |
| --- | --- | ---: | ---: | ---: | ---: |
| Nano | mxfp4 | 1 | 150.6 | 131.8 | 185.3 |
| Nano | mxfp4 | 8 | 299.4 | 402.6 | 195.3 |
| Flash | mxfp4 | 1 | 193.8 | 360.4 | 274.7 |
| Flash | mxfp4 | 8 | 380.4 | 1174.3 | 351.9 |
| Nano | q8_0 | 1 | 175.3 | 179.6 | 175.6 |
| Nano | q8_0 | 8 | 215.8 | 327.8 | 272.9 |
| Flash | q8_0 | 1 | 282.3 | 457.7 | 332.1 |
| Flash | q8_0 | 8 | 493.4 | 1167.5 | 440.2 |
| Nano | f16 | 1 | 297.0 | 227.7 | 319.3 |
| Nano | f16 | 8 | 422.0 | 614.4 | 392.4 |
| Flash | f16 | 1 | 441.8 | 414.1 | 678.6 |
| Flash | f16 | 8 | 1096.0 | 2621.8 | 964.8 |

For eight rows, all six grouped means were below the direct means, and five exceeded the fork's times. Prioritize profiling submission cost and scheduling on the eight-row path. Capture GPU events and launch gaps on an idle host before changing selection thresholds. These loaded observations cannot establish a speedup, a cold-start advantage or a model-level regression.
