# Wide Nano prompts and Flash border replay

Keep **16 rows per network frame**. Coordinator width, worker join limit, frame credits, expert residency and speculative depth are independent controls. Wide coordinator frames and the Flash border worker are opt-in. The historical coordinator comparisons below used the integrated CUDA fork at `03ee533955bb55d32d9f379b634e161b61318377`, including #74 and #31. Use [the R9700 handoff](R9700-HANDOFF.md) for separate AMD test requirements.

## Widths and state

| Nano prompt rows | `MOENET_COORDINATOR_ROWS` | Minimum pipeline depth with 16-row frames |
|---:|---|---:|
| 16 | unset | 1 |
| 64 | `64` | 4 |
| 128 | `128` | 8 |
| 256 | `256` | 16 |

### Automatic local Nano prefill

Omit `plan.tile`, `pipeline` and `MOENET_COORDINATOR_ROWS` in a local `generate` request. All target blocks, helpers and any drafter must use the same backend. The selected width applies to all 40 target blocks.

| Placement | Widths tried in order |
|---|---|
| All CUDA | 512, 256, 128, 64, 16 |
| All HIP or all Intel | 256, 128, 64, 16 |
| Other or mixed backends, Flash, remote or explicitly pipelined | 16-row base frame |

CUDA starts at the smallest supported width covering a short prompt. For example, 65 tokens start at 128. Each CUDA owner and helper is limited to its declared budget and current free memory less 2 GiB. An unavailable CUDA memory reading fails admission. The engine checks the card again when it opens. The estimates include the vocabulary head, expert residency and helper assignments. On a shared card the entire draft budget must remain available after the target loads. This is checked before loading at every width, also for an explicit `tile` and with remote blocks. On AMD cards the check also leaves 384 MiB for the HIP runtime. On an R9700 it took 253 MB with 20 blocks of a Q8_0 file, and about 300 MB are expected with IQ8R. The draft must also fit that budget. DFlash2 includes its embedding and head copies and processes the confirmed readouts in 16-row steps. MTP prices its prompt scratch at the candidate width. A first proposal closes wide commits even after rollback.

Rejected candidates emit `prompt_rows_refused,N,reason`. If 16 fails, the request ends before model upload. A successful selection emits `prompt_rows,N,automatic` and reports `batchRows`, `batchRowsAutomatic` and `coordinatorRows`. An explicit positive tile is honored or rejected. Only local CUDA Nano accepts 512-row draft commits. Local HIP Nano accepts explicit tiles of 512, 1,024 and 2,048 rows beside a draft, which takes them in strips of 256. Automatic selection still stops at 256 rows on HIP. Intel stops there too, and refuses 512 rows or more beside a draft. Never use 512 as a coordinator override.

For a parity audit, set `MOENET_PREFIX_CHECK` to the exact prompt length and request `return_completion:true`. Run the same checkpoint, prompt and stage on one card with no draft, DFlash2 and MTP. For each strategy collect explicit 16, 256, 512 and automatic 512. Check the 12 request, result and stderr triples with `node rust-port/tests/native/cuda-prefill.mjs REQUEST RESULT LOG ...`. The verifier compares checkpoint and retained-logit hashes, completion IDs, actual target widths and speculative accounting. It accepts explicit controls from before automatic selection.

Time separate requests without the prefix audit. Optional `MOENET_GPU_TIMING=1` adds `prefill_tiles_ns` entries of the form `[position, rows, start_ns, duration_ns]`. Start times are relative to request setup. Durations include the target and any draft commit made in the prompt loop. The first decode round commits the last prompt tile, so compare total prefill plus decode time as well as prompt rate.

### Coordinator overrides

**Overlapped local prompts.** `MOENET_LOCAL_OVERLAP=1` lets every card work on its own prompt tile at the same time. Without it the cards take turns. It needs at least two local stages, `"transfer":"staged"`, and the same width in the coordinator and the target (no `MOENET_COORDINATOR_ROWS`). Each stage starts its next tile as soon as its own result has left the card, so it can be at most one tile ahead of the next stage. Tile boundaries stay the same, and so do the bits. DFlash2 is supported: the last 2,048 prompt rows, which fill its window, go through the usual path. MTP reads each tile after it has left the last card. Remote blocks, `expert_slots` and helpers other than [half_width](HALF-WIDTH.md) are refused with this setting, because nobody has checked them together. The log has `overlap_ms,total,T,waited_per_stage,[...]`, the milliseconds the coordinator waited for each card. A much longer wait for one card means that it is the slowest, so move a block away from it. `MOENET_LOCAL_OVERLAP=2` also keeps the next tile queued on every card, so that a card does not wait for the host between tiles. It needs HIP cards and room in each budget for two tiles of residual rows (72 MiB per 1,024 rows). If a card has no room for them, the run uses 1 instead and the log says `overlap_ahead,no room for its boxes,using overlap 1`. `prompt_ids` in a `generate` request takes exact token IDs instead of `prompt`.

In a local `generate` request set top-level `pipeline` and nested `plan.tile` to 16. The draft plan also takes top-level `pipeline`. A width override rejects explicit `16`, noncanonical strings, a missing pipeline, insufficient credits and wide Flash settings. For a 273-token qualification run set `MOENET_PREFIX_CHECK=273` to hash the full vocabulary at 64, 128, 192, 256 and 273 tokens. Include the audit cost when interpreting prefill times.

* [CoordinatorBatch and NanoCoordinator](src/prefill.rs) split prompts by absolute position, limit outstanding frames to the acknowledged window and assemble three-stream residuals or normalized returns in order. A failed stream must be abandoned. Host tests cover short tails, fragmented reads, stale replies and bounds up to 1,048,576 positions. The caller supplies the authenticated transport and cancellation deadline.
* [Local target execution](device/src/target_prefill.rs) widens blocks 0–2 and 38–39. Blocks 3–37 and peer or staged transfers keep the original frame boundaries. Without a drafter, greedy generation runs one token at a time. The integrated C++ CUDA coordinator keeps its target microbatch at 16 while allowing wider confirmed draft input. Compare outputs, record both execution shapes and avoid attributing a worker speed change to coordinator width.
* [MTP](device/src/draft.rs) accepts wide target-confirmed rows during prompt ingestion. Confirmed rows update the required key/value history. The first proposal closes the wide path, including after rollback. Only verified target decisions can be emitted. `state_digest:true` hashes FP32 proposal states. The separate `fork_native_q8:true` profile requires direct, single-device CUDA Nano. It combines native Q8 projections with GGML-compatible middle arithmetic and preserves the short final tile's reduction order. This profile rejects sparse attention beyond 2,048 positions.
* [Worker joining](ADAPTIVE-PREFILL.md) combines eligible consecutive full frames within the negotiated limit. A short tail stands alone. The direct Flash border path disables joining and local slots. The optional [Intel keep-awake path](accelerator/src/intel/awake.rs) uses `MOENET_GPU_KEEP_AWAKE=50` for the fork's interval on supported discrete Intel devices. The CUDA runs below provide no Intel performance evidence.

## RTX 5090 results

Windows, one 32 GB RTX 5090, driver 610.88, Rust 1.97.1, native CUDA SM120, CUDA 13.2.51. The separate clean fork build used SM120a and MSVC 14.44.35207. These are hardware checks with pinned weights and synthetic inputs. Each row applies only to its tested binary. Newer revisions and other cards need fresh runs.

| Case | Control | Observed agreement |
|---|---|---|
| Nano target, all 40 blocks, 4,096 capacity, 128 expert slots per routed layer | Rust 16 rows | 64, 128 and 256 rows matched all five 262,144-logit checkpoints, eight greedy IDs and the full decode-logit digest. Each run uploaded 4,796,252,160 expert bytes with 1,435 misses. |
| Nano MTP, 275 confirmed rows, seven guesses, one target correction, three more guesses | Pinned 16-row fork native-Q8 adapter | At all four widths every token ID, rounded gap and digest of the 3,072-float proposal states matched. The adapter produced 17 extra discarded proposals. Elapsed times are incomparable. |
| Native Nano MTP, 2,067 confirmed rows, seven guesses, three confirmed rows, three more guesses | Native Rust 16 rows | All widths matched both result records including the proposal state digests across the sparse-attention boundary. Fork parity above that boundary remains open. |
| Converted Nano BF16 embedding with Q8 head, 16 rows | Rust direct versus matrix, plus stored fork head output | All 17,367,168 bytes matched across CUDA paths. Only the Q8 vocabulary logits and token/gap choices were compared against the fork. The calibrated BF16 file still needs a run. |
| Nano blocks 3–4 and Flash block 3, 2,065 positions each | Clean integrated CUDA worker, joined pipe | Both Rust local slots and Rust joined pipe matched all 19,031,040 Nano and 34,890,240 Flash FP32 words on the first request and two warm resets. |
| Flash two-process border, blocks 3–4, 32 slots | Clean integrated CUDA worker, unsplit | All 2,449,920 FP32 words matched on three passes. The 451 selected expert products and the complete padded message digest repeated exactly. |

The Nano target used BOS, `x` and 271 repetitions of ` apple`. It ran without drafting. The MTP oracle was the earlier pinned adapter in [draft-widths.mjs](tests/native/draft-widths.mjs), separate from the integrated residual worker. These independent tests predate the DFlash2 work. They do not establish whole-answer quality, joint target-plus-draft parity, two-device speed or WAN behavior.

The Flash pair assigned 128 experts (IDs 0, 4, …, 508) to the sender and 384 to the owner. It used real layer files, top-ten routing, INT8 inputs and an unbound local MBL1 pipe with FP32 products and bucket-16 padding. The test sent 137 positions, rewound five, replayed seven with changed inputs and appended one. That is 145 evaluated rows and 140 retained. It checked route order, indices, lengths and padding before forwarding. The pair's reported allocations totaled 1,764,224,328 bytes with 32 slots versus 12,620,123,656 bytes in an earlier eager run. Both earlier eager and paged runs matched the older `e6b5e0e` control with the same digest. Keep aggressive paging optional given the latency below.

### Timings under contention

Three attempts to obtain a quiet window failed. CPU utilization during the joined requests ranged from 85.9% to 100%. These diagnostic wall times in milliseconds use one fresh process start per configuration. Ready time includes initialization. The first request starts after readiness. OS file caches were uncontrolled.

| Workload | Path | Ready | First | Warm 1 | Warm 2 |
|---|---|---:|---:|---:|---:|
| Nano | Rust local slots | 6,038 | 242 | 237 | 210 |
| Nano | Rust joined pipe | 4,764 | 344 | 513 | 280 |
| Nano | Integrated joined pipe | 2,995 | 325 | 315 | 307 |
| Flash | Rust local slots | 13,253 | 326 | 349 | 387 |
| Flash | Rust joined pipe | 8,306 | 1,297 | 850 | 780 |
| Flash | Integrated joined pipe | 4,575 | 583 | 459 | 763 |
| Flash border | Rust paged pair | 16,122 | 2,789 | 1,681 | 1,780 |
| Flash border | Integrated unsplit | 8,419 | 194 | 73 | 76 |

The joined runs requested depth 128 and a limit of 1,024. Actual joined widths varied with arrival order. The Nano target's audited prefill took 3,674, 3,875, 4,828 and 4,374 ms at 16, 64, 128 and 256 rows respectively, with setup between 42.59 and 48.52 s. This sample gives no basis to promote wider prompts or local slots by default. Repeat in alternating order on an idle system and report every failed gate.

### Evidence pins

Binary and output SHA-256 values distinguish the successive local builds. Keep the per-run plans, complete logs and host details private in `results/local/`.

| Item | SHA-256 |
|---|---|
| Rust target worker | `ec3190e11b6459c37ddae1658caa4d688eae98f0eb0a31ba66a50e2d74643d3e` |
| Rust joined, border and BF16 worker | `da167fd1096b340fc064fd3384168ff3b7d32c10920a8dff80342277295a3000` |
| Rust MTP fork comparison worker | `2e71b841ac1e56eb832659916c30890c7f286512ab2613717f1905e20e1d617f` |
| Rust native sparse test binary | `ea2f39a7ea9ed8a08c39f725fe7d31c482f0e15608cef95f4b8d93c16e254ca5` |
| Nano decode logits | `b63441178f55c8f4efc78228713e627df57dce85a88ff4b2cb1dfc8ba0b43fdb` |
| BF16 projection output | `226d7311110585c01c3f69511377e952e3630b7f6ef66ecadcad67051b69b249` |
| Nano joined residuals | `8f60e9541cb2372d0117c623a473c56ce48957251d4a4670b1fe7abc3c71caf0` |
| Flash joined residuals | `26841df6f2226a60631af37fd335f0f12daa4677359d27d7672f1b080292bb5d` |
| Flash border residuals | `71b95e4a4b9edca3eebb0031ec05dced81123b697422773658041badb7ec9ad5` |

## Reproduce the local checks

Use Node 22+, [the Windows build guide](../docs/windows-build.md) and [device build instructions](DEVICE.md). Use fresh directories under `.cache/` for the separate clean fork and patched Rust release with `cuda,qualification`. Record the revision, Rust patch hash, binaries, compiler, GPU, load and driver. Check `nvidia-smi` and coordinate with the operator before any GPU run. Leave resident processes alone. Use a new private results directory for every invocation.

Save the following clean build pins as a private JSON file identified by `$control`. For a separate rebuild, verify provenance independently and record its measured hashes in a new file. The runners validate the worker and adjacent `moenet_cuda.dll` against that file.

```json
{
  "revision": "03ee533955bb55d32d9f379b634e161b61318377",
  "worker": "3510765974667a9a3ca6bfd09abc0f8637525e45b0f1944627a7ce8a4edf8453",
  "library": "abab00e8502b261ad481427e2a1dbf3c924334e52bd17d777bd05b6f7ffd3d06"
}
```

Set `$worker` and `$fork` to the respective executables. Set `$plans` to a directory with local `nano-eager.json` and `flash-eager.json` plans bound to the 5090. Use [prepare_layers](README.md) to create `$nanoLayers` for blocks 3–4. Set `$flashSplit` to the directory with the authenticated Flash layout and layers. Choose a new `$run` identifier. These examples keep the low-contention gate enabled.

```powershell
$tests = 'rust-port/tests/native'
$out = "results/local/$run"
node "$tests/coordinator-bench.mjs" --worker $worker --plan "$plans/nano-eager.json" --out "$out-target" --starts 4 --wait 120
node "$tests/joined-bench.mjs" --worker $worker --fork $fork --joined-control $control --plans $plans --out "$out-joined" --family both --nano-layers $nanoLayers --layer "$flashSplit/flash-layer-01.gguf" --layer-files --rows 2065 --depth 128 --limit 1024 --local-slots --warm 2 --starts 4 --wait 120
node "$tests/border-bench.mjs" --worker $worker --fork $fork --joined-control $control --plan "$plans/flash-eager.json" --layout "$flashSplit/flash-layout.json" --out "$out-border" --slots 32 --warm 2 --wait 120
```

For MTP, set `$fixture` to the [Nano draft fixture](tests/native/DRAFT.md) directory with a native CUDA `direct.plan.json` and the public Q8-embedding checkpoint. Supply the pinned adapter directory as `$oracle`. Use the native Rust test for sparse widths. Leave `MOENET_COORDINATOR_ROWS` unset before starting.

```powershell
node "$tests/draft-widths.mjs" --runner $worker --template "$fixture/direct.plan.json" --oracle $oracle --id "$run-mtp" --wait 120
$env:MOENET_DRAFT_FIXTURE = $fixture
cargo +1.97.1 test --release --locked --manifest-path rust-port/device/Cargo.toml --features cuda,qualification --bin moenet-gpu -- wide_draft_matches_frames --ignored --test-threads=1 --nocapture
```

For the **converted fixture only**, use a qualification build in a fresh shell with `MOENET_BF16_FIXTURE=1`. Prepare separate direct and matrix plans with the converted checkpoint and empty rounds. Run `moenet-gpu draft-check PLAN projection-16.bin OUTPUT 2` for each using the [projection fixture](tests/native/draft-check.mjs). Compare the complete output bytewise. The last 16,777,344 bytes contain the logits and token/gap choices. The [loader](device/src/draft_weights.rs) pins the converted and calibrated files separately. Leave the fixture variable unset to test the calibrated file.

The next distributed check needs two resident requests, forced rollback and a simulated 42 ms link before trials on the live route. Retain the 16-row control, vary adaptive depth separately from 128/256 coordinator rows, and record the actual worker joins. A local replay cannot substitute for that trial.
