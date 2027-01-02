# Flash expert paging on CUDA

## Default behavior

On CUDA Flash targets a plan with 1–511 private expert slots per routed layer, no helpers and no positive `expert_store_mib` now selects reuse by routing frequency and CUDA staging automatically. The transfer path still checks for compatible matrix kernels and scratch space. Masked transfers keep their existing synchronized route. Fully resident plans, 512-slot layers, helper placements, pinned stores, drafters, Nano and non-CUDA devices retain their previous automatic behavior. The planner still chooses the device and the number of slots. This policy only changes how a miss is served and which pair stays resident.

On Windows x64, eligible `generate`, `serve` and `prefill` targets verify three shards in parallel with their original digests. Independent mapped views use the smallest of 64 GiB, half of physical RAM and available memory above 8 GiB. Each routed layer receives 1/36 of this limit, including when layers are spread over several GPUs. This limits the logical charge for retained file ranges, not process memory, the OS file cache, or use by another worker. Low memory releases retained views. A failed optional mapping falls back to the authenticated source. A failed transfer still ends the request. Staging overlaps bounded hints during decode when both retained and streamed pairs are needed. Without staging, admission still favors decode but does not issue overlapping hints. Full-group read-ahead remains explicit.

For the previous behavior set `MOENET_CUDA_PAGING=0` and leave other paging switches unset. `MOENET_KERNELS=baseline` also disables the automatic policy. An explicit paging mode selects that mode without the automatic bundle. Individual switches can still request their own behavior. A fixed window budget applies to each stage separately. Use the variable table below to reproduce the earlier controlled comparisons.

## Measurements on the earlier opt-in implementation

**Capacity stress test.** The results below apply to a severely oversubscribed single GPU. For the placement caveats and longer 293-input, 192-output comparison, see [the decode experiment](#stress-test-results-and-placement-limits).

These options are independent of model precision and link format. The historical tests used explicit settings. Build the native CUDA release from the same revision for the control and candidate when isolating switches. Record the build hash and the parent revision of any patch.

| Setting | Effect |
| --- | --- |
| `MOENET_CUDA_SHARD_READS=1` | Windows CUDA only, exactly three shards. Set to `auto` for the same behavior as omission or `0` for serial reads. Set to `1` to open and verify with up to two helper readers and the caller. The normal per-file hash pipeline still reads through EOF. File leases cover verification through mapping. The result retains checkpoint order and reports the first failing shard in that order. If reader creation fails the caller performs its work. |
| `MOENET_CUDA_PAGING=hot` | Flash target only. Use recent routing frequency to admit pairs to the layer's private slots during prefill and to favor reuse during decode. |
| `MOENET_CUDA_PAGING=ahead` | With `MOENET_CUDA_STAGING=1`, hint the next group of already selected, mapped misses during the current group's transfers. On Windows one reader serves the process. Unmapped sources and other platforms keep ordinary demand loads. |
| `MOENET_CUDA_PAGING=all` | Enable both replacement and read-ahead. Requires staging. |
| `MOENET_CUDA_WINDOW_MIB=N` | On Windows x64 CUDA, limit the charge for retained Flash target expert pairs across the model. Each local routed layer gets 1/36 of the limit, rounded down in bytes. A partial worker can use only its layers’ shares. Separate worker processes have independent limits. Zero streams every miss through temporary file views. Omission follows the automatic policy above. Use with `expert_store_mib` omitted or zero. |

For a legacy control, set `MOENET_CUDA_PAGING=0` and unset the shard and window switches. Use identical staging, kernels, fusion, draft, tile, memory budgets and weight pins in each comparison. A conventional paged Flash plan can use `hot` without a shared pool. The layer-major test uses an explicit shared pool on a single local GPU. Keep `pass_rows` and `expert_pool_slots` out of distributed session plans.

## Host memory on Windows

The original file lease stays open through the last view. A wave reads each scheduled matrix from the same immutable shard at the original byte offset. It can release its temporary view once the CPU copy and any read-ahead have finished. CUDA DMA uses a separate staging buffer. No pending transfer borrows the temporary view.

The budget is divided equally across paged layers. A repeated miss can keep its pages mapped if a whole pair fits and free physical memory exceeds the reserve by 4 GiB. A retained ID is charged only once. At or below the reserve, the next active wave for that layer releases its retained views. The reserve is the larger of 2 GiB and one sixteenth of physical RAM. These checks are local to the worker and cannot guarantee available memory under competing loads.

The budget covers retained expert bytes and conservative rounding at four page boundaries. Account separately for temporary views, OS file cache, dense weights, staging, runtime allocations and the drafter. More than one stage or process can consume its own budget. A mapped page may be evicted by Windows. `flash_host_reads` reports final logical charges, retained and streamed pair reads, waves and pressure releases. It does not measure disk reads.

Verus checks the runtime arithmetic in `host_pair_charge`, `host_share` and `host_admit`. The tests cover unaligned and nested view bounds, lifetime after dropping the parent, byte equality, over-budget rejection and release. The proofs do not model Windows paging, GPU execution or timing.

## Replacement and transfer guarantees

Each layer tracks a separate array of 512 scores. Each routing decision ages a score by a factor of 7/8, rounded down, and adds 32 times the number of occurrences capped at 255. Rejected guesses may warm the cache. A score never changes the expert ID, routing weight, hidden activation or sum order. Hits run before overwrites. Every active physical slot is checked against its tag, and products still use the original row and slot index.

During a multi-tile pass, a layer can fill its own slots while the shared pool holds the rest. A selected pair already present in the pool stays there. After a sweep, the first shared decode activation invalidates all previous whole-layer tags. Each layer then retains a disjoint part of the pool. A colder miss can use an available transient slot instead of evicting a hotter pair. With 512 slots and 36 layers this gives 13 persistent pool slots per layer and 44 transient slots. The separate per-layer slots retain their own weights.

The hint reader can see at most eight upcoming matrices from one sorted miss list. It skips the pinned prefix and uses the mapped reader's 48 MiB ceiling and current physical-memory allowance. The owner thread performs all CUDA operations and joins the hint before advancing, including on transfer failure. Hints are advisory. The normal checked source read supplies every byte. An upload error stops the wave and invalidates its cache.

[Verus bounds](upload_bounds.rs) cover score arithmetic, the read-ahead interval and the selected slot's owner or shared-tail bounds. These proofs assume the scheduler excludes live hits from its candidate list. The cache tests exercise that assumption with physical tags, layer changes, multi-wave spills and failed uploads. The verifier does not model Windows paging or the CUDA driver.

## Measurement recipe

Use the local `serve` endpoint with `state_mib` and `chats_mib` set to zero. Use a fresh process for each start and keep it running for the second identical greedy request. Check that cached prompt tokens equal zero in both responses. Record startup separately from prompt and decode time. The operating system file cache can persist across starts. Do not flush it on a working machine.

The 5090 test used a single stage [0,52), target budget 23,084 MiB, `expert_slots=3`, `expert_pool_slots=512`, `pass_rows=128`, tile 16 and context 4,096. The MTP depth was 3 with a 1,073 MiB draft budget, 64 draft slots, host embeddings and the shared target head. Use actual admission estimates on other systems. For the audited `generate` comparison set `MOENET_PREFIX_CHECK` to the tokenized prompt length and `MOENET_TEST_PROPOSALS=1` in a qualification build. Compare prefix hashes, token IDs, decode-logit digests and every proposed token against the reference.

Count both private and shared target misses. Multiply shared misses by the MXFP4 Flash pair size of 11,698,176 bytes and add the private `upload_bytes` counters. Check against the target's `cuda_expert_dma` byte count when all its fills are staged. Keep the drafter separate. The `cuda_stage_total` line at shutdown gives cumulative bytes, parallel bytes, wait nanoseconds, CPU staging nanoseconds and submit nanoseconds for the pinned upload ring. The earlier `cuda_stage` line is a snapshot included in this total.

## RTX 5090 results against 9388424

On Windows MSVC Rust 1.97.1, CUDA 13.2.51, driver 610.88 and a 600 W limit, the RTX 5090 ran native sm_120 cubins with full fusion, cuda-imma-s8, CUDA graph replay, large products, overlap and staging. The control was an unmodified [9388424](https://github.com/dsamford/moenet/commit/9388424aba78b8522526a5032f98dffdb7ff7a9c) release with the qualification feature. The candidate applied the Rust paging changes to that revision. Both candidate configurations enabled concurrent shard verification. Each service answered the same 120-token prompt twice with a 64-token cap. Neither call used a cached prompt.

Mean seconds over two fresh starts per setting. The cold total includes setup, prefill and decode. The resident total includes only the second request. Each phase uses engine timings, except for setup, which runs from process launch through service readiness.

| Setting | Setup | Cold prefill | Cold decode | Cold total | Resident prefill | Resident decode | Resident total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9388424 | 197.55 | 66.81 | 39.91 | 304.27 | 34.52 | 15.21 | 49.73 |
| hot | 177.06 | 62.29 | 42.69 | 282.04 | 38.13 | 21.13 | 59.26 |
| all | 177.31 | 68.90 | 40.16 | 286.38 | 26.79 | 20.44 | 47.24 |

The service order was baseline, all, hot, all, baseline and hot. A separate audited generation ran before the last hot trial. All seven processes passed three preflight samples at CPU ≤20%, GPU ≤15%, at least 25,900 MiB device memory free and at least 62,000 MiB host memory available. Preflight and postflight CPU spread stayed within ten percentage points. The postflight CPU and GPU limits were the same. Mean CPU over each process including model loading was 13.9–16.82%. The worker's parallel reads during inference can push individual samples higher. Five-second system samples reached 30,902 MiB of total VRAM in use and as little as 237 MiB of available host memory.

**Repeatable results.** Each pair of requests had 81,782 routed expert lookups after deduplication within tiles. Target misses fell from 48,297 to 46,580, avoiding 18.71 GiB per pair. Both candidate settings moved 507.48 GiB compared with 526.18 GiB. All twelve service completions matched the 64 reference IDs and all 24 draft proposal lists. A separate `all` generation also matched the control's audited prefixes at 64 and 120, decode-logit digest and MTP counters, including 39 of 69 guesses accepted and 30 rewinds.

**Limits.** The full setting reduced mean time to the first completed answer by 5.9%, including startup. Its first prefill took 3.1% longer. Resident totals were 37.49 and 56.98 seconds against 51.74 and 47.72 for the control. The second trial's slower decode rules out a claim of consistent warm improvement. The hot-only residency mode with concurrent reads had the best mean cold total but lost 19.2% on the resident request. File cache, paging pressure and test order affect timings. A single repeated prompt gives no evidence of general quality, changing-route throughput, other devices or network performance. These two trials alone did not establish which switches to enable.

## Follow-up with bounded host mappings

The baseline is the same clean 9388424 CUDA build. The candidate adds the Rust paging and host-view changes to that revision. Both are Windows release builds with `cuda,qualification` for the same RTX 5090, compiler, driver and power limit as above. The lab's distributed branch and the original engine are untouched.

Two clean attempts with three private slots stopped before MTP startup with `GPU budget leaves insufficient headroom`. Both builds therefore use **one** private target slot per layer and the same 512-slot pool throughout this follow-up. That saves 803.25 MiB and preserves the driver's reserve. Compare only within this section. All other model settings follow the recipe above. Each process verifies all three pinned shards. Cold time includes process startup and full validation. Warm time is the second uncached request through the same native Rust service. The OS file cache persists across processes.

To reproduce on an eligible Windows CUDA host, build from `rust-port` with `cargo +1.97.1 build --locked --release --manifest-path device/Cargo.toml --features cuda,qualification --bin moenet-gpu`. Use the same base settings for both builds.

```powershell
$env:MOENET_FUSION = "all"
$env:MOENET_CUDA_KERNELS = "all"
$env:MOENET_CUDA_GRAPH = "graph"
$env:MOENET_CUDA_ATTENTION = "1"
$env:MOENET_CUDA_RECURRENCE = "1"
$env:MOENET_CUDA_LARGE = "1"
$env:MOENET_CUDA_OVERLAP = "1"
$env:MOENET_CUDA_STAGING = "1"
$env:MOENET_TEST_PROPOSALS = "1"
$env:RAYON_NUM_THREADS = "6"
```

For the 64 GiB candidate without read-ahead, add these settings in a separate shell. Size the limit for the local machine and the number of stages.

```powershell
$env:MOENET_CUDA_SHARD_READS = "1"
$env:MOENET_CUDA_PAGING = "hot"
$env:MOENET_CUDA_WINDOW_MIB = "65536"
```

### Load attribution

The load monitor samples all logical CPUs and GPU utilization. A one-second sample of the Rust process records its cumulative CPU time and working set. For each run the estimated worker share is 100 times CPU seconds divided by elapsed seconds and 32 logical processors. Subtracting just that share from total CPU leaves other activity, including kernel services, drivers and test instrumentation. The final unobserved fraction of process time is included in the residual. This estimate is conservative and cannot identify a specific background job.

The comparison keeps the original raw screen and records the adjusted result separately. Both require three idle samples before startup, one after shutdown, CPU at most 20%, GPU at most 15% and CPU spread at most ten points. The raw screen also requires total average CPU at most 20%. The adjusted screen applies that average limit to the residual. After the first two 48 GiB trials, admission additionally required a 30-sample mean at most 12% CPU and 8% GPU, with at least 26,200 MiB of device memory free and 78,000 MiB of host memory available. Scoring excludes preflight time.

### Matched runs

All four complete paired starts below passed **both** screens. Times are seconds. Peak working set includes file-backed pages sampled every second. Minimum available RAM is a system-wide five-second sample. CPU figures are percentages of the machine. Each answer has 120 input tokens and 64 output tokens.

| Build | Setup | First prompt | First decode | Cold total | Warm prompt | Warm decode | Warm total | Peak worker GiB | Min free GiB | CPU total / worker / residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 9388424 A | 188.76 | 67.86 | 46.89 | 303.51 | 38.85 | 20.75 | 59.61 | 100.01 | 0.40 | 15.27 / 5.82 / 9.45 |
| 64 GiB A | 170.69 | 71.11 | 42.45 | 284.24 | 33.46 | 25.98 | 59.44 | 84.38 | 17.73 | 18.49 / 6.84 / 11.65 |
| 9388424 B | 204.56 | 68.73 | 43.68 | 316.97 | 38.43 | 28.40 | 66.83 | 99.50 | 0.39 | 16.56 / 5.84 / 10.72 |
| 64 GiB B | 180.37 | 70.84 | 45.11 | 296.32 | 33.29 | 25.38 | 58.68 | 84.36 | 13.84 | 18.33 / 6.79 / 11.54 |

The mean cold total fell from 310.24 to 290.28 s (6.4%), driven by faster startup. The prompt itself rose from 68.30 to 70.97 s. The mean warm total fell from 63.22 to 59.06 s (6.6%). Warm prefill fell from 38.64 to 33.37 s while decode rose from 24.58 to 25.68 s (4.5%). Control decode spanned 20.75 to 28.40 s. The data support a lower total on this prompt. The remaining decode difference is smaller than the observed variation of the control.

The mean peak worker working set fell from 99.75 to 84.37 GiB. The minimum sampled available memory increased from 403 MiB to 14,176 MiB. The largest sampled system-wide device usage was 30,689 MiB on the control and 31,007 MiB on the candidate. Both use the same GPU allocation plan.

Each process handled 81,782 deduplicated target lookups over its two requests. Misses fell from 50,267 to 47,928 and target uploads from 547.65 to 522.16 GiB. Both 64 GiB trials charged 67,991,283,024 bytes, with 34,109 pair reads through retained views, 13,819 through temporary views and no low-memory releases. These reads are independent of whether the OS supplied the page from RAM or storage.

### Other settings and limits

The run order was control A, 48 GiB without read-ahead, 48 GiB with read-ahead, zero retention, 64 GiB with read-ahead, 64 GiB A, control B and 64 GiB B. All candidates use concurrent shard verification and the scored GPU cache. The following single trials are diagnostic. The matched means above exclude them.

| Logical budget | Read-ahead | Raw / adjusted load screen | Mean CPU / residual | Cold s | Warm s | Peak worker GiB |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 48 GiB | off | fail / pass | 24.96 / 17.79 | 303.17 | 71.42 | 69.03 |
| 48 GiB | on | fail / fail | 30.33 / 22.46 | 298.33 | 68.87 | 69.06 |
| 0 | off | fail / fail, CPU spread | 19.28 / 10.40 | 311.23 | 123.14 | 21.49 |
| 64 GiB | on | fail / pass | 20.05 / 12.12 | 290.96 | 62.63 | 84.36 |

The zero-retention mode minimized the worker footprint but repeated the most mapping work. Treat it as a memory fallback. The tests in this section used explicit switches. Two starts per primary build and one repeated prompt do not establish a general speedup, a preferred budget for smaller hosts, long-context quality or performance over the network. This comparison measures the combined settings. The reduction in GPU misses comes from the GPU admission policy, while the window limits retained host access.

### Correctness and build identity

The instrumented service produced the same 64 token IDs and all 24 MTP proposal lists as the clean Flash reference in each of 16 uncached answers, including the diagnostic settings. A separate deterministic `generate` run with the 64 GiB limit and read-ahead off matched the saved reference's prefix hashes at 64 and 120, the decode-logit SHA-256, the token SHA-256, the 24 proposals, 39 accepted guesses out of 69, and 30 rewinds. The prefix and decode-logit hashes also matched the independent pooled reference. The service checks compare token and proposal bytes. Only the dedicated generation exposes the logit digest. Neither test evaluates answer quality on new prompts.

The Windows qualification build passed 237 device tests with 36 ignored. The mapped reference build passed 244 with 14 ignored. Verus with `--no-cheating --compile check.rs` verified 629 items with zero errors. The resulting executable checks passed. Only the Rust GPU executable loaded the model, served the requests and performed inference. The external test client submits requests over loopback and checks the reference values.

| SHA-256 | Digest |
| --- | --- |
| Clean 9388424 GPU executable | `54ef0c2ed4b5c9e4680e5751cd20cd1e8412a059901f897ff0bd7dd9d1ac6b2b` |
| Candidate GPU executable | `3a5df4d7d1d1008ace163d332dfa5d0cb2c87be4088d8eac3684ed9370ecd066` |
| Rust code changes against 9388424, excluding documentation | `dec4942926c021007a108fd674d97facc8fc6dad72a214db8c64e28e741e24b2` |
| Decode logits | `e52bb70a6fd29c66a98fa8e2d63af5abe853c5fda981391cedb55ee71df699b9` |

### Additional repository checks

The native worker passed all eight tests and emitted two existing `qualification` configuration warnings. After GPU qualification, the separate `npm.cmd test` run on Node 22.23.2 passed 1,683 tests, skipped 67 and failed four. Two relay cases in `gpu-chain.test.mjs` failed during concurrent execution. Two cases in `run-report.test.mjs` reported `rename EPERM`. All four passed when rerun alone with `--test-concurrency=1`. The concurrent suite remains recorded as failed. Only the Windows RTX 5090 was qualified in this follow-up.

## Decode admission and asynchronous reads

On Windows x64 CUDA with paged Flash and an explicit `MOENET_CUDA_WINDOW_MIB` budget, use `MOENET_CUDA_WINDOW_POLICY` to choose how the host views are populated. All three options retain the same byte limit, original file lease, free-memory checks and pressure release behavior. They leave GPU expert selection, arithmetic and position handling unchanged.

| Value | Behavior |
| --- | --- |
| `reuse` or unset with an explicit budget | Retain repeated misses until the layer's share is full, regardless of phase. |
| `decode` | Limit new admissions in a pooled prompt sweep to the first third of the layer's share. Keep serving already retained entries throughout subsequent sweeps. Outside the sweep, use the entire remaining share. |
| `overlap` | Use the decode policy. When a non-sweep bank has both retained and streamed misses, hint the first eight or fewer streamed matrices while staging retained entries. Requires `MOENET_CUDA_STAGING=1`. |

The stage passes the pool's current layer assignment into both dedicated and shared queues. A small last tile in a pooled pass therefore cannot impersonate a generation step. Serial or unpooled tiles outside a sweep have access to the full share. A prompt does not evict retained decode pages just because the prior request filled more than one third. The two-thirds reserve constrains **new sweep admissions**. It does not impose a cap on total live views after generation.

When the scored GPU cache is enabled, the decode-aware options select competing admissions by current per-layer route history. They rebuild the lists in the input schedule's order and preserve the earlier physical slot assignment. Each class uses its own view. If an upload fails, the scoped hint helper joins before the view can be dropped. Only the CUDA owner performs transfers. Hints are optional and use the existing 48 MiB upper limit and OS headroom checks. Unavailable helpers fall back to demand reads. There is no weight conversion or additional persistent weight buffer.

`flash_host_phase` divides pair reads between pooled sweeps and all other waves. The two separate retained and streamed sums must reconcile with `flash_host_reads` and the target DMA count. A retained read can still incur an OS page fault.

The live Verus functions `host_room` and `first_stream_group` check whole-pair admission, the remaining two-thirds share and the extent of the first concurrent hint. Tests cover integer boundaries, ranking under a one-pair prompt allowance, retained reuse in later prompts, physical slot preservation and joining the helper when a retained upload fails. The checks do not prove the Windows scheduler or NVIDIA driver.

### Longer request on the RTX 5090

Both builds ran the complete 52-block Flash MXFP4 checkpoint with exact attention, greedy MTP depth 3 and all 36 routed layers. The prompt asks for three scheduling proofs, including a delayed worker. It tokenizes to 293 tokens. The cap is 192. The same single-card plan as the preceding one-slot experiment uses a 512-slot pool, tile 16, `pass_rows=128`, context 4096 and 64 draft slots. All 293 input rows use pooled passes. The control is the separate clean Windows build of 9388424. The candidate uses the Rust changes listed here, including the existing shard verification and GPU admission improvements. The comparison measures the combined changes.

Use the preceding benchmark settings, including `MOENET_CUDA_PAGING=hot`, `MOENET_CUDA_SHARD_READS=1`, and `MOENET_CUDA_WINDOW_MIB=65536` on the candidate only. Add `MOENET_CUDA_WINDOW_POLICY=overlap` for concurrent hints. Leave the full-group read-ahead switch off. The worker serves two uncached HTTP completions over local loopback in one process. The second repeats the prompt with state and chat caches disabled. The OS file cache persists. The external client measures elapsed time and verifies the Rust responses. Cold totals include shard verification and startup. Decode throughput counts 191 intervals after the first output token.

### Stress-test results and placement limits

**This is a capacity stress case. Exclude these times from GPU speed estimates for resident layers.** The controller and its placement inputs have not been changed. The local setup allocates (512 + 36) × 11.15625 MiB, or 5.97 GiB, for 200.81 GiB of encoded Flash target experts. In decode, each layer retains 13 pool slots plus one private slot. The transient tail is shared. Physical pages can be reclaimed by Windows. Neither the host budget nor this GPU slot count is a recommended allocation for distributed Flash.

The [controller](controller/src/plan.rs) considers offered capacity, per-layer prompt and answer times, link speeds and latency. Its per-card speed estimate does not distinguish these residency regimes. The [Flash session checks](controller/src/session.rs) reject the benchmark's single-stage shared pool and layer passes on a remote link. Worker offers can request per-layer paging independently. The benchmark sets the switches only on its child processes. No measurements were installed into offers or registration data.

To calibrate placement, compare the same layer ranges with room for complete weights, KV, rollback, scratch and drafting on the assigned cards. Compare whole resident ranges against partial offload only after pricing the extra network or local transfers. Keep resident, host-backed, and storage-backed measurements separate for each hardware and model configuration. Use actual prompt and generation throughput and tail latency for the distributed plan. A fast GPU with insufficient room for the entire model can still be useful for a smaller resident range.

One process per setting, two uncached answers each. All times below are seconds. Peak worker working set and minimum system-wide available RAM are sampled in GiB.

| Setting | Startup | Cold prompt | Cold decode | Cold total | Warm prompt | Warm decode | Warm total | Peak worker | Min free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean 9388424 | 199.65 | 134.52 | 112.30 | 446.47 | 111.81 | 110.47 | 222.29 | 100.75 | 0.31 |
| `overlap` | 181.59 | 143.58 | 123.22 | 448.40 | 76.55 | 110.91 | 187.45 | 85.85 | 12.43 |
| `decode` | 179.51 | 137.16 | 125.67 | 442.34 | 78.10 | 112.43 | 190.53 | 85.92 | 12.63 |

At admission, 30 idle samples had to average at most 12% system CPU and 8% GPU with at least 25,900 MiB of free GPU memory and 78,000 MiB of available RAM. Keep the same three-sample preflight and postflight CPU and GPU checks described above. The mean CPU percentages (system / Rust process / residual) were 19.87 / 8.29 / 11.58 for the control, 19.56 / 10.52 / 9.04 for `overlap` and 20.40 / 9.74 / 10.66 for `decode`. Only `decode` failed the unadjusted system-wide 20% threshold. All passed after subtracting the measured worker CPU time. The residual includes drivers and OS work. Treat these as individual trials.

Both candidates uploaded 145,859 target pairs (1,589.10 GiB) across the requests versus 152,599 (1,662.53 GiB) for the control. Both swept 15,344 retained and 22,778 transient pairs, then read 80,825 retained and 26,912 transient pairs outside sweeps. Neither required pressure releases. The reduction in warm total time came from prefill. Neither mode established faster warm decode. The current default uses bounded overlap for the host-memory and prefill benefits. The trials do not measure larger resident placements, WAN performance, changing-prompt throughput or model quality.

For reproducibility the accompanying `long-generate-template.json` contains the exact prompt and three pinned shard digests. Replace the four local filenames before use. Run the dedicated `generate` comparison with `MOENET_PREFIX_CHECK=293` and `MOENET_TEST_PROPOSALS=1`. For service timings use the plan, draft and attention fields from the template, state and chat budgets of zero, and no prefix check.

### Longer-run verification

The six uncached service answers matched the reference's 192 IDs and all 77 MTP proposal lists. Separate audited runs on the clean control and the `overlap` candidate matched prefix hashes at 64, 128, 192, 256 and 293 tokens, decode-logit and token digests, 114 of 229 proposals accepted across 77 rounds and 115 rewinds. Neither stopped at EOG. The `decode` ablation had service checks only. The resident service API does not expose logit hashes. These are deterministic parity checks on one request, not a quality evaluation.

Windows MSVC Rust 1.97.1 release, CUDA 13.2.51, native sm_120 cubins, cuda-imma-s8, driver 610.88, RTX 5090 at a 600 W limit. No other GPU or real network was used. There were 240 passing device tests with 36 ignored, 244 passing reference tests with 14 ignored and eight passing native worker tests. The native worker still emits two warnings about the existing `qualification` configuration. Verus with `--no-cheating --compile check.rs` verified 631 items with no errors. The compiled harness passed.

| SHA-256 | Digest |
| --- | --- |
| Clean 9388424 GPU executable | `54ef0c2ed4b5c9e4680e5751cd20cd1e8412a059901f897ff0bd7dd9d1ac6b2b` |
| Decode candidate GPU executable | `039742bbbf909a695846e711ba7e243b4b5721d173953c34166b7f30de8d4be5` |
| Rust code changes against 9388424, excluding documentation | `10bbf158f0fdae1171de9abddb3e8a2ef572e339e66569a2c844e1b92f573beb` |
| Decode logits | `8c9b325bb3108545c092fd9fde851acd702434977c94345e6f331f58e857394b` |

The separate Windows repository suite on Node 22.23.2 passed 1,686 tests, skipped 67 and failed one network-loss report case in `gpu-machines.test.mjs`. The failed case passed alone. This records the concurrent run as failed.
