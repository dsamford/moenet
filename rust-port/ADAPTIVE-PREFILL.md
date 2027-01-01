# Adaptive prefill and ordered GPU batching

This is an opt-in path for the Rust Nano and Flash residual worker. It implements the prefill part of the [convergence review](FORK-CONVERGENCE.md). The old file replay command, decoder, draft math, placement policy, fork and deployed workers are unchanged.

[Distributed Nano DFlash2](DISTRIBUTED-DFLASH2.md) adds an opt-in pinned readiness extension and per-frame training readouts. Include the extra worker response buffers in the local row offer.

## Boundaries

The coordinator keeps its normal numerical width. Transport frames carry 8 or 16 rows. Only full 16-row **prompt** frames can share a GPU invocation. Each stage can make a different choice from frames already available when it dispatches. There is no timer to fill a batch. No wider verification, altered expert ranking, lower precision, KV eviction or prefix caching is necessary.

* [Admission and sender](src/prefill.rs) implement the row offer, current and previous decoder windows, explicit and automatic depth, worker acknowledgement and ordered credits. Follow `7a7ab2c` for negotiation, the corrected worker at `f10b0f7` for joining and `5f5854e` for execution accounting. Explicit unsupported peer entries use `{"v":0,"rows":0}`. Never omit a known legacy participant when building a plan.
* [Worker admission](device/src/prefill.rs) authenticates GGUF inputs and runs the actual stage allocator's preflight at every candidate width. [The reader](device/src/prefill/wire.rs) validates each little-endian MSG1 or MSG2 header and finite FP32 payload. MSG2 begins at position 65,536. Every data sequence number increases across resident requests. The first input starts at zero. A reset begins a new group and rewinds use the existing state window. The prompt limit is mandatory for joining. With no declared length or stream markers, all frames run singly.
* [The queue](device/src/prefill/queue.rs) owns one slot per outstanding frame through reply flush. It has space for at most two maximum GPU batches within the negotiated depth. Only consecutive positions and sequence numbers combine. A short tail, rewind, warm-up outside stream marks, new stream or verification cannot extend a group. Each group is one native segment call with no intermediate host arithmetic. A writer splits its finite output into the original headers and FP32 spans in order. A failed stream is terminal.
* [Worker telemetry](src/roster/joined.rs) validates the complete batch partition and counts service once per physical launch. Use `Report::from_worker` with a successful prompt-only log slice and the resident sequence base. Both marker types rebase together. A malformed group invalidates that worker's optional calibration sample. Frame diagnostics retain the raw columns. Joined frames do not enter singleton GPU or pipe distributions. Busy percentage is suppressed for joined or excessive summed service. Prompt history is separate from generation and scoped to the active policy, depth and device evidence. Split workers and both endpoints of an active Flash border are excluded. The caller must provide trustworthy assignments, measured frame times and the correct model and connection scope.
* [Verus arithmetic](prefill_bounds.rs) is shared by the executable. It covers queue byte limits, offer narrowing, maximum affordable power-of-two widths, credit conservation and FIFO retirement, contiguous positions and disjoint output spans. These proofs do not cover the OS scheduler, pipe liveness, asynchronous device execution, floating-point behavior or calibration quality.

### Coordinator integration

1. Call `prefill::offer` once per site using the smaller of current available RAM and the process allowance. Count all local cards and relays. Use full FP32 row bytes even on a compressed link. The queue limit is the smaller of 1/16 available RAM and `MOENET_PREFILL_QUEUE_MIB` (default 2,048 MiB). A constrained host can lower the depth independently of VRAM.
2. Call `prefill::negotiate` with the peer set and the decoder's advertised `prefillWindowRows`. The new ceiling is 2,048 rows, up to 128 frames. A 1,024-row decoder keeps its lower ceiling. A legacy session retains a default depth of five under the older bounds. Flash needs at least two frames. Check the startup ready message via `Window::check_decoder`, then freeze the window. Keep stale verification replies bounded by `Window::verify_depth`.
3. Pass each worker the session plan and its own ceiling. `Window::join_rows` enforces the half-window rule and 256 MiB plus 28 FP32 row buffers per additional candidate row. The worker checks the remaining assigned budget after the ordinary tile. It accepts an optional lower `MOENET_PREFILL_SPARE_BYTES` from the launcher. Without a launcher remainder, joining requires a fresh free-memory reading. No join for eight-row frames, split/helper stages or unsupported backends. AMD HIP, Intel and CUDA are eligible. Other backends stay at their original tile. A worker may lower its ceiling after preflight. Never advertise a width based only on pipeline depth.
4. Feed the actual acknowledgement and the offered cap to `prefill::Prompt::new`. Use `submit` until it returns no frame, then `collect` only after the entire original response arrives. A short tail waits for all prior replies. Missing confirmation forces one in flight. Abort on any transport or compute failure. A mismatch poisons the sender. Use a new sender at every request. An application with multiple sites remains responsible for registration, secure transport, worker binding and session lifetime.

### Standalone command

Use the [device build instructions](DEVICE.md). The command is available in the ordinary Rust device binary without a qualification feature. A local launcher invokes `moenet-gpu prefill PLAN.json` over binary stdin and stdout, with timing and admission on stderr. The launcher must supply trusted paths, digests and memory figures. A sample plan for Nano blocks 3 and 4 follows. Replace the file and device identifiers with authenticated local values. The worker refuses an invalid pin.

```json
{
  "family":"nano",
  "shards":[{"file":"ABSOLUTE_GGUF_PATH","sha256":"TRUSTED_SHA256"}],
  "stage":{"first":3,"end":5,"device":{"backend":"cuda","index":0,
    "product":"NVIDIA GeForce RTX 5090","pci":"0000:01:00.0","budget_mib":9800,"path":"auto"}},
  "capacity":4096,"rows":16,"rollback":7,"prompt_tokens":2065,
  "depth":"auto","prefillWindowRows":2048,"peers":[{"v":1,"rows":2048}],
  "host_cards":1,"relays":0,"available_bytes":17179869184
}
```

* Use a physical block span from a routed layer to the next cut, excluding the end. Flash 3 through 3 uses `first=3`, `end=4`. Raw checkpoints need all required shards. Alternatively `layer_files=true` requires one authenticated standalone file per routed group in order, including any intervening dense blocks. The GGUF validator still checks model metadata and all tensor shapes.
* Set `MOENET_GPU_JOIN_ROWS=1024` to request the largest supported width or `16` for the control. Omission keeps single-frame execution. Set `MOENET_GPU_TIMING=1` to emit `MOENET_GPU_BATCH ID FRAMES ROWS MS DECODE_MS WAIT_MS QUEUED_MS` before individual `MOENET_GPU_SEGMENT` lines. The 24-byte RDG3/RDG4 response retains the wire width, rollback depth and actual persistent mixer bytes.
* Fixed `prompt_tokens` is a contract for every reset in that session. For variable lengths set `stream_marks=true`, omit the fixed length, and bracket each request with EXS1 start and end records. The four little-endian u32 fields are magic `0x31535845`, kind 1 or 2, prompt length or end position, and zero. Frames outside those marks execute singly. Marks have no reply. Do not reuse an unmarked fixed-length plan for a shorter prompt.
* `prefill --keep PLAN.json` serves several connections, one after another, for a pinned remote coordinator and whole layers only. Both pipes then carry pieces: a length of 4 bytes, little-endian, and that many bytes, at most 1 MiB. Length 0 ends a connection, and the worker answers with length 0 once its running batch is done and its state is that of a new process. Everything before that answer belongs to the old connection, everything after it to the next one, which begins with the greeting. Closed input ends the worker, as without `--keep`, and so does every error. `probe` says `"keep":true` if the worker has this command.
* This is the Rust plan-based residual protocol. Do not substitute the executable directly into the fork's production launcher. Its native library identity, allocation and expert placement attestations, shared-memory handoff, synthetic warm seeks, normalized tail returns and live MBL1 border traffic require additional integration. The worker rejects unsupported modes. The planner can exclude border stages without advertising border execution. The existing engine remains the baseline.

## Reproducing the comparison

Use an isolated release build with `cuda,intel,qualification` and the same CUDA image configuration as [the previous qualification](CONTEXT.md). Use an authenticated copy of the [untouched comparison worker](DEVICE-RESULTS.md) from `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88` and its matching CUDA library. The [benchmark](tests/native/joined-bench.mjs) checks both binary digests, checkpoint pins, PCI and product identity, matrix paths, readiness and actual timings. It requires real multi-frame execution on the joined side. This baseline predates the separate experimental large-batches branch.

Supply a directory containing the two `nano-eager.json` and `flash-eager.json` input templates described in [the residency test](CONTEXT.md). The harness takes their checkpoint pins and device, selects Nano physical blocks 3 and 4 or Flash block 3, and writes new private worker plans. Use a fresh output path for every run. Check available VRAM first. This command runs both models without concurrent card use.

```powershell
node rust-port/tests/native/joined-bench.mjs --worker $rust --fork $control --plans $plans --layer $flashLayer01 --layer-files --out $results --family both --rows 2065 --depth 128 --limit 1024 --warm 2 --starts 3 --single --wait 120
```

For Flash, `--layer-files` selects the same pinned 6,232,566,400-byte standalone layer for both workers. Omitting it verifies the Rust route through all three target shards. Nano uses the same monolithic target file on each side. The Rust worker hashes its inputs at startup. Cold process time includes that validation. Caches are not flushed. Report time to ready separately from resident service. With multiple starts the harness reverses order on alternate starts.

The default quiet gate requires CPU and GPU at or below 20%, sufficient device memory and host RAM. A second sample after startup and CPU measurements throughout can disqualify an admitted run. `--diagnostic` permits host contention, retains the GPU preflight and always marks the record contested. `--single` adds the Rust 16-row control. Keep raw plans, payloads and logs under `results/local/` only.

### Local evidence, 31 December 2026

Windows x86-64, Ryzen 9 9950X3D, RTX 5090, driver 610.88, CUDA 13.2.51, Rust 1.97.1 with device nightly 2026-08-12, Node 22.23.2. Source base `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local Rust patch. The final CUDA worker SHA-256 is `69f9b469ab98a69b9ae8858004a00ca3381ba4c54163cc9836be5e9db7e5171a`. No changes to tracked engine files. Neither the initial 45-second gate nor the final 75-second gate admitted the host. Both recorded 100% CPU at timeout. No jobs were interrupted.

Each request consists of deterministic FP32 residuals at 2,065 positions, 129 full frames and one final row, with a 4,096-position cache. This crosses the 2,048-key sparse selection transition. One process start per side, then two resident repeats with increasing sequence IDs and reset to position zero. All comparisons cover worker outputs. These are not complete target graphs, draft traces, token generation rates, or end-to-end LAN sessions.

**Diagnostic results only.** Each value after startup is a sequence of three independent request measurements in milliseconds, starting with the first request after admission. Wall time covers pipe transfer, worker execution and response consumption. Service sums one backend service interval per physical invocation, including host packing and state operations. The worker call count includes the short tail.

| Model | Worker | Ready, s | Request wall, ms | Worker service, ms | Calls |
| --- | --- | ---: | ---: | ---: | ---: |
| Nano | Rust joined | 37.29 | 914.39 / 1576.30 / 812.13 | 239.26 / 131.83 / 131.45 | 5 / 5 / 6 |
| Nano | Rust serial | 57.45 | 586.17 / 677.56 / 496.23 | 303.95 / 373.73 / 281.54 | 130 / 130 / 130 |
| Nano | Untouched CUDA fork | 2.51 | 493.02 / 445.54 / 438.37 | 306.13 / 298.77 / 297.73 | 130 / 130 / 130 |
| Flash | Rust joined | 17.79 | 848.99 / 670.29 / 636.65 | 355.63 / 292.56 / 281.87 | 5 / 5 / 5 |
| Flash | Rust serial | 12.90 | 1840.04 / 981.41 / 717.21 | 1030.13 / 483.88 / 356.01 | 130 / 130 / 130 |
| Flash | Untouched CUDA fork | 5.57 | 1484.44 / 2054.37 / 2091.01 | 918.94 / 1440.26 / 1418.70 | 130 / 130 / 130 |

* Nano matched 19,031,040 binary32 words per request. Output SHA-256 is `8f60e9541cb2372d0117c623a473c56ce48957251d4a4670b1fe7abc3c71caf0`.
* Flash matched 34,890,240 binary32 words per request. Output SHA-256 is `26841df6f2226a60631af37fd335f0f12daa4677359d27d7672f1b080292bb5d`.

All three joined requests of each family reached 1,024 rows in a single invocation and ended on a separate one-row frame. All 130 original frame headers returned in order. The measured depth was 128. Each serial control had only one outstanding request frame. These comparisons measure the combination of read-ahead and worker grouping. They do not isolate the cost of the GPU kernels alone.

**Nano's worker service improved while its wall time regressed in this sample.** Averaging the two resident requests, joined Nano spent 132 ms in service versus 298 ms for the fork. The caller observed 1,194 ms versus 442 ms. The corresponding Flash means were 287 versus 1,429 ms in service and 653 versus 2,073 ms at the caller. These are two observations per path under nearly 100% CPU load. They cannot rank the engines. A follow-up trace should separate pipe writes, CPU scheduling, response drain and copies from GPU time. Profile the second device probe and checkpoint authentication separately. Serial and joined startup both remain substantially slower than the fork on these fixtures.

The earlier worker `7b12648260e69f203fa302ed098421a8ee52d23f67525f170d518ddc7633e7e9` also matched both residual digests using raw checkpoints. It opened and authenticated the full Flash target in 256.51 seconds while the fork started from a single layer. That asymmetry motivated the separate standalone file option. The matched-file measurements above use the later binary. They still include a Rust input hash on every new process.

**Keep the optimization opt-in.** These trials are useful for regression testing and show that combining frames actually happened. They cannot establish a low-contention advantage. The host was saturated. In particular, the same fork's two resident Flash measurements in the earlier diagnostic took 815 and 616 ms, substantially less than in the matched-file run. Compare multiple alternating starts and the same device and load envelope before changing a default. The experiment does not establish numerical equality for every kernel, precision, prompt or GPU.

### Smaller negotiated window

An additional test used depth 16 with the same 1,024-row user ceiling and no serial Rust control. Both workers acknowledged the resulting 128-row limit. Each of the three requests per model matched the full-window digest and the live fork. These measurements are also contested.

| Model | Worker | Mean resident wall, ms | Mean resident service, ms | Calls per request |
| --- | --- | ---: | ---: | ---: |
| Nano | Rust joined | 573.11 | 246.48 | 39 / 44 / 42 |
| Nano | Untouched CUDA fork | 482.54 | 316.35 | 130 / 130 / 130 |
| Flash | Rust joined | 862.32 | 249.15 | 70 / 88 / 93 |
| Flash | Untouched CUDA fork | 1122.29 | 679.39 | 130 / 130 / 130 |

### Checks and limits

* 355 Verus checks verified with zero errors under `--no-cheating`. The compiled harness also passed. The core suite passed 186 tests with six ignored using CUDA, mapped, parallel and SIMD features. The release worker suite passed 43 with six ignored. The separate comparison binary passed 33 with six ignored. Device Clippy passed with warnings denied. An additional non-qualification CUDA and Intel build check passed with the existing unused generation guard warning.
* The Rust sender and actual worker queue exchanged synthetic data across three marked resident requests in each of three configurations, including legacy eight-row frames. Negative tests include malformed headers, wrong block, stale and reordered responses, truncated or nonfinite input, invalid rewinds, gaps, request boundaries and failed compute. MSG2 tests cover the 65,536 boundary. Live RTX 5090 captures used fixed prompt lengths. The Rust reporting API also reconstructed the observed joined and serial timings from the retained logs.
* The port's Node suite passed 69 tests. On the baseline checkout `npm.cmd test` passed 756 with one platform skip in a Visual Studio developer shell. An earlier run used a mixed-separator temporary directory and failed a path equality assertion in the transfer fixtures. Repeating with a resolved native path and the build toolchain fixed that invocation. No baseline tests were changed.
* This round tests physical CUDA matrix execution for MXFP4 with the native signed INT8 activation path. Physical HIP, Intel, Apple, multi-GPU, local-network and WAN tests, other weight formats, exact wider coordinator math, generation performance and full production launcher integration are outside this evidence.
