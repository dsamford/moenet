# Expert residency, exact draft comparisons and long contexts

Use the [memory review](MOE-MEMORY.md) for the comparison with Radiance, Basalt, vLLM and Moenet. The commands below are local qualification tools. They require no deployment, registration or changes to the baseline engines.

## Which memory limit matters?

* During **prefill**, ten choices per token can cover nearly every expert in a wide batch. A stage that fits on its own can process every tile before its weights leave VRAM. The long test uses four contiguous ten-block stages on the same card. Each stage retains its own full FP16 attention and index caches and FP32 recurrent history for the pass. It writes FP32 residuals for the next pass, which checks their SHA-256 before retiring the file. Each complete Nano residual stream takes 36 GiB at 1,048,576 rows. Two simultaneous streams need 72 GiB of local disk. The stage approach trades disk space for device memory. It does not keep the earlier stages' KV caches available for an interactive continuation.
* During **decode**, `expert_slots` controls the up/down pairs retained on each unsplit routed block. A miss streams the selected encoded pair, preserving the native device math and the original route ordering. A scratch region that is dead after attention doubles as a CUDA repacking area. Multiple waves cover a selection wider than the available slots. Helper-owned layers retain the declared ownership. Omit this key when all weights fit or when comparing with the existing eager worker. The checkpoint remains necessary on the host. The checkpoint size stays fixed.
* **Positions** and **tiles** are independent. The native Rust plan's optional `capacity` is 4,096 through 1,048,576 inclusive and defaults to 4,096. A tile is at most 4,096 rows. Attention materializes index scores for up to 256 queries at a time. On SM80+ the large-window path reuses one index key across eight queries and selects a cutoff by four byte passes, breaking ties by causal position. It retains the entire prefix and the model's own 2,048-key selection rule. No rolling truncation, K/V requantization or position scaling is applied.
* **Budget** every stage separately. `budget_mib` caps planned device buffers. Reserve driver and allocator headroom as well. One arena addresses at most 2³²−1 words. If a large Flash plan cannot fit, partition the attention layers between stages. Validate model quality at every claimed length.

## Reproduction

Use the [device build procedure](DEVICE.md) with `cuda,qualification` and the pinned Rust and CUDA toolchains. Start with a new output directory. The CLI accepts a local native plan with validated shard file names and SHA-256 pins, plus a CUDA owner identified by product, ordinal and PCI address. Keep the plans, weights and captures private. In PowerShell set `$worker` to the release `moenet-gpu.exe`, `$nanoPlan` to a Nano native plan and `$results` to a fresh directory under results/local. The CLI defaults to a 20% preflight CPU ceiling. For an explicitly contested diagnostic run, `--max-cpu-pct 100` still records the load and flags the result.

```powershell
node rust-port/tests/native/window-test.mjs --mode long --worker $worker --plan $nanoPlan --out "$results/million" --capacity 1048576 --tile 512 --budget-mib 22000
node rust-port/tests/native/window-test.mjs --mode generate --worker $worker --plan $nanoPlan --out "$results/generate" --capacity 1048576 --cap 4608 --tile 16 --slots 48 --budget-mib 23000
```

The first command scores six distinct facts from the complete prefix. Origins are zero-based. A query's score is computed before its answer. Earlier queries have teacher-forced completions so the next filler is never shown as the correct answer. The last query at input length 1,048,576 asks for the oldest fact. A raw continuation, a correct top-1 retrieval and a complex chat answer are different measures. The GPU executes the 40 blocks. Embedding lookup, final readout and the six reference head projections use Rust on the host. No model request is sent over the network.

The second command uses one continuous greedy target session. It keeps the vocabulary projection on the last GPU and checks every logit for finiteness. It counts generated tokens including EOG, records a token-stream digest, samples available memory every 128 tokens and emits per-layer reuse and upload totals. The default prompt requests a long sequence of numbers as a capacity test. Supply an already templated UTF-8 prompt with `--prompt FILE` for another workload. Omitting `--cap` reserves the remaining positions. Explicit overcommit is rejected. Generating token number N uses the hidden state for token N−1. The last emitted token is not run through the model again. This test does not assess instruction following. See the [bounded chat rubric](tests/quality/RESULTS.md) and [longer normal chat](tests/quality/LONG.md).

To compare expert slots, copy a short native plan to two files per family in a private plans directory. Use one unsplit stage containing routed blocks, no output logits, 24 tokens and a 17-row tile. The files named `nano-eager.json` and `nano-paged.json` differ only by `"expert_slots":11` on the latter stage. Use the same convention for Flash. Each pair shares one authenticated set of shards.

```powershell
node rust-port/tests/native/resident-diff.mjs --worker $worker --plans $plans --out "$results/resident" --family both
```

## Numerical profiles

Keep the two reference contracts separate. The ordinary native graph continues to use the fork's custom projection and routing arithmetic. A CUDA draft plan with `"ggml":true` and `"path":"direct"` uses row-major weights and the GGML diagnostic arithmetic, including tensor instructions where selected. The ordinary direct and matrix comparison remains intact. The extra `--require-ggml` qualification checks GGML's own graph on supported CUDA devices. The GGML diagnostic currently rejects speculative windows that cross into sparse attention. Native target and normal native draft capacity are independent of that diagnostic limit.

The GGML path matches the reduction tree, Q8_1 rounding, activation, expert ordering, softmax and precision transitions of the pinned CUDA implementation. KQ for a single row uses paired floating-point operations. Multi-row KQ uses FP16 tensor products, dividing work according to the count of packed pairs. On the RTX 5090 wide Nano routed up uses an SM120a block-scaled MXFP4 kernel. The dedicated image is separate from the forward-compatible SM80 and legacy direct images. The ordinary signed-INT8 activation path remains unchanged. See [NVIDIA's PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).

The existing compact fixture checks proposed tokens, score margins and round hashes. The [additional comparisons](tests/native/DRAFT-WIDE.md) cover intermediate tensors, including committed rows that can diverge without changing the next token. Preserve a fresh trace directory for each qualification, separate from timed runs. `MOENET_DRAFT_TRACE` causes host readbacks in the qualification build only.

The [Verus driver](check.rs) exercises the executable guards. The proofs cover address ranges, partial launches, output ownership, expert remapping, generation reservations, state windows and rollback arithmetic. The CUDA compiler, device memory model, floating-point implementation, GGUF mapping and inference quality still require empirical checks.

## Local qualification, 31 December 2026

Source base `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the untracked Rust port. No tracked checkout changes. Windows x86-64, Ryzen 9 9950X3D, RTX 5090 32 GiB, driver 610.88, Rust 1.97.1, device Rust nightly 2026-08-12, CUDA 13.2.51. Worker features were `cuda,intel,qualification`. The later release worker's SHA-256 is `a0e1943a90bb4bb07832a9be4b26543222f1b8eb85126c880afcfbf6609cd195`. The long prefill ran on the earlier isolated binary `a39c76a160eb1a79a2826480f4d408c921f5ee2176274adc28a17ba0bd0fc26c`. It predates the draft arithmetic changes, active expert paging and the generation command. The table distinguishes these runs.

### Draft correctness

| Fixture | Nano | Flash |
| --- | ---: | ---: |
| Regular, 17 graph steps, compared capture buffers | 421/421 | 404/404 |
| Regular, proposed IDs and margins | 13/13 each | 13/13 each |
| Regular, round hashes | 4/4 | 4/4 |
| 8- and 16-row commits, compared capture buffers | 98/98 | 94/94 |
| 8- and 16-row fixture, subsequent proposals and round hashes | 2/2 each | 2/2 each |

These are finite comparisons with the pinned b13735 GGML CUDA engine. The regular run allocated 1,048,576 draft slots but used short histories. The wide comparison used 4,096 slots. A preliminary test matched the wide proposal hashes even though the 8-row committed expert states differed. GGML keeps the matrix-vector path at eight rows on this device. Moving the transition to above eight rows resolved the captured mismatch. See the [trace evidence and limitations](tests/native/DRAFT-WIDE.md). The profile remains opt-in.

### Timings under contention

The low-contention check did not admit this host. CPU utilization was 99.9–100% in the Nano runs. Flash CPU preflight was 100%. Each resident projection had eight warmups and 256 repeats. These are synchronized wall microseconds per batch, excluding load and setup, with graph capture disabled. No steady-state speed win over the fork is established.

| Target and operation | Reference | Rust |
| --- | ---: | ---: |
| Nano 1-row pair and input | 51.90 | 54.15 |
| Nano 1-row vocabulary and selection | 769.05 | 803.44 |
| Nano 16-row pair and input | 60.97 | 43.35 |
| Nano 16-row vocabulary and selection | 656.22 | 664.08 |
| Flash 16-row pair and input | 115.88 | 95.89 |
| Flash 16-row vocabulary and selection | 2,287.18 | 1,168.93 |

The Nano control was the untouched custom CUDA projection headers. All 4,613,154 output words matched. The fork's projection-only adapter fixes the width at 3,072, so the Flash reference here was the previous Rust build. The two Flash outputs had identical SHA-256 `c0e70c03f00fa3d08da5e479bb46b3c73866b80fac1ef1097906a963d995b337`. Flash graph correctness was separately checked against GGML. These measurements do not include drafting speed, target decode, routing traffic or sampling acceptance.

### Hardware and proof boundaries

The 5090 ran the resident-vs-eager synthetic GPU tests on MXFP4, Q8 and FP16. Sparse selection matched the previous kernels around the dense transition and at 4K and 8K. Independent position-order checks covered 1,048,576 scores, ties, negative values and signed zero. Intel offline direct and XMX builds for IDs `0xe211`, `0xe212`, `0xe223` passed 201 entry checks. The generated portable code keeps the HIP launch width separate from the CUDA graph profile. AMD, Intel and Apple hardware, other NVIDIA devices, peer GPUs and WAN execution were not tested in this pass.

### Million-token Nano run

All **1,048,576 tokens passed through every one of the 40 target blocks**. All six probes ranked the expected single token first. The last probe recovered the record at zero-based position 128. This is one synthetic archive with repeated distractors and teacher forcing. It establishes causal coverage and retrieval on this fixture. It does not establish arbitrary long-document reasoning, whole-model equality with the fork at 1M, or a Flash run of the same length.

| Fact | Source offset | Input length | Expected and predicted letter | Rank |
| --- | ---: | ---: | --- | ---: |
| Juniper Basin | 349,525 | 1,048,096 | W | 1 |
| Scarlet Maple | 256 | 1,048,192 | R | 1 |
| Copper Tundra | 786,432 | 1,048,288 | Q | 1 |
| Orbit Canyon | 524,288 | 1,048,384 | H | 1 |
| Topaz Viaduct | 384 | 1,048,480 | F | 1 |
| Kestrel Harbor | 128 | 1,048,576 | G | 1 |

* A 512-row tile and four ten-block passes needed 14.70, 17.80, 17.80 and 14.70 GiB of planned device buffers. The pinned target file was 53,382,640,032 bytes (49.72 GiB). This schedule did not require the entire model in VRAM. The file-backed host weights, device allocations outside the worker arena and residual files are separate costs.
* The three interstage streams passed hash verification. Active pass times were 542.60, 497.26, 539.74 and 452.39 seconds. Total wall time including authentication, loading and deliberate pauses for other device checks was 2,598.99 seconds. This was not a throughput contest.
* Token IDs as little-endian u32 had SHA-256 `503dd81caac64e05cb200460ddbdbadb60154d8e467e5cb106e9c92db1d398ec`. Final residuals had SHA-256 `f1985a0c2e16207a14439289665b89051ef246002752d9863f469f14a9bcc805`. The initial 4,096-row fixture had left earlier questions unfinished. It retrieved one of six and then predicted the next filler. The reported million-token run uses the corrected fixture described above.

### Answer quality

With normal low-effort prompting and a 2,048-token cap, Nano scored 22/24 across the six questions. It generated 2,608 tokens altogether. All six ended naturally and four earned full marks. The two misses concerned response length and an obsolete instruction in the handover. The short pilot used a different reasoning setup and scored 18/24. The improvement cannot be assigned to the increased token budget alone. Both suites used the Rust CPU target, independent of the sampled GPU projections.

### Continuous generation with paged experts

The later worker ran all 40 Nano blocks on one RTX 5090. It allocated a 1,048,576-position cache, processed a 51-token prompt at tile 16 and emitted **4,608 greedy tokens** without an end token. It stopped on the requested cap at 4,659 total positions. This covers the 2,048-key selection transition and crosses position 4,096 with live state. It starts a fresh request. It does not continue from the staged million-token prefill, exhaust the full generation window, or assess answer quality.

The 48-slot plan reported 20,167,525,352 bytes (18.78 GiB) of device buffers, including the output projection, before driver overhead. Across 28 routed blocks the worker reported 1,170,579 hits and 126,045 fills (90.28% hits) for **392.35 GiB** of encoded pair uploads. The result illustrates the cost of streaming even when most lookups hit. The worker reported 274.75 seconds wall time with 99.99% mean host CPU load. The generated token digest was `62f688e17e67db147385d67ac212342adc36c56b34b2c02913fed6633b8727de`. This workload used the Rust native matrix target with host embedding, host final normalization and greedy selection, and CUDA vocabulary projection. It was a stress test without speculative decoding or a paired fork output.

### Eager versus paged real checkpoints

Use this same 24-ID sequence for both targets. Each plan uses one unsplit stage with `first=0`, `end=4`, `capacity=4096`, `path=auto` and no vocabulary projection.

```json
[1,1244,351,9881,28723,2002,21424,370,1991,417,1219,523,2368,745,911,1274,421,112,520,44,98,1745,772,1]
```

The later worker authenticated the full MXFP4 files of each family once and ran **blocks 0 through 3** with 24 tokens, tile 17 and a seven-position rollback allowance. Block 3 is the first attention and routed block. A second pass reset the session and replayed the suffix of each tile after rewinding. Stored residuals matched bitwise across policies. Both GPU paths used the same CUDA matrix arithmetic.

| Model | Matching FP32 words | Eager GiB | 11 slots GiB | Fills over both passes and rewinds | First pass time, eager / paged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 221,184 | 2.038 | 0.478 | 330 | 4.78 / 96.19 ms |
| Flash | 405,504 | 6.928 | 1.470 | 270 | 11.60 / 584.27 ms |

These are allocated buffers and sums of timed segment calls, excluding model admission. CPU utilization exceeded 99% during each test. The eager pass always ran first. Small caches substantially reduced VRAM and increased miss traffic. The comparison supports using them when needed for capacity. It does not justify a default change, establish steady-state speed, or compare the fork. The output digests were `661af369c2652201333e1814a67bf8d71add3a56c93df9f351fe9701bde34d6c` and `c47878b55b3849c7a4ab289a9df6d557104349ceb3c812142b4887c502af7a75`, respectively.

### Worker width comparison across sparse attention

On the later worker, the same authenticated Nano MXFP4 file ran four real blocks, with three recurrent mixers and one attention mixer. The 24 IDs in the short run were cycled to fill 4,096 positions. Two independent `moenet-gpu run PLAN OUTPUT` calls used identical one-stage plans except for `tile` of 16 or 1,024. Both reset and repeated the entire sequence, rewinding and replaying seven positions at the end of each tile on the second pass. They produced bit-identical 150,994,944-byte files (37,748,736 FP32 words) and four matching pass digests of `6278930207ab6457a6cbbd291e234a491a7bfc66ffea47a25d64b100f4ffe1e6`.

The 16-row run used 2,186,731,396 device bytes and 576.68 ms of summed first-pass segment calls. At 1,024 rows these were 3,093,292,676 bytes and 393.85 ms. Both runs saw over 99.99% host load and ran once, in that order. These figures exclude admission and rollback work. No timing recommendation follows from them. They cover a local width change, without the fork, wire protocol, wider coordinator, other GPUs or a Flash width comparison.

### Regression record

Verus verified 341 obligations with zero errors and the executable checks passed. The core tests passed 170 with three ignored. Each GPU binary passed 33 with six ignored. The port's Node tests passed 63. With Node 22.23.2 on Windows the final `npm.cmd test` run passed 756 with one Linux-only skip using a fresh temporary directory inside the build cache. Earlier attempts reported intermittent Windows rename errors in the unchanged run-report suite. The final run required no source changes to that suite. See the [fork convergence audit](FORK-CONVERGENCE.md) for the separate integration checkout.
