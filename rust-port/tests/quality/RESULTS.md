# Nano short-answer review

The Rust CPU target earned **18 of 24 points** on six fixed prompts. Three answers ended naturally. The other three exhausted their token caps. Those cutoffs count against instruction following. The table lists passing criteria by number from the [rubric](RUBRIC.md). Generated token counts include EOG when present.

| Question | Prompt tokens | Generated / limit | Words | Stop | Passed | Assessment |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Dependency scheduling | 96 | 170 / 170 | 84 | Cap | 1, 2, 3 | Correct parallel timelines, join times and critical paths, 12 via A–C–E and 14 via B–D–E. Final overlap sentence cut off. |
| Python closures | 88 | 59 / 165 | 26 | EOG | 1, 2, 3, 4 | Four nines from late binding. Capturing `i=i` on the lambda line gives 0, 1, 4, 9. |
| Constrained packing | 104 | 180 / 180 | 83 | Cap | 1, 2, 3 | Lists 33, 32, 34, 33 and 32 kg. Correctly breaks the tie in favor of 75 filters via one large and nine small boxes. Final recap cut off. |
| Base rates | 94 | 185 / 185 | 78 | Cap | 1, 2 | Correct counts 600 and 460. The headline says 60.0% even though the calculation gives 56.6% and correctly identifies the reversed conditional. The contradiction costs point 3. |
| Concurrent reservation | 95 | 85 / 185 | 44 | EOG | 1, 2, 3, 4 | Shows two successes and final zero. `SET free=0 WHERE id=? AND free=1` is a conditional decrement for the stated one-slot case. Checking zero affected rows detects failure. A general counter would require a broader guard and decrement. |
| Dispatch handover | 118 | 53 / 185 | 29 | EOG | 1, 2 | Correct train, track 5, 21:35 arrival and 21:20 inspection by Kai. It repeats the rejected track and original dispatch time, and writes one sentence instead of two. |

## Scope and reproducibility

These are human judgments of the captured responses using the fixed [prompts](cases.mjs) and four checks per task. The [replay digests](reviewed.mjs) record the token streams and visible answers of this single run. No independent repeat is claimed. Raw inputs, answers and run details are in `results/local/rust-pt17/quality/bounded/`. Only those six runs are scored. No generated code was executed.

The target was the complete 40-block MXFP4 Nano checkpoint on a Ryzen 9 9950X3D with eight CPU threads under Windows x86-64. The harness used greedy decoding from a reset state, with low effort and an empty reasoning block in each prompt. This limits conclusions about default chat behavior. Timing was collected at 99.7–100% host CPU utilization and is unsuitable for performance comparisons. These tasks do not exercise long context, Flash, draft execution, GPU inference or cross-engine parity.

- Source base `b29265ecdd7b9a0e8cfca670478910af71622c87` with local Rust work and the standalone [capture harness](answers.rs).
- Rust 1.97.1, release, native CPU, mapped, SIMD, parallel and device-rows features.
- Checkpoint SHA-256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`.
- Capture binary SHA-256 `2d11be649cdd5b7e53a13b1ffc8cbe96e7c2265a2180b6501553c3464ae9bbf3`.
- Fixture SHA-256 `5ef093e44ce52bc858d11a3ca25c9d63d7fa3426396560b33bb6e9c288c6065c`.

[Build and replay](README.md) in fresh directories. The measured run used a SHA-256 computed separately before capture. The current launcher repeats that full check before every run.
