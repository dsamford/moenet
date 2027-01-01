# R9700 kernel qualification

**Keep AMD sessions staged.** The default and `"auto"` bypass all HIP peer probes. Verify zero direct bytes on each AMD link. Run the [separate no-model qualification](HIP-SAFETY.md) only on a reserved pair. A passing transfer test does not promote peer DMA to session use.

Use a clean worktree at the published Rust commit. Follow [the end-to-end qualification plan](NATIVE-ROUND.md) for column-parallel projections, drafting and sampling. Use the existing fork only as a separate process. The Rust tree before the patch is identical at `ae7f8fd`, `da5ac22` and `03ee533` (tree `2eebd3049ecf6e7261129f73049c135bdcd01ec4`). Preserve the clean integrated worker for a separate comparison. Record the source commit and any patch hash, HIP compiler, driver, device PCI identity, power limit, model digests and load with each result. Keep the Windows registration service and active workers unchanged.

## Next R9700 runs

The lab reports that at `2ea5783` staged, unset and auto used zero direct bytes, with matching Nano tokens, logits, reset and rollback in both layouts. Those runs did not cover Flash or a remote drafter. Keep the separate vocabulary fixture allocation fix and mapped-host work in the lab branch. The [fusion patch](KERNEL-FUSION.md) touches only a test constructor in `split.rs`. Its HIP kernels are opt-in.

1. On a free card, in a fresh ROCm 10.1.0 build, run the native differential first. Set `MOENET_TEST_BACKEND=hip` and `MOENET_TEST_DEVICE=0`. Use `cargo +1.97.1 test --locked --release --manifest-path rust-port/device/Cargo.toml --features hip,qualification --bin moenet-gpu -- --ignored --exact stage::graph::fusion_tests::native_fusion_exact --nocapture`. Confirm one selected test. Run the vocabulary test after incorporating the allocation fix.
2. Start a fresh process with `MOENET_FUSION=off`, then `residual`, then `all`. Hold `MOENET_GFX1201`, weights, clocks, cache and transfer mode fixed. Check all stage output bits, reset, rewind, prefix and decode hashes, and actual dispatch counts. Test 1, 4, 8 and 16 rows on Nano and Flash. Repeat at 128 and 512 before broadening use. Keep the same fusion profile on both sides of every split comparison.
3. For [distributed Nano](DISTRIBUTED-DFLASH2.md), compare the pinned float32 control, features-only INT8, then both INT8 on loopback before a simulated 42 ms link. Record traffic in both directions, acceptance, rejected rows, timing and the quality check separately. Use one contiguous interval per site. Leave direct HIP access disabled.

### Three exchanges per routed block

Proceed through the single-block and seven-block experiments only, on a separate opt-in HIP branch. The lab owns the layout and mapped transfers. Keep the existing exact staged path. At 29–30 µs per bidirectional exchange, 100 exchanges would cost about 2.9–3.0 ms before overlap. The projected 65–74 tokens/s also assumes a split head and launch improvements. The seven-block test cannot establish that output rate.

Use recorded routed inputs and split channels within every expert. Compare the mixer, latent sum before the norm, FFN contribution and final residual on each card. Fix the accumulation order. Require identical repeat bytes and agreement between cards on all replicated residuals, router IDs and weights. Record errors versus the single-card control separately. Run the existing cancellation and missing-copy checks before real hardware. Time the complete queue through the final wait, including all exchanges. Recheck the 5.6 ms one-card control under matched load. Rotate order and report individual runs and medians for blocks 3–9 with four rows.

* At or below 4.0 ms, present the evidence for a whole-model decision.
* Above 4.5 ms, stop and keep whole layers.
* In between, profile both queues and exchanges before deciding.

Do not promote changed FP32 addition order without a Rust-specific paired 840-question run with a 95% lower confidence bound strictly above −2 percentage points. Keep the original exact mode selectable. CUDA requires separate exchange measurements and thresholds.

## Test order for this revision

1. Use the exact published SHA and ROCm 10.1.0. Keep ordinary sessions staged. Before a card run, follow [HIP fault and cancellation checks](HIP-SAFETY.md) and the [pinned TLS and DFlash2 loopback](DISTRIBUTED-DFLASH2.md#before-reserving-cards). Update the CPU simulator for the private peer verifier. Require a healthy 500 ms job to complete before cancellation and reject each of the six intentionally dropped peer transfers. Use only the simulator for destructive failure tests.
2. On a reserved card run the four baseline kernel tests below. Run the short vocabulary test separately on the lab's labeled fixture fix. Separate the 1–8-row Q8_0 vocabulary results from larger batches. Run the exact prefix and rollback audits on Nano and Flash before any performance decision. Keep the new kernel flags opt-in. Do not promote an all-kernel profile from block-only evidence.
3. Reserve a pair separately for the isolated transfer check. Model runs stay staged. Compare whole layers and column splits, then [distributed DFlash2](DISTRIBUTED-DFLASH2.md) on pinned loopback before the simulated link. Include different layer cuts, a prompt with rejections, greedy and seeded generation, and a no-draft baseline. Use the existing Flash MTP control.
4. The two-card lab owns the proposed [mapped-host exchange benchmark and bit-exact copy PR](R9700-EXCHANGE.md). There is no competing mapped implementation in this revision. Keep the three-exchange arithmetic experiment separate.

## What the lab has established

The remote test of **unmodified ae7f8fd** used one R9700, calibrated weights and real text. It covered Nano blocks 0–11. At 40 rows the reported median differences against the CPU reference were 2e-8 for block 3 and 2e-7 for block 4, with worst rows at 1e-4 and 2e-4. The nine expert blocks matched bitwise across 16 and 512 rows, rollback and reset. Across engines the lab reported 90% of the 2,064 rows within 1.5%. This is a separate sensitivity observation. The first 16-row timing was 23.9 ms for Rust versus 9.3 ms for #74 HIP, a 2.57× latency ratio. **Repeat that exact nine-block test first.** There are no physical timings yet for this exact revision.

The later seven-layer trial on a busy machine reported 8.7 to 5.6 ms at four rows and 21.1 to 9.9 ms at 16 rows with identical bytes. The separate two-card whole-layer trace at `51a3d8b` measured about 35 ms per token without drafting, including a 4.2 ms vocabulary read, 2.6 ms for 1,124 launches and 0.6 ms for host copies. The lab reported 1.43 ms for its own vocabulary kernel. Treat these as profiling leads. Remeasure the head independently and inside generation with the current weights and clock limits.

The two-card figures below were reported by the lab for 16,384 prompt tokens and 1,024 generated tokens on a repetitive prompt, one start each, 210 W per card. They are external targets. None is a Rust result.

| Two R9700s | Prompt tokens/s | Output tokens/s |
|---|---:|---:|
| #74 with its own drafting | 1,513 | 75–79 |
| Radiance 2.12 adapted for calibrated weights, Q8 head, no draft | 7,164–7,725 | 109 |
| IQ8R, no draft | 10,262–11,417 | 141 |
| Calibrated weights, DFlash2, three guesses | 6,979–7,690 | 247–250 |
| IQ8R, DFlash2, three guesses | 9,847–11,295 | 289–292 |

Both DFlash2 runs accepted 722 of 906 guesses. Compare equal drafters and report acceptance. The 5.2 ms output projection belonged to an earlier BF16-head build. Rust uses the encoded head from the file and keeps Q8_0 calibration bytes. Keep Radiance's FP8 expert-input results separate from signed INT8, label IQ8R separately, and record the exact local 2.14 build and changes before ranking it. The older modified 2.13 measurements cannot establish 2.14 performance. The 840-question paired quality test is still required. Report the paired 95% lower bound against the lab's −2 percentage point criterion.

## Native gfx1201 paths

`MOENET_GFX1201` is read once in a new HIP process. Unset or `off` is the control. `all` keeps the previous candidate set. The short vocabulary projection requires explicit `vocab,short` or `all,short`. Use comma-separated subsets to isolate contributions. Matrix changes require a matrix or auto plan. The executable selects by actual ISA. There is no gfx override.

`all,joined` (or `joined` with `dense`) stores the mixer weights that share an input as one packed matrix: six in a recurrent layer, four in an attention layer. They then need one launch instead of six or four. The joined matrix replaces the separate ones and takes the same memory, and the arithmetic is the same. It needs Q8_0 mixer weights, otherwise the layer keeps its separate matrices. Column splits do not divide these weights, so they work with it. Compare `all` against `all,joined` and require identical bits.


`all,online` computes attention in one launch per row instead of two, with a running softmax and FP16 matrix instructions. It rounds the query and the shares to binary16. `all,online,precise` carries each of them as a sum of two binary16 numbers, about 22 bits. Both change the last bits of the output, so compare them with the CPU reference and not with the control's bits. A row's bits do not depend on the batch size. Use `precise`: on Nano blocks 3-9 its error against the CPU reference is the same as the control's, while `online` alone is about 3% above it.
