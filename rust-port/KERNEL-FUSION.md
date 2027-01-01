# Nano and Flash kernel fusion

The one-row RTX 5090 target schedule removes **180 launches on Nano** and **228 on Flash** per pass through the blocks. On the 27-token comparison fixture both schedules reproduce every block and the final logits of the untouched fork. The timing runs failed the CPU-load gate. Remeasure before making a throughput claim or enabling a wider default.

## Execution policy

`MOENET_FUSION` is read when opening each Rust engine. The worker logs `kernel_fusion`. Use a fresh process when changing settings.

| Value | Selection |
|---|---|
| unset or `auto` | `Decode` only for the NVIDIA GeForce RTX 5090 on the SM120 matrix path. Apply all eligible fusions to a one-row invocation and leave wider calls unchanged. An R9700 with gfx1201 kernels uses `all`. All other devices keep separate launches. |
| `off` | Separate kernels for the control. |
| `residual` | Pair the two routed residual reads. Combine the mixer update and FFN normalization when a feed-forward block exists. |
| `all` | Also produce INT8 codes and scales in eligible normalization kernels, and group short expert rows while packing their inputs. |

See [dispatch](device/src/graph.rs), [residual reductions](device/src/residual.rs), [packing](device/src/projection.rs), [recurrence](device/src/recurrent.rs) and [grouping](device/src/group.rs). Independent workgroups read the same immutable residual into different arenas. For an in-place write followed by FFN normalization, the original physical lane owns each updated column. The reduction still uses 1,024 logical lanes. The four code bytes come from the same K32 scale and rounding as the separate packer. The Flash tail participates in all shuffles and only valid blocks store. Expert combination keeps the same ordered FP32 reduction. Grouping and packing use independent workgroups up to 16 rows.

A packed handoff belongs to the immediate consumer and the checked shape. GGML arithmetic keeps its own graph. A column helper that needs floats retains its float handoff. There is no new inference library, reduction across devices, change to ownership of weights, or change to staged transfers.

## RTX 5090 comparison on Windows

Source basis `2ea57834b4c3bfa929f9a0f0288b3bd1f096a54f` plus the isolated Rust changes. The workspace outside the port was `b29265e`. The reference CUDA DLL is from the untouched `e6b5e0e78fbadefd2c0c0663e3e8bea7d0288e88` export, SHA-256 `e7c459237c48379b071909650d988eeffd028fa35d2966530d21f4c39b3d2db5`. Only the qualification comparator loads it. The real generation worker runs native Rust independently.

GeForce RTX 5090, ordinal 0, SM120 cubin on driver 610.88, Ryzen 9 9950X3D, Windows x64, Rust 1.97.1, device nightly-2026-08-12, CUDA toolkit 13.2, Node 22.23.2. Release `cuda,qualification`, matrix INT8 activations, pinned MXFP4 experts and Q8_0 head. One Nano file and all three Flash shards were hashed before use. GPU activity before Nano and Flash was 6% and 2% with 26,226 and 26,433 MiB free respectively.

The comparison used binary SHA-256 `60b5d2b6324ba6f90d911c9d863bb956c36e119967a82b82c8828fd9e8da3565`. The primary one-row run used the full fused schedule. The sweep explicitly selects all or off for every width. The later default restriction and INT8 transport changes are outside this comparison. The exact same CUDA kernels are used by both builds. The comparator keeps a pair of loaded blocks, rotates through all six orders of the three arms and resets state before each pass. Each cell is the median of six warm rounds, after summing elapsed time across matching blocks and dividing by the number of steps. Short last steps are included. The primary audit also checks reset and rewinds. Dispatch counts are actual Rust queue submissions, reconciled against segment logs including separate setup and replay counts.

| Model | Max rows | Steps | Rust launches off → all per step | Rust off ms | Rust all ms | Fork ms |
|---|---:|---:|---:|---:|---:|---:|
| Nano | 1 | 27 | 932 → 752 | 36.91 | 31.65 | 30.26 |
| Nano | 4 | 7 | 932 → 752 | 35.60 | 39.88 | 36.77 |
| Nano | 8 | 4 | 932 → 752 | 38.50 | 46.68 | 55.28 |
| Nano | 16 | 2 | 932 → 752 | 52.41 | 46.72 | 60.27 |
| Flash | 1 | 27 | 1,200 → 972 | 41.47 | 39.95 | 37.27 |
| Flash | 4 | 7 | 1,200 → 972 | 49.70 | 48.02 | 48.42 |
| Flash | 8 | 4 | 1,200 → 972 | 61.48 | 59.33 | 61.79 |
| Flash | 16 | 2 | 1,200 → 972 | 82.14 | 80.33 | 90.10 |

Host load averaged **99.27% for Nano and 91.76% for Flash**. Both failed the before, during and after gates. Nano at eight rows was slower in all six rounds. At one row the fused schedule won five of six comparisons against separate Rust launches on each model and the fork had the lower median on both. Times include a blocking residual handoff at each block. They exclude model loading, the final vocabulary head, sampling and speculative work. Do not convert these figures to generation rates or compare them directly to the lab's 1,124 launches on two R9700s. The self-contained Rust control uses the same build as the fused arm.

| Check on fixed 27-token prompt | Nano | Flash |
|---|---:|---:|
| Blocks | 40 | 52 |
| Binary32 residual values per pass | 9,953,280 | 23,721,984 |
| Binary32 final logits | 7,077,888 | 7,077,888 |
| Matching archived block and logit digests | All | All |

The [archived vectors](tests/native/full-vectors.json) passed independent post-run verification. Each width and each warm arm checked every residual against the same reference. Both models scored 20 of 26 next-token predictions on this small prompt. This fixture tests numerical parity. It cannot establish answer quality, long-context behavior or the effects of lossy transmission.

## CUDA mixer kernels

Independent of fusion, `MOENET_CUDA_KERNELS` selects the mixer kernels of an NVIDIA card. It is read once per process. Unset means `all`, `off` keeps the earlier kernels, and a comma-separated subset isolates contributions. Every setting writes the same bits.

| Name | Kernels | What one 32-lane warp holds |
|---|---|---|
| `attention` | [attn_score_eight, attn_value_sixteen, attn_gather_eight](device/src/attention_wide.rs) | Eight query heads for 64 keys. Values: 16 heads per thread. |
| `recurrent` | [rnn_update_eight](device/src/recurrent_wide.rs), after `rnn_prepare` at every width | Eight state rows of one head. Sums take nine lane exchanges for eight rows instead of 40. |
| `dense` | [matrix_bundle_sixteen, matrix_project_sixteen](device/matrix_wide.rs) from 256 groups | One 16 by 32 weight tile for 16 input rows. |
| `router` | [router_project_eight](device/float_cuda.rs) from 32 rows | One router output for eight input rows. |
| `pack` | [pack_codes_wide](device/src/packing_wide.rs) | One block of 32 codes, without shared memory or a barrier. |

On a reserved card, `cuda::mixer_tests::cuda_wide_mixer_kernels` compares both sets, including every untouched word around the live scores and partial values.

## Reproduce

Follow [device build instructions](DEVICE.md) with a fresh target and the [pinned CUDA reference](CUDA-RESULTS.md). Reserve the card, record CPU load and use new local output names. Generate one private case per family. Supply the three original Flash shards in order. In each generated case add `"tile":1` and `"fusion_sweep":true`. The sweep is optional and deliberately much more expensive than the primary run.

```text
cargo +1.97.1 build --locked --release --manifest-path rust-port/device/Cargo.toml --features cuda,qualification --bins
node rust-port/tests/native/full-case.mjs CASE.json REFERENCE_DEVICE.json auto PART1 [PART2 PART3]
node rust-port/tests/native/compare-full.mjs NEW_ID COMPARATOR CASE.json --wait 300
node rust-port/tests/native/bench-report.mjs results/local/NEW_ID CASE.json COMPARATOR
```

The comparison recorder strips engine overrides. The explicit sweep controls are inside the qualification binary. `--allow-loaded` was used here for correctness and dispatch evidence. A report exit status of 2 rejects timing. The raw runs are `rust-f27-nano-1-sweep` and `rust-f27-flash-1-sweep` in local results. Never distribute their private plans or logs.

For an independent kernel check set `MOENET_TEST_BACKEND=cuda` and `MOENET_TEST_DEVICE=0` on a reserved device. Run `cargo +1.97.1 test --locked --release --manifest-path rust-port/device/Cargo.toml --features cuda,qualification --bin moenet-gpu -- --ignored --exact stage::graph::fusion_tests::native_fusion_exact --nocapture`. The 5090 passed 90 GPU comparisons across both families at 1, 3, 8, 9 and 16 rows, including 256- and 1,024-thread residual launches, guarded storage, signed zero, ties and tiny scales.

## Proof and test scope

[Verus](check.rs) verified 457 items with zero errors and the compiled harness passed. [Fusion proofs](fusion_bounds.rs) cover work partitioning, in-place column ownership, recurrent and tail indexing, K32 bounds, XOR partners and byte assembly. [Remote proofs](remote_bounds.rs) cover masks, rolling credits and wire geometry, including INT8 planes. These results exclude floating-point equivalence, compiler output, runtime progress and hardware timing.

### Qualification record

* Windows release CUDA host suites passed 79 tests for the comparator and 93 for the worker. Eight and nine hardware or data-dependent cases respectively were ignored by the standard commands. The synthetic GPU differential and pinned TLS test were also run explicitly. Release Clippy passed with warnings denied with and without qualification.
* WSL ROCm 10.1.0 cross-build, 21 ISA targets from gfx906 through gfx1201. HIP host suites passed 72 and 86 tests with 10 and 11 skipped respectively. Windows Intel qualification passed 85 worker tests with six ignored. Device execution on AMD, Intel and Apple is outstanding.
* Windows transport passed 11 Rust tests and 24 Node loopback groups. The distributed test also passed FP32, residual-only, INT8 readouts, and INT8 readouts plus residuals. At depth two it holds reply two until receipt of frame three to check rolling admission. Loopback checks do not establish WAN performance.
* The isolated patched checkout passed 94 Rust-port Node tests. On unmodified `2ea5783`, `npm.cmd test` reported 1,623 passed, 45 skipped and one three-second timing assertion in `gpu-chain.test.mjs` under contention. All 23 tests in that file passed on the isolated rerun.

See the [R9700 handoff](R9700-HANDOFF.md) for the separate three-exchange experiment. The [distributed DFlash2 checks](DISTRIBUTED-DFLASH2.md) distinguish residual precision from the four remotely returned features.
