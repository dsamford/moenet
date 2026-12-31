# R9700 kernel qualification

**Keep AMD sessions staged.** The default and `"auto"` bypass all HIP peer probes. Verify zero direct bytes on each AMD link. Run the [separate no-model qualification](HIP-SAFETY.md) only on a reserved pair. A passing transfer test does not promote peer DMA to session use.

Use a clean worktree at the published Rust commit. Follow [the end-to-end qualification plan](NATIVE-ROUND.md) for column-parallel projections, drafting and sampling. Use the existing fork only as a separate process. The Rust tree before the patch is identical at `ae7f8fd`, `da5ac22` and `03ee533` (tree `2eebd3049ecf6e7261129f73049c135bdcd01ec4`). Preserve the clean integrated worker for a separate comparison. Record the source commit and any patch hash, HIP compiler, driver, device PCI identity, power limit, model digests and load with each result. Keep the Windows registration service and active workers unchanged.

## What the lab has established

The remote test of **unmodified ae7f8fd** used one R9700, calibrated weights and real text. It covered Nano blocks 0–11. At 40 rows the reported median differences against the CPU reference were 2e-8 for block 3 and 2e-7 for block 4, with worst rows at 1e-4 and 2e-4. The nine expert blocks matched bitwise across 16 and 512 rows, rollback and reset. Across engines the lab reported 90% of the 2,064 rows within 1.5%. This is a separate sensitivity observation. The first 16-row timing was 23.9 ms for Rust versus 9.3 ms for #74 HIP, a 2.57× latency ratio. **Repeat that exact nine-block test first.** The patch has no physical R9700 timing yet.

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

`MOENET_GFX1201` is read once in a new HIP process. Unset or `off` is the control. `all` enables the candidates. Use comma-separated subsets to isolate contributions. Matrix changes require a matrix or auto plan. The executable selects by actual ISA. There is no gfx override.

| Flag | Change and exactness constraint |
|---|---|
| `matrix` | Use 16 live WMMA rows on eligible dense work. For compact expert batches pair adjacent eight-job records relative to each expert's first record. Keep the 10-word record and skip the second record in each pair. Short ungrouped prompts retain the old grouping. |
| `experts` | GPU transpose of each 16-column MXFP4 panel into 256 bytes of paired nibbles plus 16 original exponents. Works with eager banks and page uploads. No dequantized weight cache. |
| `dense`, `vocab` | Separately pack eligible dense and output Q8_0 panels into two aligned K16 fragments plus 16 original half scales. K must divide into 512-element tiles and N into 16 columns. Upload borrows existing scratch. The persistent byte count is unchanged. The token embedding stays row-addressable. |
| `reuse` | With `dense` or `vocab`, two independent 16-row accumulators reuse one decoded panel for up to 32 rows. Each K32 integer dot completes before its scale multiplication and FP32 FMA. |
| `attention` | Share keys across eight heads, then values across four. Fuse value and gather while retaining each 64-key FMA chain, ordered sums and the original softmax. Used at eight or more live queries. |
| `index` | Eight-query index scoring, four histogram passes over ordered FP32 bytes and one position-stable scatter. Preserve causal limits, ties and original head order. |
| `recurrent` | Normalize query and keys once, update two adjacent value channels per wave and retain the ordered FP32 reduction tree and rollback slots. |
| `router` | Four-row FP32 gate reuse and one wave per top-ten selection. Preserve lower-ID ties, ascending output IDs and unbiased sigmoid weights. |

The FP32 kernels use wave operations and ordered FMAs. Replacing these reductions with lower-precision matrix operations would need a separate numerical profile. The 16/32-row signed WMMA and packing kernels are original implementations. No Radiance code or DFlash2 weights are bundled. The optional `tensor_parallel` mode splits mixer output and feed-forward projections in every target block. Test it with and without expert sharding. Score reductions, recurrent state updates and routing remain on the owner.

## Build and validate

Use a free card and a fresh cache. Local cross-compilation used ROCm 7.1.1 Clang 20 under WSL. The lab's reported ROCm 10.1 build was for the old source. Repeat this build with the lab SDK. Record failed gates and keep raw output private.

```sh
export ROCM_PATH=/opt/rocm MOENET_HIP_TARGET=gfx1201
export CARGO_TARGET_DIR="$PWD/.cache/rdna4-candidate"
d=rust-port/device/Cargo.toml
cargo +1.97.1 build --release --locked --manifest-path "$d" --features hip,qualification
cargo +1.97.1 test --release --locked --manifest-path "$d" --features hip,qualification --bins
cargo +1.97.1 test --release --locked --manifest-path rust-port/accelerator/Cargo.toml --lib
worker="$CARGO_TARGET_DIR/release/moenet-gpu"
"$worker" probe hip 0
MOENET_TEST_DEVICE=0 cargo +1.97.1 test --release --locked --manifest-path "$d" \
  --features hip,qualification --bin moenet-gpu -- gfx1201 --ignored --test-threads=1 --nocapture
```

Four physical tests compare packed bytes, guards, matrix results, stable picks including one million ties, routing, causal tails, recurrent states and readout. Always require exact same-card results. The 5090 control archive contains only six synthetic product arrays. Unzip it into a private directory and set `MX` to the absolute directory. Each size and SHA-256 is checked against [vectors.json](tests/native/vectors.json). Use the same fixture generator as the existing operator checks.

```sh
# Only the deterministic fixture writer is used from this example.
cargo +1.97.1 build --release --locked --manifest-path rust-port/Cargo.toml --features cuda --example cuda_experts
GEN="$CARGO_TARGET_DIR/release/examples/cuda_experts"
op=rust-port/tests/native/operator-check.mjs
MOENET_GFX1201=off node "$op" --rust-gpu --generator "$GEN" --runner "$worker" \
  --backend hip --device 0 --path matrix --repeats 3 --id amd-control --mx-reference "$MX"
MOENET_GFX1201=all node "$op" --rust-gpu --generator "$GEN" --runner "$worker" \
  --backend hip --device 0 --path matrix --repeats 3 --id amd-candidate --batch-rows 512 \
  --mx-reference "$MX" --same-card "$PWD/results/local/amd-control"
```

The default remains exact. The explicit non-CUDA MXFP4 comparison is **numerical only** on any digest mismatch. Provisional limits are maximum absolute error 1e-3 and maximum relative L2 error 1e-5 **per expert product**. Both limits must pass. The vector L2 bound is a new conservative lab proposal. Inspect maxima before accepting it. Zero reference vectors require zero error. Median error alone cannot pass. Q8_0, FP16, CUDA, repeated copies, warm runs and requested same-card comparisons stay exact. For diagnosis run a single-copy check with `MOENET_OPERATOR_TRACE=1` and compare the two traces using `node rust-port/tests/native/operator-trace.mjs CUDA.f32.trace HIP.f32.trace`. The first changed stage distinguishes input packing, projection, activation, second packing and output. An activation mismatch alone cannot attribute drift to exp2 versus reciprocal.

## Measure the nine-block gap

Use the same real text or pinned residual input and absolute paths in a single-stage HIP matrix plan with the same block span. Use Node 22+. This is a local `run` plan, not a WAN plan. The runner gates CPU, idle GPU and free VRAM and reverses profile order between starts. It verifies every output byte against the first control, both replay hashes, device, profile, and tile order. A full checkpoint read and model setup belong in cold time. Segment times exclude file setup, CPU vocabulary work and the extra replay checks. If a profile does not exercise a particular shape, do not count it as a kernel benchmark.

```sh
node rust-port/tests/native/r9700-ab.mjs --worker "$worker" --plan "$PLAN" \
  --out "$PWD/results/local/rdna4-ab" --widths 16,512 \
  --profiles off:matrix:experts:dense,reuse:attention,index:recurrent:router:all --starts 3 --wait 120
```

Repeat at 4, 8, 32, 64, 128, 256 and 1,024 rows within the admitted VRAM budget. Compare individual kernels on the same device and format, then the nine blocks, then end-to-end. The local run plan applies a CPU head if logits are requested. Use `draft-check` or GPU `generate` for the packed vocabulary. Keep the best quiet, exact configuration per shape. Avoid conflating fast prompt processing with decode throughput. Run the combined coordinator's separate two-resident-request test with forced rollback over the simulated 42 ms link, then the live route. Keep network frames at 16. Record coordinator, target microbatch, worker join and flow-control widths separately. Use the separate [Rust TLS endpoint](transport/README.md) for protected links with the existing controller. Registration and application-level admission stay with the controller.
