# R9700 expert products and split interface

Based on `rust-read-ahead` at `67e510e`, including #78 at `564f6d2`. The opt-in setting is `MOENET_GFX1201=all,pack`. Plain `all` is the control. This change adds a native gfx1201 WMMA entry to the existing Rust worker's AMD code object. No foreign inference library is linked. The worker and reduction are Rust. The AMD intrinsic portion in `amd_matrix.cl` uses the existing OpenCL C code generator and the shared Rust packing helper.

## Interface for the split owner

`Engine::experts_sum(up, down, rows)` queues both projections and a ten-slot ordered sum. It returns the arena word offset of the FP32 sum in `s.combined` on this device. Enqueue the exchange after the producer event and keep buffers alive through the peer read. Each card needs global IDs in 0–511, the same latent rows and probabilities, and complete 512-expert banks. A rank with only a subset of experts must use slot products. The current whole-expert and paged paths retain that contract. This branch does not schedule the two cards.

| Model | Latent L | Hidden H on one card | H with two channel shards |
|---|---:|---:|---:|
| Nano | 768 | 4,096 | 2,048 |
| Flash | 1,536 | 7,168 | 3,584 |

Supply corresponding up output columns and down input columns for each shard. For rank s the channel range is [sH, (s+1)H). Keep every encoded K32 block and scale intact. The loader for the new split and the exchange are the split owner's responsibility. The two-card layout adds card 0 then card 1, then applies the norm once. Its rounding can differ from the full product. Never pass either partial sum to the existing normalized combine kernel.

## Access list

The input buffers `s.latent[R,L]`, `s.ids[R,10]`, `s.probs[R,10]` and resident weights are read-only during the packed product. R is the current number of rows. Each job number is exactly `10 * row + slot`. Lengths below are in 32-bit words. The graph preflights the extra slices at the configured maximum R and full H even for a half projection.

| Writer | Destination | Extent or lifetime |
|---|---|---|
| Stable routing | `s.groups` | Ten-word records and the wide histogram, starts and counts from the existing layout |
| Optional page fill | Expert weight banks, `expert.codes` through the space just before `expert.mapped_ids` | Staging only before the current wave. All queued fills finish before projections on the same stream. |
| Optional pager | `expert.mapped_ids` | 10R temporary physical slots, leaving the global IDs intact |
| Latent pack | `expert.input` | RL/4 code words then RL/32 scales |
| Activated up projection | `expert.codes`, `expert.scales` | 10RH/4 code words and 10RH/32 scales. One local float tile of 16 × 64 per group. |
| Down projection | `s.products` | 10RL for selected jobs, unchanged for other waves |
| Ordered sum only | `s.combined` | RL. Start from positive zero and apply FP32 FMA in increasing slot order. No normalization. |

These are all product-stage writes. The fused path never materializes the activated row in `s.hidden`, and never packs into the mixer's `s.codes` or `s.scales`. The ordinary graph still uses its own post-expert normalization and latent-up packing after that stage. The qualification-only trace reconstructs float activations serially and checks their packed bytes. Do not run the trace concurrently with a mixer.

The checked path requires the packed MXFP4 pair and compatible shapes. The explicit sum entry refuses an unsupported layout. Ordinary products can still use their original scheduling on other layouts. Short `ahead` and fused `pack` are independent experiments. When combined, the fused up uses ordered K32 WMMA and the eligible short down uses read-ahead. Each complete tile has four 32-lane waves. The group barrier is reached by all four or none. The wide histogram, input and weight pack and sum pad the reported bad grid sizes only with bounds-checked groups. Full and half projection grids already miss 506–512 groups at 128 threads for these geometries.

## Card test prompt

Run on a free R9700 with the lab toolchain. Capture exact revision and patch, compiler, power, driver, CPU load and free memory. Leave the active workers alone. Start with the protected-buffer stand-in, then repeat on one card. Stop on an out-of-range access, card fault, wrong pin, changing repeat, or different same-card result. Keep all raw logs local.

```sh
export MOENET_HIP_TARGET=gfx1201
manifest=rust-port/device/Cargo.toml
cargo test --locked --release --manifest-path "$manifest" --features hip,qualification --bin moenet-gpu
MOENET_GFX1201=all,pack cargo test --locked --release --manifest-path "$manifest" --features hip,qualification --bin moenet-gpu packed_expert_workspace
cargo test --locked --release --manifest-path "$manifest" --features hip,qualification --bin moenet-gpu gfx1201_expert_ -- --ignored --test-threads=1
cargo build --locked --release --manifest-path "$manifest" --features hip,qualification --bin moenet-gpu
```

Use the lab's native worker binary and an absolute single-stage recorded plan for Nano, then a Flash plan with three authenticated shards. Set a fresh output directory for each model. Keep full fusion fixed for the pair.

```sh
MOENET_FUSION=all node rust-port/tests/native/r9700-ab.mjs \
  --worker "$worker" --plan "$plan" --out "$out" \
  --profiles off:all:all,pack --require-pack --starts 3 --wait 120 \
  --widths 1,4,16,17,128,256,512,1024
```

Use at least one routed block. Run `off:all:all,ahead` separately without `--require-pack`. For a packed trial require the actual dispatch marker. Repeat with changing real neighbors, one fixed row, several routing sets, page misses, reset and rollback. Check codes, scales, slot products and pre-norm sums independently. Report resident blocks 3–9 separately from kernel-only measurements, with warm median and second-half mean. Qualify the whole session and the channel split separately before enabling defaults.
