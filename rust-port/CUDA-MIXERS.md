# CUDA attention and recurrence qualification

These independent switches default to zero on the native Rust worker. Each takes only `0` or `1`. This branch also contains the paired Q8 mixer. Leave `MOENET_CUDA_MIXER16` unset for this comparison. See the [CUDA handoff](CUDA-HANDOFF.md) for ownership and full-model checks.

| Switch | Optimization | Eligibility |
|---|---|---|
| `MOENET_CUDA_ATTENTION=1` | Reuse each query strip across 16 keys, share each key between four heads, reduce four ordered dot products together, gather values in registers. Above 2,048 positions score eight rows per index key and use stable radix selection. | Native CUDA matrix path on SM80+, 16 or 32 heads, at least 16 rows in the current query window |
| `MOENET_CUDA_RECURRENCE=1` | Fuse four-tap convolution, Q/K normalization, coefficients and gate activation. Run two state warps per block and prefetch all three rank-one inputs. | Native CUDA matrix path on SM80+, 24 or 40 heads, including single rows |

Explicit experiments take precedence for eligible operations. All other operations keep the `rust-fast` selection, including eight-head attention and short query tails. Unset both switches and the paired mixer for `MOENET_KERNELS=baseline`. Even an explicit zero conflicts with that global control.

Neither profile changes weight layout, KV precision, routing, expert scratch, network frames or rollback depth. The direct and GGML paths keep their prior dispatches. A 512-row prefill still limits attention scratch to one 256-row window. The index scores keep head order, including the causal transition and tail. Value aggregation still starts an independent FP32 chain every 64 keys and adds those partial sums in order. The convolution ring and state snapshots keep their existing layouts. Gate values occupy their own readout words until consumed.

Verus checks the actual host grid guards, index and head mapping, score reduction order for an arbitrary ordered operation, value loads and stores, convolution vectors, gate temporaries and rolling state slots. Execution of PTX, floating-point equivalence, cache behavior and performance are hardware checks.

## Operator checks

Use a separate release build on a free GPU with the pinned toolchains in [the CUDA guide](CUDA.md). Record the source revision, local diff, device, driver, power cap, compiler, and CPU load. Stop on any guard change, wrong pin, device fault, or exactness failure.

```sh
manifest=rust-port/device/Cargo.toml
cargo test --release --locked --manifest-path "$manifest" --features cuda,qualification --bin moenet-gpu
cargo test --release --locked --manifest-path "$manifest" --features cuda,qualification --bin moenet-gpu cuda_ar_ -- --ignored --test-threads=1 --nocapture
cargo test --release --locked --manifest-path "$manifest" --features cuda,qualification --bin moenet-gpu cuda_sparse_index -- --ignored --nocapture
cargo build --release --locked --manifest-path "$manifest" --features cuda,qualification --bin moenet-gpu
```

The sparse index test covers both head counts at 131,072 positions and a separate million-position selector test. It does not execute an entire 128K or 1M request. The short recurrence controls normalize keys inside the scan. The candidate normalizes them earlier. Compare the live ring, state, readout and normalized output. At 17 rows and above the intermediate convolved values are compared too.

## Same-device replay

The qualification-only `cuda-replay` command accepts a standard local `run` plan with a single resident CUDA stage containing both layer types, no helpers or expert paging, a pinned residual file and at most 4,096 token positions. Supply all model shards. Set `tile` to the largest width under test. The supervisor checks device availability, alternates profile order on successive rounds and starts with a reset and forced rollback pass against 16-row reference bytes. Use a separate fresh output directory per process.

```sh
node rust-port/tests/native/cuda-replay.mjs --worker "$worker" --plan "$plan" \
  --out "$out" --widths 16,128,256 --rounds 3 --wait 150 --expected "$sha256" \
  --kernels all --graph off
```

Run again with `--graph graph` in a fresh directory. The runner requires evidence of graph submission. `--kernels auto` (default) uses the per-device policy, `all` forces the existing wide kernels and `off` disables them. Each setting still compares control, attention, recurrence and both. The runner clears inherited `MOENET_*` and `MNB_*` overrides and selects full fusion. The default graph setting is `off`. Keep each setting's results separate.

Use the expected digest of the exact recorded output over the entire stage. Omit `--expected` only when establishing a new reference. Require the original external worker to reproduce that digest before claiming fork parity. For Nano add width 512. Continuous input is divided into consecutive tiles without a reset in the middle. Each new profile starts with cleared persistent state. The four profiles use one build and one authentication. Log markers for all requested CUDA entries are required. A direct comparison against a different executable needs separate setup and backend timing.

First admission requires three idle samples, at least 2 GiB of memory above the stage budget and 4 GiB of system RAM. The optional `--audit-first` permits a busy host CPU for untimed admission and correctness passes. It never relaxes a timing limit. Every timed pass needs CPU at or below 20% before, during and after, pre/post spread at most ten points, GPU utilization at or below 15% on both sides and no more than 512 MiB change in free GPU memory. Timings measure one resident segment call including its input and output transfers. Hashing, full comparison, reset and rollback probes are outside those timers. Report each width's median and the mean of whole tiles before and after position 2,048 separately. Do not pool partial results, application token rates or different power limits. Run full generation, with both draft strategies, separately before changing defaults.
