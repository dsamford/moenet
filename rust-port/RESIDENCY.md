# CPU expert residency and GGML validation

This is the copied-weight baseline. See [current CPU benchmarks](MAPPED.md) for the optimized IQ and K kernels, optional mapped checkpoints and additional Verus checks.

The Rust CPU target and the existing worker are separate executables. Keep the fork as the reference for accuracy, latency and platform qualification. This report supersedes the short-trace comparisons in [the first checkpoint study](VALIDATION.md).

## Paired results

**The three six-token traces matched every logit bit. The fork was faster.** Each checkpoint contributed 1,572,864 values per pass. Both process orders and both passes matched, including comparison against the earlier oracle digests. This checks 4,718,592 distinct logit positions across the three models. Replaying them does not increase the coverage of prompts or contexts.

Each row is one paired round with eight CPU threads. The fork ran first in round 1 and Rust ran first in round 2. Times are the median of six single-token calls in milliseconds. For each pair of numbers the **fork is first, Rust second**. The two CPU columns report one-second samples of host activity before and after each process. The last column measures whole-machine use during warm decoding, including the engine. These readings show contention and are not used as correction factors.

| Target | Round | First pass ms | Warm ms | Fork background % | Rust background % | Warm CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano MXFP4 | 1 | 292 / 463 | 198 / 204 | 28–34 | 22–31 | 66 / 55 |
| Nano MXFP4 | 2 | 282 / 438 | 186 / 209 | 34–38 | 28–38 | 60 / 59 |
| Nano IQ2 | 1 | 191 / 370 | 151 / 220 | 29–30 | 28–39 | 66 / 65 |
| Nano IQ2 | 2 | 174 / 373 | 135 / 220 | 28–39 | 44–45 | 58 / 65 |
| Flash MXFP4 | 1 | 1,114 / 2,264 | 649 / 764 | 30–31 | 33–38 | 58 / 67 |
| Flash MXFP4 | 2 | 987 / 2,544 | 635 / 670 | 19–26 | 30–40 | 54 / 56 |

Rust's paired warm latency overhead was **3–12% on Nano MXFP4, 46–63% on Nano IQ2 and 6–18% on Flash**. Each range uses unrounded medians from the two rounds. On Flash, the lower overhead occurred when the fork had less background work. The two rounds do not isolate the effect of host contention or establish a statistical bound.

Cold start remains expensive. Summing time to the first pass marker and the six measured decodes gives 3.97–4.18 s for Rust versus 3.06–3.15 s for the fork on Nano MXFP4, 3.24–3.28 s versus 2.31–2.39 s on IQ2, and 21.91–25.76 s versus 9.98–12.07 s on Flash. A large first-token page fault can be invisible in the six-position median.

### Cache effects

Every cold-pass miss loaded both matrices of a pair. In these short traces the selected weights fit, so there were no evictions and the entire second pass avoided expert reads. The retained working set is much smaller than the full checkpoint. Natural generation over varied inputs can produce a different hit rate.

| Target | Cache GiB | First-pass hits / misses | Retained bytes | Warm hits | Warm logical bytes saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano MXFP4 | 6 | 543 / 1,137 | 3,800,236,032 | 1,680 | 5,615,124,480 |
| Nano IQ2 | 3 | 553 / 1,127 | 1,816,117,248 | 1,680 | 2,730,885,120 |
| Flash MXFP4 | 16 | 786 / 1,374 | 16,073,293,824 | 2,160 | 25,268,060,160 |

### What happens when the cache is too small

A second Nano IQ2 test forced 24 positions twice with one-pair lookahead and a 7,000 MiB total budget. Both capacities reproduced all 48 reference rows byte for byte. Use `-PrefetchExperts -Passes 2 -Exact -GgmlProducts` with the same thread and SIMD settings as below and IDs `1,21424,1019,9056,1398,10188,1460,13125,100,117,4000,888,21424,2599,3,15,2142,26,12345,1,7,9003,809,50`. Each pass had SHA-256 `04f0f6b1df0ec31a2b01ac3dc2ae58221461c42f4e2437f96b8b6e1d32d9bbec`.

| Allowance | Pair hits across both passes | Evictions | Peak retained bytes | Logical bytes saved |
| --- | ---: | ---: | ---: | ---: |
| 256 MiB | 0 / 13,440 | 13,271 | 268,025,856 | 0 |
| 768 MiB | 5,141 / 13,440 | 7,801 | 805,257,216 | 8,496,168,960 |

The smallest cache churned on each sweep through the layers. The larger one served 38.3% of requests. This argues for a streaming fallback when observed reuse stays negligible. The default cache remains off. These tests measured correctness and logical I/O only, alongside other checks.

### Remaining costs

Warm mean time in routed expert products was 36–37 ms per token on MXFP4 Nano, 80–81 ms on IQ2 Nano and 138–157 ms on Flash. All three runs recorded zero warm expert file reads. The next IQ2 performance target is codebook lookup, signed products and K-quant projection. Profile the shared path and recurrent state updates separately before choosing a wider instruction set. On Flash, the largest user-visible opportunity is reducing start-up and first-use copies. Compare a read-only mapped or pooled file backend against the current bounded reader with a shifting working set. Preserve byte accounting, fault handling and immutable input lifetimes.

## What is comparable

* The default profile follows the native CPU worker, including ID-ordered routing and double-precision accumulation. The native adapter checks residuals and routes before final projection.
* `trace-ggml` uses the patched b13735 CPU graph with AVX2 and FMA as its numerical reference. Select `Target::with_ggml_products()` or `Segment::ggml_products()` before decoding. For the CLI, `MOENET_GGML=1` selects this profile for generation, completion and segments. `trace` always uses native arithmetic. The decoded FP4 experiment remains separate.
* A single token is submitted per decode, including during prompt processing. Both engines use context 4,096 and the same forced IDs. The fork uses a CPU-only, demand-mapped model with no repacking. The Rust loader copies non-expert weights and reads routed pairs from the checkpoint.
* Load time, decode time and replay time have different meanings. The first pass begins with an empty process-local cache. File pages may already be in RAM. The second pass resets sequence state, retains weights and repeats the identical IDs. It measures a favorable upper bound on reuse. Decode timings exclude model setup and logits serialization. Mapped page faults during decode are included.

## What fixed the numerical differences

The [test adapter](tests/native/llama_oracle.cpp) can capture the fork's graph without modifying any engine sources. [The layer test](src/graph_tests.rs) replays each Nano stage at positions 0 and 1 in order, checking input normalization, selected IDs, mixing weights and the outgoing residual. It uses the fork's preceding residual if a layer differs, limiting the spread of errors.

* [Products](src/ggml_dot.rs) preserve activation quantization, signed groups of four, fused operations and the different horizontal reductions for each dtype. The [SIMD implementation](src/packed.rs) widens before multiplying and uses nibble lookup for MXFP4. The default build retains scalar fallbacks. [IQ2](src/iq2.rs) and [K quants](src/kquant.rs) keep separate native and GGML reductions.
* [Routing](router.rs) checks the selected set and then the ranked sequence. The graph applies binary32 rounding to the sigmoid, normalized weights and expert accumulation in score order. Changing expert ownership or completion order must preserve the slot of each contribution.
* [Three-stream residuals](src/math.rs) round operands for BF16 mixing. [The mixer](src/mixer.rs) uses an FP32 query against expanded FP16 keys and an online softmax. It widens shared keys and values once for all heads. The parallel implementation can split recurrent heads, keeping each head's update sequence unchanged.

### Reference digests

Each entry covers six consecutive 262,144-value little-endian binary32 rows with no header, for `1,2599,9056,1398,10188,1460`. These are SHA-256 digests of the reference logits. They exclude input files and timing logs. Each row must match independently of the greedy winner.

| Full target | Oracle trace SHA-256 |
| --- | --- |
| Nano UD-IQ2_XXS | `40e23ca2b2362eaf1b26d6f99decd08920f491dc009cdd781d741868c07c0248` |
| Nano MXFP4 | `30e6b5bb636ee498a64ca0042fc0221b7520c8e81dc5c8ce3d5363947d6ab5f2` |
| Flash MXFP4, three shards | `afa426c198ba3b859e93cd695273edd34872a61cb9e0e673e9e82139d196fbed` |

## Memory contract

Pass `ExpertRead::Resident { bytes, prefetch }` to both `Target::streamed_bytes_with` and `Target::streamed_with`. The CLI uses `MOENET_EXPERT_CACHE_MIB`, default zero. `MOENET_PREFETCH_EXPERTS=1` enables one-pair lookahead. The chosen allowance is **inside** the total budget.

The loader charges all non-expert tensors and persistent state, one maximum-size in-flight up/down pair, another such pair for prefetch when enabled, and the entire cache capacity. Leave separate room for allocation overhead, temporary projections, tokenizer data and the operating system. The limit applies to encoded payload and modeled state. It is not an RSS limit.

One [LRU cache](src/residency.rs) belongs to each streamed target, shared across its layers. The key is the block number and logical expert ID. The cache keeps immutable encoded up/down pairs, never activations. It bypasses oversized pairs and retains weights through reset and rollback. A reader can recycle an evicted buffer only if no in-flight projection still owns it. Tiles group repeated expert selections before fetching. A miss counts one pair, generally two matrix reads. Profiling reports hits, misses, evictions, retained bytes and logical bytes served by the cache. Logical reads may hit the OS cache. Prefetch can overlap product computation, so reader and product durations cannot be added to infer wall time.

[Verus](check.rs) reported 77 verified and zero errors with `--no-cheating`. [Reservation and replacement](resident.rs) prove checked arithmetic and the exact conditions for admitting a pair. [The rank check](experts.rs) proves selected set membership and ordering over integer score keys. [Packed IQ2 signs](src/iqsign_kernel.rs) assume valid magnitudes and expanded masks. The codebook tests check those assumptions. The LRU containers, I/O, scheduling, external SIMD implementation and floating-point equivalence remain outside the proofs.

## Evidence and limits

Windows x64, Ryzen 9 9950X3D (16 cores, 32 logical processors), 128 GiB installed. Rust 1.97.1 MSVC release, target CPU native, overflow checks on, features `parallel,simd`. The test adapter used VS 2022 MSVC 19.44, precise floating point. The RTX 5090 with driver 610.88 was inventoried and unused. Node 22.23.2 sampled system CPU and available RAM. The host was shared and other work was left running.

Source `b29265ecdd7b9a0e8cfca670478910af71622c87` on `experiment/converge-cards`, with the existing seven untracked pipeline files and this separate Rust work. The native CPU experiment used `50d270ec45b25e01216de6d4a13b82fd837dc066`. The follow-up `91c22b6` changed documentation and Git attributes. The fork and deployment were unchanged. The CPU DLL SHA-256 was `b7f33200c1d75d4c1e54feefd9cf7b18dc5d15458e4a201d9c271d956ad2e26b` and llama.dll was `bf749262fb5388bb88af61ebac8b2b8cd0e909bb14f7841c0961f949da60670b`. The model pins were checked in the [prior validation](VALIDATION.md). Flash sizes and modification ticks were rechecked against that full hashing run.

### Isolating optimizations

At eight threads, before grouping resident products, the same Rust sources built with `parallel` alone took 352 ms per warm Nano MXFP4 token and 416 ms per warm IQ2 token. With `parallel,simd` the corresponding medians were 264 and 269–278 ms. Background CPU before and after these Rust runs ranged from 33% to 42%. The non-SIMD runs were single rounds. They exercise compiler vectorization as well as the portable code. These comparisons give a direction and approximate size of the effect on this machine.

The warm single-lane path checks whether all pairs for a row are resident before touching the LRU. On a complete hit it schedules whole expert products on the scoped pool, joins before the next cache operation, then reduces by slot. A partial hit leaves order and counters untouched until regular streaming visits each selected expert. Multi-row tiles and explicit helper lanes retain the original per-lane grouping.

### Independent checks

* Native MXFP4 blocks 0–39, two inputs, 737,280 residuals and 560 expert IDs matched. A 2 GiB prefetched cache replay served 524 pairs, avoiding 1,751,384,064 logical bytes. Native tail comparisons and both decoded-FP4 synthetic profiles passed. Both tokenizer fixtures matched 1,100 encodings each and both decoding modes.
* Across eight IQ and K formats, all 8,192 products matched the AVX2/FMA DLL bit for bit. The generic implementation matched 4,096 products and 12,845,056 decoded values. The packed Q8 and MXFP4 tests compare 8,192 synthetic blocks including -128 inputs against verified integer totals and independent per-lane products.
* Cache tests cover mixed-size requests, exact and one-byte-short admission, oversize bypass, failed reads, outstanding handles, prefetch accounting and 6,561 short LRU traces. Score-order tests cover 27,540 four-expert candidate rankings.
* The all-feature release suite passed 87 tests, including private adapter and graph comparisons. The portable default release suite passed 79 tests and skipped the five opt-in comparisons. Both Clippy configurations passed with warnings denied. The repository suite passed 756 tests and skipped the Linux-only import-marker check on Windows.

These CPU checks qualify the tested traces only. They do not qualify long contexts beyond the 2,048-key sparse selection boundary, split-KV attention, batched prefill, full speculative model execution, accelerator kernels, other operating systems or multi-GPU, LAN and internet deployments. Keep [the platform gates](QUALIFICATION.md) open. Existing production capabilities stay on the fork.

## Reproduce on Windows

Use [the adapter build steps](tests/native/README.md), a fresh output directory under `.cache`, PowerShell 7, Node 22+, Rust 1.97.1 and the pinned dependencies. Set `$oracle` to the rebuilt test adapter, `$engine` to the unchanged baseline DLL directory and `$nano` to one complete Nano checkpoint. Set `$flash` to an array of the three Flash files in order. Run on the same host used for compilation with `target-cpu=native`. Omit that flag for portable builds. The setting below is process-local.

```powershell
$env:RUSTFLAGS = '-Ctarget-cpu=native'
$ids = '1,2599,9056,1398,10188,1460'
$run = '.cache/rust-cpu-' + [guid]::NewGuid().ToString('N')
cargo +1.97.1 build --release --all-features --locked --offline --manifest-path rust-port/Cargo.toml --bins --examples --target-dir $run
$rust = "$run/release/moenet-reference.exe"
$compare = "$run/release/examples/compare.exe"

# Check model pins and require identical bits on each pass.
./rust-port/tests/checkpoints.ps1 -Models $nano -Family nano -TokenCsv $ids -BudgetMiB 16384 -CacheMiB 6144 -Threads 8 -Passes 2 -Simd -GgmlProducts -Exact -Oracle $oracle -Engine $engine

# Use previously verified, unchanged files for paired measurements.
node rust-port/tests/bench.mjs --rust $rust --oracle $oracle --engine $engine --compare $compare --family nano --threads 8 --cache-mib 6144 --budget-mib 16384 --ids $ids --rounds 2 --exact --out results/local/paired-nano -- $nano
node rust-port/tests/bench.mjs --rust $rust --oracle $oracle --engine $engine --compare $compare --family flash --threads 8 --cache-mib 16384 --budget-mib 42000 --ids $ids --rounds 2 --exact --out results/local/paired-flash -- @flash
```

Use a new output directory for every run. `bench.mjs` checks shapes, memory headroom, output sizes and replay consistency. It assumes independently verified files. `--exact` fails on any difference between the engines. `--compare` also records argmax, margins, top-ten overlap, RMSE, maximum error, cosine and KL. Keep private traces and logs in `results/local/`. Inspect `complete`, `exactMatch`, `replayMatched`, `crossRoundMatched` and the per-run CPU samples before interpreting any result.
