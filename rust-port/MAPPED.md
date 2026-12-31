# CPU loading and IQ2 throughput

This is the original mapped-weight benchmark. See [Flash paging and expert scheduling](PAGING.md) for the latest measurements, dependencies and proof coverage.

The Rust CPU candidate uses read-only checkpoint views, shared projection inputs and a fixed worker pool. The [previous measurements](RESIDENCY.md) used copied weights. The baseline is still the existing fork. No worker, library, compiler setting or deployment was replaced.

## Paired measurements

Windows x64, Ryzen 9 9950X3D, eight CPU threads on both sides. All numbers in a pair show **fork / Rust**. Each round starts a fresh process for each engine. For the first trace the fork went first in round 1 and Rust went first in round 2. Both passes force the same six positions with one token per decode. Rust used mapped weights with branch overlap enabled. All logits were compared as binary32 bit patterns. The CPU path was the only one exercised.

| Target | Round | Startup ms | First token ms | Startup + six decodes ms | Warm median ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano IQ2 | 1 | 750 / 84 | 1,450 / 564 | 2,358 / 1,353 | 157 / 137 |
| Nano IQ2 | 2 | 688 / 74 | 1,375 / 523 | 2,242 / 1,347 | 160 / 133 |
| Nano MXFP4 | 1 | 851 / 76 | 2,088 / 709 | 3,468 / 1,911 | 192 / 185 |
| Nano MXFP4 | 2 | 796 / 80 | 1,876 / 700 | 3,207 / 1,828 | 199 / 175 |
| Flash MXFP4 | 1 | 783 / 190 | 19,218 / 2,581 | 36,342 / 7,530 | 770 / 866 |
| Flash MXFP4 | 2 | 826 / 149 | 5,093 / 2,881 | 10,955 / 7,722 | 839 / 792 |

Startup spans process creation to the first pass marker. First token adds the first decode. The six-decode column adds all six decode times to startup, excluding trace serialization and teardown. The benchmark also saves observed wall time through the last first-pass decode marker. The second pass resets model state and replays the same input with retained weights. This measures maximum reuse on a short trace. Long and changing prompts can have substantially different hit rates.

### Flash with a different working set

For trace B, Rust started first in round 1 and the fork started first in round 2. This run also exercises the standard schedule with overlap disabled. The thread count and 16 GiB expert allowance are unchanged. The 1,495 misses in the first pass caused 27 evictions. Replay had 1,085 hits and 1,075 misses, compared with 2,160 hits and zero misses on the first trace. Changes to inputs, scheduling and load prevent isolating the effect of overlap between traces.

| Target | Round | Startup ms | First token ms | Startup + six decodes ms | Warm median ms/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash MXFP4 B | 1 | 1,128 / 258 | 5,482 / 18,981 | 12,230 / 37,629 | 1,032 / 1,047 |
| Flash MXFP4 B | 2 | 1,218 / 166 | 6,482 / 3,074 | 14,482 / 8,895 | 1,189 / 951 |

**Cold here means a fresh process and an empty application cache.** The OS file cache was left intact. Flash's first fork run spent 18.43 s in the first decode alone. On trace B, the first Rust run spent 18.72 s there. In both cases the following engine could reuse file pages. This is consistent with storage pressure, but the runner does not measure physical I/O or page faults. A physical cold-disk speedup cannot be inferred.

### Host load

The benchmark sampled CPU time for all 32 logical processors. The first two columns below show one-second windows just before and after each process. The last columns include the inference workload. Values are percentages. Load was neither subtracted from timings nor treated as a linear speed correction.

| Target | Round | Fork before → after | Rust before → after | First-pass busy | Warm busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano IQ2 | 1 | 35 → 31 | 33 → 25 | 58 / 54 | 68 / 65 |
| Nano IQ2 | 2 | 27 → 23 | 38 → 30 | 53 / 58 | 76 / 60 |
| Nano MXFP4 | 1 | 35 → 22 | 23 → 26 | 64 / 51 | 59 / 55 |
| Nano MXFP4 | 2 | 32 → 30 | 25 → 29 | 56 / 43 | 64 / 50 |
| Flash MXFP4 | 1 | 29 → 34 | 33 → 45 | 51 / 77 | 74 / 99 |
| Flash MXFP4 | 2 | 38 → 57 | 43 → 39 | 74 / 73 | 88 / 83 |
| Flash MXFP4 B | 1 | 98 → 100 | 45 → 97 | 94 / 78 | 99 / 99 |
| Flash MXFP4 B | 2 | 83 → 92 | 74 → 94 | 99 / 95 | 100 / 94 |

The Rust Nano runs were faster in both orders. The narrower MXFP4 difference could be affected by contention. Flash warm results changed direction between rounds. Every run of trace B had at least one background sample above 85%. Treat those runs as contention and cache-pressure tests. Neither the direction nor the size of a general Flash performance advantage is established.

## Accuracy checks

* All 96 paired rows across the four benchmark configurations, including repeats, matched in every one of the 262,144 binary32 outputs per row. Both pass and round replays were identical. The first three reference digests still match [the previous record](RESIDENCY.md). Flash B used `1,21424,1019,9056,1398,10188` and produced SHA-256 `aee95677c772f22cd71b4028dc4f2963686f6bd9663f2b75c42c6fa0991d4989` per pass.
* The [24-position IQ2 stress test](RESIDENCY.md) used mapped mode, overlap, lookahead, a 7,000 MiB total budget and a 768 MiB expert allowance. Both passes reproduced the original digest and all 48 fork rows. The cache recorded 5,141 hits and 7,801 evictions across 13,440 accesses. Peak retained bytes were 805,257,216.
* The differential probes matched 8,192 products against the optimized GGML CPU library, 4,096 against the generic functions and 12,845,056 decoded values. These comparisons use the corresponding reduction order for each reference. Replay tests do not expand the number of unique prompts.
* The two-position Nano MXFP4 graph check passed across 40 layers. The independent native-worker check matched 737,280 residual values and 560 expert IDs. Both tokenizers matched 1,100 cases each, including both decode modes.
* All 92 Rust release tests passed with native CPU selection and all external fixtures enabled. With baseline CPU selection on this same Windows x64 host, 81 default and 87 all-feature tests passed, each leaving five opt-in tests out. Formatting and strict Clippy passed. The host suite (`npm.cmd test`) passed 756 tests with the Linux build check skipped. No other platform was exercised.

## Implementation and limits

* [GGUF](src/gguf.rs) validates the same directory and tensor spans for both paths. The mapped path indexes the original handle's read-only bytes. [Weight](src/weights.rs) owns an immutable reference and a checked range for each view. Clones outlive the directory. Taking a view back as a reusable buffer returns an empty vector.
* [The optional mapping adapter](checkpoint-map/src/lib.rs) isolates a single unsafe `memmap2` call in a separate Rust dependency. The inference crate retains `unsafe_code = "forbid"`. The adapter opens a regular file with Windows read-only sharing before inspecting it, keeps that guard through unmapping and refuses conflicting opens. Only use this feature with trusted immutable local files on 64-bit Windows. In particular, do not use files with existing writable mappings, storage that bypasses Windows sharing, or checkpoints being updated. A storage fault in a mapped view can terminate the process. The default buffered reader is available everywhere and remains the choice for other platforms.
* The byte budget still charges non-expert weights, modeled state, working pairs and the full expert allowance. Mapped mode reserves virtual address space for all checkpoint files. The OS controls file page residency. A cached entry retains a handle and byte range. It does not pin the underlying physical pages. The logical LRU allowance is not an RSS ceiling. The profiler distinguishes explicit reads, mapped view creation and cache hits. Page fault time is included wherever the page is first touched.
* [Dispatch](src/dispatch.rs) can batch a one-row, one-lane set of newly mapped pairs when all fit the cache. It visits them in LRU order and joins before another cache operation. Larger sets and multi-row tiles retain streaming. Overlap is explicit. Single-lane routed and shared branches can use the same [scoped pool](src/cpu_pool.rs). Final additions retain the original result slots.
* [Shared projections](src/model.rs) quantize the same input once per required activation encoding. [IQ](src/iq2.rs) and [K](src/kquant.rs) accumulate sixteen scaled pair sums and combine adjacent lanes only once per 256 codes. [GGML products](src/ggml_dot.rs) share the same fused eight-lane accumulation where hardware supports it. The portable path preserves the single rounding of `f32::mul_add`. The FFN soft cap and float projection kernels preserve their operation order.
* [Verus](check.rs) reported **85 verified, zero errors** with `--no-cheating`. [View and matrix bounds](resident.rs) cover nonempty ranges, complete matrices, checked arithmetic and addressable ends. [The packed schedule](kdot.rs) proves the signed pair reduction for all eight lanes and all prefixes of eight groups. The maximum magnitude after combining is 67,108,864. These results assume correctly decoded lanes and scales. Intrinsic semantics, floating point, scheduling, OS sharing, file immutability and physical memory residency remain outside these proofs.

## Reproduction

Use the immutable checkpoints and CPU DLLs identified in [the previous report](RESIDENCY.md). The three previously hashed Flash shard sizes and modification timestamps were checked again. Source was `b29265ecdd7b9a0e8cfca670478910af71622c87` on `experiment/converge-cards` with the same seven unrelated pipeline files and this Rust work. The MSVC 19.44 test adapter was built from [these instructions](tests/native/README.md). Node 22.23.2, Rust 1.97.1, release overflow checks, Windows host-specific instruction selection. RTX 5090 driver 610.88 was inventoried and unused.

Use PowerShell 7 from the root with `$oracle`, `$engine`, `$iq2`, `$mx` and the array `$flash` set to verified local inputs. Use fresh result paths on every invocation. Build on the measurement host. Omit `target-cpu=native` for portable binaries.

```powershell
$env:RUSTFLAGS = '-Ctarget-cpu=native'
$run = '.cache/rust-load-' + [guid]::NewGuid().ToString('N')
cargo +1.97.1 build --manifest-path rust-port/Cargo.toml --release --all-features --locked --offline --bins --examples --target-dir $run
$ids = '1,2599,9056,1398,10188,1460'
$base = @('--rust', "$run/release/moenet-reference.exe", '--compare', "$run/release/examples/compare.exe",
          '--oracle', $oracle, '--engine', $engine, '--exact', '--mapped', '--threads', '8', '--rounds', '2')
node rust-port/tests/bench.mjs @base --overlap --ids $ids --family nano --budget-mib 16384 --cache-mib 3072 --out results/local/load-iq2 -- $iq2
node rust-port/tests/bench.mjs @base --overlap --ids $ids --family nano --budget-mib 16384 --cache-mib 6144 --out results/local/load-mx -- $mx
node rust-port/tests/bench.mjs @base --overlap --ids $ids --family flash --budget-mib 42000 --cache-mib 16384 --out results/local/load-flash -- @flash
node rust-port/tests/bench.mjs @base --rust-first --ids '1,21424,1019,9056,1398,10188' --family flash --budget-mib 42000 --cache-mib 16384 --out results/local/load-flash-b -- @flash
```

[The paired runner](tests/bench.mjs) assumes verified files. [The pin-checking runner](tests/checkpoints.ps1) hashes full checkpoints before execution and accepts `-Mapped -Overlap -Simd -GgmlProducts -Exact -Threads 8 -Passes 2`. Omit `-Mapped` to use normal file reads. To run the built CLI directly set `MOENET_MAPPED=1` and `MOENET_CPU_OVERLAP=1` along with the [cache and profile settings](RESIDENCY.md). Leave the baseline engine in place for accelerator, other OS, long-context, multi-GPU, LAN and WAN work.
