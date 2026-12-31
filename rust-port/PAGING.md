# Flash paging and expert scheduling

See the [longer three-way comparison](CONTROLLED.md) for the current recommendation. The earlier six-position results below remain a short-trace baseline.

This CPU candidate builds on the [mapped-weight baseline](MAPPED.md). The fork, workers and deployment are unchanged. The changes are opt-in for paging and retain the ordinary file reader and scalar paths.

## Flash CPU benchmarks

All times are milliseconds. Each pair shows **Rust / fork**. Both rounds of B ran before A, with the same final native build. B deliberately shrinks the logical expert cache to two pairs. A allows the trace's entire expert set to fit. They use different inputs, so comparing A with B does not isolate cache size.

| Input and cache | Round | First engine | Startup | First token | Startup + six decodes | Warm median per token |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| B, 32 MiB | 1 | Fork | 262 / 1,452 | 3,696 / 25,574 | 11,585 / 51,039 | 1,071 / 1,362 |
| B, 32 MiB | 2 | Rust | 218 / 1,129 | 4,508 / 6,389 | 11,455 / 13,870 | 887 / 1,297 |
| A, 16 GiB | 1 | Rust | 288 / 1,521 | 3,696 / 8,241 | 14,362 / 20,775 | 1,107 / 2,213 |
| A, 16 GiB | 2 | Fork | 230 / 1,480 | 3,766 / 8,293 | 10,430 / 18,445 | 933 / 1,590 |

| Input | Round | Background Rust % | Background fork % | First pass busy % | Replay busy % | Minimum available MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 1 | 75 → 68 | 79 → 81 | 99 / 93 | 99 / 99 | 19,804 / 20,165 |
| B | 2 | 72 → 74 | 70 → 86 | 92 / 94 | 98 / 98 | 20,703 / 18,760 |
| A | 1 | 79 → 61 | 76 → 82 | 97 / 99 | 100 / 100 | 20,883 / 20,255 |
| A | 2 | 91 → 100 | 81 → 71 | 99 / 98 | 99 / 99 | 20,835 / 21,070 |

Rust finished the fresh-process trace sooner and had a lower warm median in all four pairs. Paired warm median latency fell by 21–32% on B and 41–50% on A. Every replay saw at least 97% CPU utilization. The runner flagged all four comparisons. In A round 1 the fork's warm tokens ranged from 0.87 to 8.25 seconds. Treat the differences as observations under heavy contention. They cannot establish the expected improvement on an idle host.

The first process on B spent 24.12 seconds in its first decode. A followed B and used many of the same mapped pages. The order sensitivity is material. Before the final Q8 change, a separate A trial with Rust first recorded 34.55 / 14.71 seconds for the first pass and 951 / 1,696 ms warm. In reverse order it recorded 12.36 / 17.96 seconds and 2,130 / 1,315 ms warm. All four preliminary passes per engine also matched the previous digest. Those earlier timings illustrate the variability under contention. Differences between builds cannot be assigned to an individual optimization.

### Memory and accuracy

* B used 17,554 MiB of estimated encoded weights and modeled state under an 18,432 MiB budget. A used 33,906 MiB under 42,000 MiB. The benchmark checks this admission estimate before executing. It is independent of mapped file size.
* B kept 23,396,352 bytes of expert views. Each six-position pass made 2,160 pair requests and recorded zero logical hits. There were 2,158 first-pass and 2,160 warm evictions. A retained 16,073,293,824 bytes, with 786 hits on the first pass and all 2,160 hits on replay.
* With a 512 MiB advisory window the first pass submitted 3,571 ranges totaling 32,333,123,584 charged bytes on B and 3,329 ranges totaling 30,916,653,056 charged bytes on A. No API calls reported failure. Warm passes submitted no hints, even on B. The OS can still reclaim pages between decodes.
* All 48 paired positions matched bit for bit across both traces, rounds and passes. This compares 12,582,912 binary32 logits, including repeats. Every six-position digest matched [the stored reference for A](RESIDENCY.md) or [the prior B reference](MAPPED.md). These short, forced sequences cover two prompts. They cannot establish long-context or free-generation parity.

## Measurement method

Both engines use eight CPU threads. Each process starts with an empty application cache. Each round uses a different process order, then resets inference state inside each process and replays the six positions. Process startup ends at the first pass marker. Time to first token includes startup and the first decode. Cold trace time adds all six measured decodes to startup. Warm latency is the median of the six replay decodes. We did not flush the system cache or interrupt any workloads. The second engine can reuse pages read by the first. Physical cold-disk comparisons require independent control of the OS cache.

The [paired runner](tests/bench.mjs) samples one-second background CPU windows around each run, whole-system CPU during each pass and available host memory at decode boundaries. It flags background load above 85%, pass utilization of at least 95%, gaps or drift above 15 percentage points, missing samples and low available memory. A flag is descriptive. The runner retains all trials without rescaling timings. Available host memory is sampled, so it can miss a brief dip. It does not measure per-process peak memory.

## Execution policy

* [The first decode](src/segment.rs) requests large, shared matrices of the first block, then reads ahead at most one dense block as each layer runs. The concurrent path uses the existing scoped Rayon pool. The output projection gets a separate one-time hint when it is needed. The sparse input embedding is read on demand.
* [Expert hints](src/model.rs) use the router's actual logical IDs, including explicit placement lists. Each layer remembers first use, independently of LRU eviction. A reset keeps this history. The CPU can still fault on a previously used page. No selected expert, score or result is reused based on the hint history.
* [The scheduler](src/dispatch.rs) divides a partially cached single-row, single-lane mapped selection into groups of whole pairs. It joins products before touching the cache for the next group. A pair larger than the allowance uses one already budgeted streaming slot. Full cache hits still use one parallel batch. Grouped requests preserve the LRU order and scatter products into the original reduction slots. Multi-row tiles, explicit helper lanes and non-mapped reads retain their prior dispatch paths.
* [The hint planner](src/paging.rs) spends at most half of the configured window on experts, capped at 128 MiB. The rest is available for shared matrices in the next layer. The two reservations sum to the window. The output head has the full window after the trunk finishes. Each call further caps its request at one eighth of available memory above the larger of 2 GiB and one sixteenth of physical RAM. Inconsistent memory samples or insufficient headroom disable that call. The planner charges partial pages in full, clips the final range and orders requests by address.
* [The Windows adapter](checkpoint-map/src/paging.rs) confines the OS calls to the mapping dependency. Windows can partially or completely ignore a [PrefetchVirtualMemory request](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory). The ordinary compute path still validates and accesses every needed matrix. Failed hints are counted. The cumulative byte counter measures all rounded advisory requests, including failures. It is neither disk traffic nor a process memory limit.
* [AVX2 products](src/packed.rs) use a signed-byte shuffle and packed multiply-add for MXFP4 routed projections. For Q8 shared projections, activations are checked once per input row. An activation of −128 selects the existing widened path. Q8 weights can still span the full signed byte range. The float scaling, FMA order and GGML reductions are unchanged. Other CPU targets keep their previous implementations.

The cache allowance counts encoded views. The OS controls physical file residency and can reclaim a cached view's pages. No page is locked. Use only immutable, trusted local checkpoints on 64-bit Windows with the [mapping restrictions](MAPPED.md). The inference crate forbids unsafe Rust. Its optional mapping dependency uses unsafe calls for mapping, memory queries and advisory reads.

## Validation boundaries

[Verus](check.rs) reports **107 verified, zero errors** with `--no-cheating`. The [page and scheduling contracts](resident.rs) cover the split, headroom, checked full view, largest prefix fitting a page charge and maximal group width including the single-pair fallback. The executable harness checks over a million page-window inputs plus boundary values. The [Q8](quant.rs) and [MXFP4](iqdot.rs) proofs cover the sign transfer, absence of 16-bit pair saturation and exact widened four-product sums. Tests exercise the full byte domains and the Q8 fallback. The OS, parser, scheduling implementation, SIMD instruction semantics and floating-point equivalence remain outside these proofs.

The native release suite passed 97 tests with all local fixtures enabled. This includes the Nano graph comparison, 737,280 native residuals, 560 expert IDs and 1,100 tokenizer cases per model. The default build passed 82 tests with five opt-in fixtures omitted. Formatting and strict Clippy passed for the inference crate. The sandboxed host suite could not run the OpenSSL fixtures. The repeat with the installed Windows tools passed 756 tests with the Linux build check skipped. No GPU, other OS, multi-device, LAN, WAN or long-context qualification was performed.

## Reproduction

Use the inputs, toolchains and paired runner setup from [the previous study](MAPPED.md#reproduction), including `$base`, the native release build and all three verified Flash parts in source order. Use new private result directories. The fork runs in a separate process against the existing CPU and llama DLLs. The baseline revision was `b29265ecdd7b9a0e8cfca670478910af71622c87` with the same seven unrelated untracked pipeline files and the Rust work. Both DLL hashes still match [the original record](RESIDENCY.md). The three file sizes and last-write timestamps matched the earlier full SHA-256 run. CPU only, Windows x64, Ryzen 9 9950X3D, 32 logical processors, Rust 1.97.1 MSVC, Node 22.23.2. The RTX 5090 with driver 610.88 was inventoried and unused.

```powershell
node rust-port/tests/bench.mjs @base --overlap --page-mib 512 --rust-first --ids '1,2599,9056,1398,10188,1460' --family flash --budget-mib 42000 --cache-mib 16384 --out results/local/flash-page-a -- @flash
node rust-port/tests/bench.mjs @base --overlap --page-mib 512 --ids '1,21424,1019,9056,1398,10188' --family flash --budget-mib 18432 --cache-mib 32 --out results/local/flash-page-b -- @flash
```

Omit `--page-mib` to disable read-ahead. For the CLI, use `MOENET_PAGE_MIB=512` with `MOENET_MAPPED=1` and streamed targets. For the [full file hashing runner](tests/checkpoints.ps1) use `-Mapped -PageMiB 512 -Overlap -GgmlProducts -Simd -Exact` with the external reference. Keep the test captures under `results/local/`.
