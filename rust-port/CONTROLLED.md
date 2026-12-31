# Nano and Flash with changing experts

**Leave explicit read-ahead off by default.** The two mapped modes produced identical logits. The benefit of Windows hints changed with model, order and available memory. None of the six comparisons qualified as low contention. The current default reader, explicit mapping opt-in and zero hint allowance are unchanged. This experiment compares two modes of mapping. It cannot establish when to switch from the ordinary reader to mapping.

## What ran

* Windows x64, Ryzen 9 9950X3D, 32 logical CPUs, about 128 GiB RAM. CPU only, eight threads per process, single-token decode. The RTX 5090 with driver 610.88 was inventoried and unused. The [device audit](HARDWARE-PARITY.md) covers unported paths.
* Untouched branch `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87`. There were no tracked patches to the fork. The existing pipeline notes, tools and tests were untracked and excluded from the engine build. The standalone Rust work is under `rust-port/`. The two DLL hashes match [the original baseline](RESIDENCY.md). Adapter SHA-256 `ca692543dfa2b3a0e648dc15b4f92d96f04e704b1d91c420f693c71a807c3b64`.
* Rust 1.97.1 MSVC, native AVX2 release, GGML profile, branch overlap and Windows mappings on, copied expert prefetch off. To keep one candidate across rounds, the timings use the [previous CPU build](PAGING.md) from before the new host planners, SHA-256 `7ad777fc0bb284848229e1cd19b62068a484e626a66be08452c0ec9134fb1e68`. The planner library does not participate in CPU decode.
* The [runner](tests/bench.mjs) launches one fresh process at a time. The first pass starts with no logical expert entries. The second resets sequence state and replays the same changing token IDs with the retained entries. There was no OS file cache flush, worker restart or process reprioritization. Physical cold storage, sustained long context, prompt batching and a different second prompt remain unmeasured.
* The fork ran in the middle of each pair of Rust modes. Nano started with demand, Flash with hints, and the order reversed on the second round. That leaves possible filesystem cache bias. The current harness also rotates the middle arm every two rounds, so six rounds use all six permutations. Load sampling was external to each process before and after it ran. Per-pass CPU includes the engine. No correction factor or outlier removal was applied.

## Load and accuracy

A qualified comparison requires three consecutive valid one-second pre-run CPU samples at or below 35% per arm, at most 35% afterward, at most ten percentage points of spread across the last pre-run and post-run values, at most 75% in each pass and at least 2,048 MiB available at the recorded markers. These are comparison criteria for this eight-thread host. They do not limit inference.

The broader observation log contained 1,575 samples including the benchmarks and some validation work. There were no three-sample quiet starts. The six rounds explicitly used `--quiet-wait 8 --allow-loaded`. Every round failed the quiet criteria. Separate strict retries with 45 samples per checkpoint and no fallback stopped before inference. Valid samples were 59–99% for Nano IQ2, 93–100% for Nano MXFP4 and 70–100% for Flash. Three samples in total lacked reliable CPU accounting. The [gate tests](tests/contention.test.mjs) exercise missing data, contention, order reversal and memory pressure.

All 262,144 raw binary32 logits at all 88 input positions matched across the three arms and replays. Each Rust mode accounted for 352 rows across two rounds and two passes, giving **184,549,376** bit comparisons with the fork across both modes. Repetitions contribute to this total. For each checkpoint all six two-pass files had the same SHA-256. The first 24 IQ2 and first six Flash positions also matched the previously captured prefix hashes. These are forced-token CPU tests. They do not establish GPU accuracy or language quality.

| Checkpoint | Positions | Two-pass raw logit SHA-256 |
| --- | ---: | --- |
| Nano IQ2 | 32 | `661f086a780dedfdafaf2c271f34357ca39d2db44ce330dfa30bada945d941e1` |
| Nano MXFP4 | 32 | `f772f26b6d62d77ed488b06f24e313b021d1ebc3b3b17e447eb81faf3e5bfd8a` |
| Flash MXFP4, three shards | 24 | `e688d60d1c1608b4163c5c21a8a8c95b0ab2f41300f3d13b5d4df3e3c9bcbee7` |

A separate accuracy replay with the integrated native release (SHA-256 `347d5cf7333b4fffd5e207b379a61eaf1d1957cc6abe6632d89c110563ffabc5`) matched all 88 first-pass rows from the fork, including the full 24 Flash positions. This build included the new planning modules. Subsequent changes tightened local mixed-kernel consent, checked the incumbent policy and aligned the logical device ID limit. These changes affect offline planner admission only. No new performance timings are attributed to this replay.

The final native binary after those admission changes (SHA-256 `247cc947979112cd766f088133453b6a461d3f52afc2eca78d6cf88ea3ac2e40`) also matched the three saved fork captures byte for byte in a separate 88-position first-pass replay with overlap and a 512 MiB hint allowance.

## Loaded results

Each cell shows **fork / Rust demand / Rust with hints**. Latencies are milliseconds. First token includes process launch and load. Cold adds every first-pass decode to startup and excludes trace serialization and teardown. Warm p50 and p95 are per-token times on replay. The last column is sampled host memory, including reclaimable pages. The free RAM figures do not measure private RSS.

| Model | Round | First token | Cold | Warm p50 | Warm p95 | CPU % before → after | Min free MiB |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| IQ2 | 1 | 2928 / 2396 / 1016 | 20935 / 12588 / 12510 | 334 / 240 / 266 | 3172 / 294 / 479 | 99→94 / 79→100 / 79→93 | 33642 / 34539 / 31652 |
| IQ2 | 2 | 2129 / 752 / 1501 | 41398 / 8294 / 11038 | 333 / 193 / 205 | 1145 / 299 / 341 | 94→85 / 96→99 / 100→92 | 40320 / 41383 / 39260 |
| MXFP4 | 1 | 2808 / 4478 / 1138 | 14259 / 19001 / 10132 | 253 / 261 / 233 | 556 / 402 / 261 | 70→61 / 95→52 / 64→42 | 38253 / 38386 / 37882 |
| MXFP4 | 2 | 3488 / 1200 / 1025 | 23345 / 11128 / 10047 | 266 / 256 / 244 | 389 / 294 / 264 | 74→74 / 98→62 / 45→89 | 35764 / 32688 / 37282 |
| Flash | 1 | 6182 / 3171 / 5229 | 48053 / 29648 / 56535 | 1492 / 966 / 1011 | 2795 / 1242 / 1482 | 76→70 / 62→76 / 63→86 | 2251 / 2778 / 1546 |
| Flash | 2 | 5331 / 3145 / 3348 | 37207 / 28279 / 26033 | 809 / 911 / 830 | 1108 / 1078 / 896 | 52→47 / 62→57 / 92→44 | 3612 / 2166 / 3679 |

* **Nano IQ2** showed lower cold and warm times than the fork in both Rust modes. Demand had the better warm median and p95 in both rounds. The 41.4-second fork trace occurred on a saturated host.
* **Nano MXFP4** favored hints in both rounds. The first demand run also saw pre-run load 31 points above the hinted run. The demand mode missed the fork on both cold and warm median in round one.
* **Flash** favored demand on cold time against the fork in both rounds. In round one hints took 56.5 seconds versus 29.6 for demand and available memory reached 1,546 MiB. In round two hints took 26.0 seconds versus 28.3 for demand. Both Rust warm medians trailed the fork in round two. The hinted run's background changed from 92% to 44%.

The Rust arms had the same cache activity across rounds and settings. The caches describe logical weight views. A miss may still find the pages in RAM. A hint range is an attempted operating-system request, with no guarantee of residency or actual storage traffic. No hint API failures were reported and replay issued no hints.

| Model | Cache / budget MiB | Cold hits / misses / evictions | Replay hits / misses / evictions | First-pass ranges by round |
| --- | --- | --- | --- | --- |
| Nano IQ2 | 768 / 16384 | 3413 / 5547 / 5044 | 3445 / 5515 / 5515 | 6529 / 6529 |
| Nano MXFP4 | 1536 / 16384 | 3136 / 5824 / 5343 | 3159 / 5801 / 5801 | 6747 / 6747 |
| Flash | 6144 / 42000 | 3053 / 5587 / 5037 | 3088 / 5552 / 5552 | 5388 / 5753 |

## Reproduce a quiet comparison

Follow [mapped-weight reproduction](MAPPED.md#reproduction) to prepare a fresh native build, the verified model paths, the independent CPU oracle and engine folder. Use Node 22+. These commands require six permutations and refuse a loaded start. Use a fresh results directory each time. Inspect each `summary.json` for `complete`, all three equality flags and `rounds[].quiet.qualified`. A timeout leaves partial diagnostics and is never a passing result.

```powershell
$ids = '1,21424,1019,9056,1398,10188,1460,13125,100,117,4000,888,21424,2599,3,15,2142,26,12345,1,7,9003,809,50,80040,1012,19771,20444,150410,5360,12,42899'
$short = ($ids.Split(',')[0..23] -join ',')
$trial = [guid]::NewGuid().ToString('N')
$opts = @('--rust', "$run/release/moenet-reference.exe", '--compare', "$run/release/examples/compare.exe",
          '--oracle', $oracle, '--engine', $engine, '--exact', '--mapped', '--threads', '8',
          '--overlap', '--page-control', '--page-mib', '512', '--quiet-wait', '120', '--rounds', '6')
node rust-port/tests/bench.mjs @opts --family nano --ids $ids --budget-mib 16384 --cache-mib 768 --out "results/local/iq-$trial" -- $iq2
node rust-port/tests/bench.mjs @opts --family nano --ids $ids --budget-mib 16384 --cache-mib 1536 --out "results/local/mx-$trial" -- $mx
node rust-port/tests/bench.mjs @opts --family flash --ids $short --budget-mib 42000 --cache-mib 6144 --rust-first --out "results/local/flash-$trial" -- @flash
```

Before changing defaults, repeat on quiet machines with different memory sizes, with both constrained caches and a cache that covers the active set. Compare the ordinary reader as a separate control. Require bit equality, repeatable cold gains and stable warm tails in each intended deployment. Collect actual hard faults, storage bytes and working-set peaks to explain pressure effects. Retain demand paging as the fallback whenever headroom or platform support is uncertain.
