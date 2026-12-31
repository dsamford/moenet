# Nano and Flash CPU reference

For opt-in device execution and the latest FP16 and INT8 operator checks see [CUDA and worker validation](CUDA.md).

See [current Nano and Flash comparisons](CONTROLLED.md), [earlier Flash measurements](PAGING.md), [mapped-weight validation](MAPPED.md), [expert residency](RESIDENCY.md) and [the earlier checkpoint validation](VALIDATION.md) for the tokenizer, streamed inference, mixed quantizations, full logit comparisons and timings. The original CPU run record below is retained to show how the baseline was established.

The Rust crate is a standalone reference for the target model and distributed worker arithmetic. It has no dependency on a running daemon, llama.cpp, a GPU runtime or the application build. [C++ adapters](tests/native/README.md) run in separate processes. Cargo never builds or loads them. Keep the existing deployment as the accuracy and speed baseline.

## Build and run

Run from the repository root in PowerShell. The first build needs the crates pinned in [Cargo.lock](Cargo.lock). With a populated Cargo cache add `--offline`. The lock pins the same release of the Verus support libraries used by the [verification command](README.md#reproduce-from-the-project-root).

```powershell
$id = 'rust-reference-' + [guid]::NewGuid().ToString('N')
$env:CARGO_TARGET_DIR = (New-Item -ItemType Directory -Path ".cache/$id").FullName
$logs = (New-Item -ItemType Directory -Path "results/local/$id").FullName
cargo +1.97.1 test --locked --release --manifest-path rust-port/Cargo.toml *> (Join-Path $logs 'tests.txt')
if ($LASTEXITCODE) { throw "Check $logs/tests.txt" }
cargo +1.97.1 build --locked --release --manifest-path rust-port/Cargo.toml
if ($LASTEXITCODE) { throw 'Build failed' }
$exe = Join-Path $env:CARGO_TARGET_DIR 'release/moenet-reference.exe'
& $exe --help
```

Use trusted, independently pinned GGUFs. The loader checks structure and model geometry. It does not establish artifact authenticity. Use the original digest lists in [gpu-model.mjs](../runtime/wan/gpu-model.mjs) and [flash-model.mjs](../runtime/wan/flash-model.mjs) for the intended profile. The included tests generate their own compact fixtures. No model artifacts ship here.

| Invocation after the executable | Contract |
| --- | --- |
| `estimate nano 38 40 512 <tail.gguf>` | Inspect blocks 38 and 39, including persistent state. Returns 309,817,896 bytes on the pinned Nano MXFP4 tail with default settings. |
| `segment nano 38 40 512 <tail.gguf>` | Redirect binary stdin and stdout. Input and output are contiguous little-endian f32 in row, hidden, stream order with no header. Starts at position zero. One Nano row occupies 36,864 bytes and a Flash row occupies 67,584. Use binary-safe redirection and discard partial output on failure. |
| `target-estimate flash <MiB> <file>...` | Check all 52 trunk blocks and four globals before loading tensor payloads. Nano requires 40 blocks. Supply every part, excluding the separate draft head. |
| `generate nano 4 1,2,3 <MiB> <file>...` | Append three example prompt IDs and print four greedy IDs. No implicit BOS, EOG, template or text tokenizer. Select `flash` for Flash. Use the API to supply EOG IDs. |

The budget is a hard limit on **encoded tensors plus persistent mixer state**. Keep extra RAM available for the directory, decoded constants, allocator overhead, activation scratch, results and any other workers. A resident target loads all selected weights into RAM. `Target::streamed` budgets one pair of expert matrices in addition to the always-resident tensors and state. The CLI uses context 4,096, tiles of up to 16 rows and a seven-row rollback window. The library accepts explicit [limits](src/load.rs). For a production checkpoint, preflight on the destination host before allocation. A successful estimate alone says nothing about numerical parity.

## What the code does

* [GGUF](src/gguf.rs) and [loading](src/load.rs) read bounded little-endian v2/v3 directories, validate dimensions and nonoverlapping byte spans, and support selective reads, standalone layers and complete split sets. Reject ambiguous sources, partial shards, out-of-range extents, wrong geometry and unexpected block tensors. Flash block 24 spanning files has both a synthetic test and a check using the original directories. The Nano IQ2 checkpoint uses the [IQ](src/iq2.rs) and [K](src/kquant.rs) products alongside the original types.
* [Model](src/model.rs) separates block schedules, shapes and router ranking from execution. Nano has 28 routed groups and Flash has 36. Both use 10 of 512 experts with ascending logical-ID reduction. Nano ranks by rounded sigmoid plus bias, Flash by logit plus bias. Both use the unbiased sigmoid to compute weights. [Router](router.rs) checks the selected set using the proved integer ordering predicate.
* [Weights](src/weights.rs) implements F32, F16, BF16, Q8_0 and MXFP4 products, signed block codes, ties-to-even activation quantization, and the optional decoded FP4 reference with per-matrix exceptions. A shared latent row is encoded once per required representation, including when owner and helpers run concurrently.
* [Mixer](src/mixer.rs) keeps half-precision key, value and index caches with causal sparse selection, or a recurrent state ring and convolution history. [Segment](src/segment.rs) reads both branches before modifying the residual, computes the dense or shared path, then combines routed outputs in slot order. Scoped threads are optional. All new execution paths default to serial and unobserved.
* [Chain](src/chain.rs) moves a residual allocation through contiguous CPU stages. `Family::stages` takes exclusive cumulative **routed group counts** and returns native block spans for the routed region. `Segment::partition` takes exclusive **native block counts** relative to that segment. Front and tail blocks are separate from the routed cuts. `Chain::new` admits compatible adjacent stages only. Its first frame is sequence 1 at position 0. Later frame starts must advance even when they overlap a rejected suffix. The wide position flag changes at 65,536. The chain simulates Flash frame admission after transport validation. It does no networking.
* [Target](src/target.rs) repeats each token embedding across three streams, runs the trunk, reduces and normalizes streams with a double intermediate, then projects to the vocabulary. `logits` returns all scores in one tile. `generate` skips unnecessary prefill projections, chooses the lower ID on a tie and includes the first requested EOG. `verify` consumes one pending token and caller-provided non-EOG drafts. Its output is the matching prefix and one correction or bonus. The last emitted token remains pending. Limit proposals to the remaining output allowance minus one. Reset after a failed submission.

### State and proof boundary

The same executable functions appear in the Cargo crate and the Verus harness. `advance` checks a candidate frame against both sequence order and the retained high-water mark, leaving the previous state unchanged on rejection. `commit_prefix` checks the evaluated extent and restores the frontier for the accepted inputs. `q8_dot` proves a signed 32-element integer sum within ±524,288. Only its final scaled floating-point accumulation is outside that integer kernel. The pool map proves packed slots invert to the right ID and lie in one lane. The planner uses the proved pair fit check after accounting for per-card reservations.

These are local, conditional guarantees. Rust callers still establish input preconditions. Verus does not cover the GGUF parser, floating-point evaluation, allocation, cache contents, host evidence, planner optimality, threading or transports. Rust rejects unsafe code in the crate. Compilers, Verus and its standard library, the solver, target platform and ordinary Rust dependencies remain trusted.

## Expert experiment

The implementation tracks `daa8a065c8ad5a220f021c83075f011b225b18af` for Nano suffixes and `50d270ec45b25e01216de6d4a13b82fd837dc066` for mixed CUDA, HIP and SYCL pairs. The latter includes the previously observed local pool and explicit placement sources. The follow-up `91c22b6791ba9d3aca9c014eecb51322fb2ca939` changed documentation and Git attributes only. Its Linux build and physical pair checks remain outstanding. The [experiment ledger](EXPERTS.md) keeps earlier commits and the sibling explicit-pool proposal separate.

1. Enable `Options::observe` at admission to read `Segment::selections` after each completed decode. Consume these private IDs before another call. Feed each owner batch once to [Record::observe](src/pricing.rs), including rejected draft work. Separate phase, width, block, model digest and unique run. This is evaluated demand. It is insufficient for committed-token accounting or reconstructing correlations for arbitrary ID lists.
2. Supply measured device rates, directed link data and complete profiles to the [resident planner](src/placement.rs). For fixed contiguous cuts, search disjoint local pairs and the 15 suffix sizes. Preserve incumbent preferences, weight conservation, staging and spare memory. Direct HIP reserves all slots. The pool copy estimate is `4 × (rows × (latent + k) + helper_jobs × (2 + 3 × latent))` bytes. Keep the chosen implementation and direction tied to its calibration. The caller owns layer cut search and whole-worker budgets.
3. For mixed pairs opt into `Catalog::new_mixed` and `choose_mixed` with local inventories. `Plan::path` records the selected implementation per moved block. `new` and `choose` retain the direct HIP path. [Local binding](src/binding.rs) checks identities, path, site, layout, overlap capability and allocation evidence. HIP remains preferred when the direct path applies. CUDA, HIP and SYCL may share the pool path when both advertise support. [Manifest admission](src/manifest.rs) compares a private explicit list with the approved owner, helper, model, route, block and exact IDs for loaded blocks. The caller supplies trusted independent local evidence. Nothing here authorizes a device or accepts an arbitrary remote binding.
4. Apply each admitted `Pool` with `Segment::set_pool` before starting. The [executor](src/dispatch.rs) groups jobs by packed matrix with a source row and original output slot. Helper completion order does not affect reduction order. The CPU implementation shares immutable weights. It does not move VRAM, launch mixed-vendor kernels, predict actual queue overlap or perform IPC.

## Historical evidence from the first CPU milestone

The [current run record](VALIDATION.md) supersedes the timing and inlining guidance below. In particular, moving scale conversion ahead of the integer sum changes how the compiler handles the inlined loop.

Windows x64 CPU runs used a Ryzen 9 9950X3D, Rust 1.97.1 MSVC, Verus 0.2026.08.30.b432e82, VS 2022 MSVC 19.44.35207, Node 22.23.2. The host exposed an RTX 5090 with driver 610.88. No GPU work, service restarts or deployment changes were performed. The active source was `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87`. This identifies a checkout, not the binary on a live worker. The seven pre-existing untracked pipeline files remained in place. Only this directory contains new project files. Raw test logs are local under `results/local/`.

| Check | Observed result |
| --- | --- |
| Verus and standalone harness | 32 verified, zero errors with `--no-cheating`. The executable ran the partition, replay, expert and quantization checks. |
| Rust | 39 library, two CLI and six integration tests passed in each of two builds, portable release and host-only release. Both used `--include-ignored` with `50d270e` and `b29265e` adapters and the pinned tail. Default tests omit the tail. Clippy passed with warnings denied. |
| Native differential | [Reproduction](tests/native/README.md). Four eight-row, width-32, three-stream fixtures, two routed blocks, one mixer-only and one dense, 512 experts with k=10. Both families, baseline and decoded FP4. All 3,072 residual floats matched bitwise and all 640 IDs matched in order. The native API exposes IDs, not routing weights. |
| Real Nano tail | The 311,211,040-byte GGUF matched SHA-256 `21b9701a6f192adab905e1afa35bfaee3425bd27e379cb85737dcd9b5519a914`. One deterministic nonzero row through blocks 38 and 39 matched all 9,216 residual floats. The CLI reproduced 36,864 bytes. Readout was checked for shape, finiteness and signal only. This tail has no routed layers. |
| Replay parity | Compact fixtures matched serial, tiled, row-by-row, suffix, multi-helper, branch overlap, three-stage replay and rollback outputs. Synthetic small-vocabulary targets reproduced greedy generation after zero, partial and full draft acceptance. Error injection tested invalid admission and reset after a failed projection. |
| JS Flash helper | 160/160 IDs, 13 weight bit differences, maximum absolute error 2.9802322e-8. JS and native round differently. Keep separate arithmetic profiles. |
| Existing engine | `npm.cmd test` on the active checkout with isolated temporary storage, MSVC and OpenSSL 3.2.4 passed 756 tests with one Linux-build skip. |
| Expert branch | 44 targeted tests passed on daa8a06 with MSVC. Ten mixed-pool fixtures passed during development. At 50d270e, 91 passed and four Windows hard-link fixtures failed under sandbox restrictions. The full targeted rerun on the host passed 95/95, including host-only SYCL checks. These are overlapping suites. |

### CPU timing diagnostic

Time one row on the resident Nano tail at position zero. Both C++ adapters used `/O2 /fp:precise /openmp` with one worker thread. The Rust path was serial, with release overflow checks. Each run used two warmups, nine timed decodes, a reset outside each interval and a bitwise comparison on every repetition. Native output buffers were reused. Rust allocated its return value inside the timer. The adapters ran sequentially, experiment first, active baseline second, Rust last. Loading, readout, sampling and transport are excluded.

| Rust build | Active b29265e median | Experiment daa8a06 median | Rust median | Host busy |
| --- | ---: | ---: | ---: | ---: |
| Portable x64 | 65.64 ms | 62.65 ms | 79.52 ms | 99.8% |
| Host-only `-Ctarget-cpu=native` | 86.44 ms | 82.08 ms | 45.05 ms | 100% |

**Performance remains open.** The portable build trailed C++ in this sample. The host-specific build warrants a controlled follow-up. The system was busy, the samples were sequential and compiler targets differed. Host utilization is an approximate aggregate CPU-time delta around the test process. These figures cannot establish a speed advantage or justify enabling native-only instructions on other machines. Earlier runs showed large shifts with load. The isolated Q8 reduction emitted four packed multiply-add instructions on portable x64 where forced inlining produced scalar multiplies. Keep the portable path and recheck generated code when changing compilers.

### Original promotion checklist

The tokenizer, IQ2 and short full Nano comparisons have since been implemented. See [current limits](VALIDATION.md) for remaining qualification.

1. Run complete pinned Nano and Flash MXFP4 checkpoints with identical prompt IDs, forced tokens, multiple context lengths, logits, rankings, EOGs, rollback and recovery traces. Full weights were unavailable here. Real Flash layers, complete model quality, full token throughput and long-context operation remain unmeasured.
2. Implement tokenizer and templates, IQ2 and other approved profiles, the draft model and external protocols. Compare the fork's GGML token projection and full target logit distribution independently of segment-level equality. The current CLI starts from IDs.
3. Qualify the native Rust kernels, memory ownership, actual helper overlap and device-specific behavior on the [hardware matrix](QUALIFICATION.md). Run paired non-saturated tests on each hardware path, then LAN and WAN trials. Keep the incumbent available per device, model and deployment mode until those gates pass.
