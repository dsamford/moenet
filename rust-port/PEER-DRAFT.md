# Native expert exchange and speculative inference

This handoff is based on `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local Rust-port patch. The deployed fork, registration services and llama.cpp checkout are unchanged. Windows x86-64 includes CUDA and Intel. Linux x86-64 includes HIP and Intel. Use the earlier [build instructions](NATIVE-PREFILL.md) and a fresh build directory. Do not treat a successful compile as physical validation.

**Qualification status.** The Rust draft is an opt-in proposal generator. Keep the target authoritative for accepted tokens, hidden rows, stopping and rollback. Full GGML draft equality failed on the 5090. A different proposal or acceptance margin can affect the amount of work even when the target emits the correct tokens. The new worker has no permission to promote itself or change routing in an existing deployment.

## Execution

[The layer graph](device/src/graph.rs) submits routed experts as soon as their input exists. In the target graph and Nano MTP this can precede attention or recurrence. Flash MTP routes from the post-attention FFN input. It can overlap helpers with the shared FFN. Each helper owns complete experts with stable local IDs. Independent GPU queues can progress together. The owner launches its share before collecting helper results. A stage depending on an earlier residual still waits for it.

[Split execution](device/src/split.rs) reads ten routing IDs per row. The probability array stays on the owner. Each active helper receives one full latent tile and a remapped job array. It packs only active output vectors on the device. The owner scatters raw words into the original top-ten positions before reducing in the original order. Reusing dead router logits and the intermediate projection buffer avoids per-packet GPU allocations. The staged fan-out path reads one copy of the latent tile. No inactive helper receives matrix work. Full expert delegation is legal. IDs must be disjoint, valid and local to the assigned block.

For each helper set `transfer` to one of the following values. A noninitial stage accepts the same option for its incoming residual.

| Policy | Behavior |
| --- | --- |
| `auto` (default) | If either endpoint uses HIP, skip direct probes and always stage. Other backends try direct access where supported. |
| `peer` | Require native device peer access. A helper must pass both directions. A stage needs its incoming direction. |
| `staged` | Skip peer access. Use this explicitly for AMD sessions. |

Every multi-device plan requires distinct PCI addresses and exact product bindings. Never use the same card twice in a production plan. Probe each device with `moenet-gpu probe BACKEND ORDINAL`. Direct admission checks raw transfer markers before the first tile. See [HIP failure handling](HIP-SAFETY.md) before requesting explicit peer DMA. A corrupted marker, failed driver operation or missing required link aborts execution. An intermediate stage checks the residual for nonfinite entries on its GPU and reads back one status word per row. No stage window advances until all outputs pass. Inspect `expert_exchange` and `stage_exchange` counters for actual staged and peer bytes. Probe traffic, route lists, slot lists, and local device copies are excluded.

| Backend | Implementation and limits |
| --- | --- |
| [CUDA](device/src/cuda/peer.rs) | Directed access for live context pairs, a nonblocking copy stream and cross-context events order both producers, both consumers and source reuse. DMAs sharing an endpoint can serialize. A product name alone does not establish connectivity. |
| [HIP](accelerator/src/hip.rs) | Explicit opt-in only. Directed enablement, system-scope events, asynchronous DMA and bounded group completion. Each GPU can retain its own ISA and projection policy. |
| [Intel](accelerator/src/intel/peer.rs) | Independent OpenCL contexts exchange via a pair of Level Zero device buffers and external memory imports. Requires the same ZE driver, unambiguous PCI identities, device peer support and the corresponding DMA-BUF or Win32 extension. A 4 MiB chunk uses two local GPU copies and a synchronous ZE peer copy. Allow room outside the tensor budget for each directed link. |
| Mixed vendors | Host staging preserves original bytes. A forced peer-only request across backends fails. |

Relevant driver contracts are documented in [CUDA peer access](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PEER__ACCESS.html), [CUDA events](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html), [HIP streams](https://rocm.docs.amd.com/projects/HIP/en/develop/doxygen/html/group___stream.html), [Level Zero](https://github.com/oneapi-src/level-zero/blob/master/include/ze_api.h) and [OpenCL external-memory declarations](https://github.com/KhronosGroup/OpenCL-Headers/blob/main/CL/cl_ext.h).

## Native MTP

[The checkpoint loader](device/src/draft_weights.rs) authenticates both entire public MTP files and validates architecture metadata, shape, dtypes and tensor inventory before model execution. The only accepted checkpoints are the pinned MXFP4 Nano (block 40, width 3,072) and Flash (block 52, width 5,632) heads. Each has its own raw Q8 embedding, input projection, attention and indexer, shared FFN, 512 routed experts and Q8 vocabulary projection. The target checkpoint is separate. The only new CUDA C++ source in this handoff is the separate Nano projection test adapter. Building it requires the untouched fork checkout.

* `moenet-gpu draft PLAN.json NEW_OUTPUT.json` takes a plan with `family` (`nano` or `flash`), `checkpoint` (absolute MTP file), `device`, optional `helpers` and `rounds`. Each helper has a device, transfer policy and a `blocks` map keyed by the decimal draft block number. Use the same device schema as a segment. The output path must be new.
* `moenet-gpu draft-serve PLAN.json` keeps weights and KV resident. Omit rounds or supply an empty array. Write one JSON request per line and read one reply per line. End the process at sequence end. Any invalid request terminates the session.
* A confirmed request contains `tokens` (1–16 confirmed inputs), `states` (one flat binary32 target hidden row per input), `pending` (the next target token) and `depth` (0–7). Confirmed token at position p pairs with target state p−1, initially zero. Depth zero commits without proposing. The committed length plus the requested depth must fit 4,096 positions. The reply includes committed `position`, proposed `tokens`, integer `gaps`, diagnostic `sha256` and `timing_ns`. Only proposed IDs and gaps should be used for scheduling. The digest covers raw winner ID and two scores per proposal followed by all normalized draft hidden rows. Timing excludes loading, the final host digest and JSON handling.
* Alternatively, after a reply the streaming client can submit `position`, `target`, `states` and `depth`. Evaluate the previous pending token and any prefix of the offered tokens through the target. Send one greedy target decision and one target state per evaluated input. Use the returned `emitted` array as the only generated output. It consists of the matching target prefix and one correction or bonus. Rewind the caller's target cache to the returned position. Only the retained target states enter the next draft batch. The last emitted token remains pending. Respect the caller's output budget and stop tokens when choosing a prefix and ending the sequence. This is a local JSON protocol. It does not replace the existing WAN coordinator or implement sampling.
* [Proposal kernels](device/src/draft_kernels.rs) perform normalization, residuals and a stable two-pass top-two reduction over 262,144 entries. The lowest token wins ties. Ties count as the second score, yielding zero margin. The score difference is computed in binary32 and rounded in binary64 on the host. The proposal chain consumes GPU token and hidden buffers directly. The worker downloads a diagnostic hash input after the chain completes.

## Hardware qualification

Check both GPUs are available first. Use [the MTP commands](tests/native/DRAFT.md) and [the accelerator transport tests](accelerator/README.md). For target tests use Rust-only device files with backend, index, product, canonical PCI address, budget_mib and optional path. Keep the same routing and both plans for each pair.

```powershell
node rust-port/tests/native/segment-diff.mjs nano-peer $worker owner.json $nano --pinned --rust-gpu auto --helper helper.json --transfer peer --rows 4096 --tile 512
node rust-port/tests/native/segment-diff.mjs flash-peer $worker owner.json $part1 --pinned $part2 $part3 --rust-gpu auto --helper helper.json --transfer peer --rows 512 --tile 512
node rust-port/tests/native/draft-check.mjs --id nano-peer-draft --runner $worker --family nano --backend cuda --checkpoint $nanoMtp --helper helper.json --transfer peer
```

To isolate bidirectional CUDA copies without loading a model, choose two idle ordinals using `MOENET_TEST_GPU_0` and `MOENET_TEST_GPU_1` (defaults 0 and 1). Run the following in the pinned CUDA build environment. The corresponding HIP and Intel commands are in [accelerator tests](accelerator/README.md). The shared test checks unaligned transfers, guard regions, source reuse and teardown with pending work. It requires a direct link.

```powershell
cargo +1.97.1 test --release --locked --manifest-path rust-port/device/Cargo.toml --target-dir .cache/cuda-peer-test --features cuda --test cuda_peer -- --ignored --exact cuda_peer --nocapture
```

The segment and draft commands stripe odd experts to the helper, check actual counters and compare a forced staged run. Repeat in reverse, with mixed devices using auto, and with different direct/matrix policies. Also test adjacent stage plans with the incoming transfer forced to peer and to staged. Retain the profiler timeline showing simultaneous kernels on distinct physical GPUs and DMA bytes per direction. Record the PCI topology, free memory, compiler, driver and host load. Reject a speed claim without repeated quiet measurements, identical accepted outputs and the same speculative depth.

## Evidence and remaining gates

The test machine has one NVIDIA GeForce RTX 5090, driver 610.88 and a Ryzen 9 9950X3D. Windows targeted SM 120 with Rust 1.97.1, nightly 2026-08-12 for device code and CUDA 13.2.51. The CUDA test adapter used MSVC 14.44.35207 and SM 120a. The projection tests measured 100 percent CPU load. Segment measurements are reported separately below. CUDA activity was checked before launches. No services were stopped. All observed times are contested wall times. No WAN, full-model quality, energy, speedup or peer-bandwidth claim follows from these tests.

**Live target segment comparison.** Input rows use the deterministic binary32 fixture in [segment-diff.mjs](tests/native/segment-diff.mjs). The native fork uses 16-row frames and matrix projections. Rust uses 512-row tiles with automatic projection selection. Both consume original MXFP4 weights, with the layer file verified separately for Flash. Segment totals exclude weight loading, external protocol framing and extra rollback probes. The fork's first frame includes reset. Rust reports two complete passes with reset and partial rollback validation. The digest below must match byte-for-byte on every pass.

| Target | Rows | Words | Pinned SHA-256 |
| --- | ---: | ---: | --- |
| Nano blocks 3–4 | 4,096 | 37,748,736 | `46d460229a0d601132a8f1b9e5ff7c623bc633d1332cec9579bd90c25de84f94` |
| Flash block 3 | 512 | 8,650,752 | `546a7c5d7519156fbeb176c0a5186d3633ea330f80ecb838a47c8e43eea40aa9` |

Final worker timings in milliseconds are single observations. CPU columns show the load before and during each process. The measured sections include multiple layers for Nano and one for Flash. These figures cannot be converted to full-model generation speed.

| Model | Rust first | Rust replay | Fork | CPU Rust | CPU fork |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano | 165.26 | 143.07 | 666.50 | 73.5% / 85.2% | 77.8% / 94.4% |
| flash | 38.66 | 40.40 | 136.90 | 74.3% / 95.4% | 100.0% / 100.0% |

**Draft checks.** Use [draft-check.mjs](tests/native/draft-check.mjs) to compare repeated execution, the persistent process, a shortened first branch, single-device matrix execution, and the target correction path. Four successive rounds of test inputs commit 2, 1, 6 and 2 tokens. Proposal depths are 7, 1, 3 and 2. These are synthetic states with dyadic components. They are deliberately reproducible and cannot be used to infer acceptance rates on natural language.

The separate projection test invokes the unmodified Nano CUDA input and head headers. All 4,613,154 words across batches of 1 and 16 matched, including normalized pairs, input projections, all 262,144 logits per row, token IDs and rounded margins. These measurements average 64 invocations after eight warmups with independent input and head fixtures. Neither side uses graph capture. Values are microseconds per batch, excluding file I/O.

| Nano rows | Rust input | Fork input | Rust head | Fork head |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 37.39 | 46.33 | 572.28 | 546.12 |
| 16 | 51.68 | 131.82 | 1,107.12 | 620.77 |

The 16-row head is a measured regression. The dense matrix kernel runs two groups of eight input rows over the vocabulary. Check memory traffic and tile ordering on a quiet GPU before changing the mapping. The current draft chain calls the vocabulary head for one prediction at a time.

**Full GGML CUDA comparison.** For the independent control, load the corresponding standalone MTP file using the b13735 NemoChonk graph with `load_mtp`, a single CUDA device, no target context, 4,096 positions, batch and microbatch 16, and Flash Attention disabled. Leave `MOENET_CUDA_DRAFT` unset. Pair each confirmed token with the preceding target state, replay pending and proposals through the ordinary GGML projections, take the top two logits and normalized next state, and remove the speculative suffix after every round. The local control used llama.dll SHA-256 `afde9cb315391702a933fecbe2f73f208b2db4f00844e04ce41a4942b70f49f4` and ggml-cuda.dll SHA-256 `ebb792f93ad9d2156398f1d12f0cb0c98fbf02bfa51d7acb85b68b1ebbdb7770`.

[The saved fixtures](tests/native/draft-ggml.mjs) and `--require-ggml` make this failure reproducible without the DLLs. Nano matched 13 of 13 proposals and Flash matched 8 of 13. Flash first differed at proposal three of round one (Rust 1051, GGML 1049). Both models differed on all 13 rounded margins and all four joint digests. The joint digest cannot by itself identify the first differing tensor. A separate Nano run with the fork's native-q8 projections enabled also matched all 13 token IDs and zero rounded margins. Matching the independent projection boundaries is insufficient to establish agreement through attention and the expert block. Preserve separate controls for the native projections and GGML graph. Do not use draft confidence to bypass target verification.

**Split control.** In a test-only two-context setup on a single 5090, moving all odd-numbered experts to the second context preserved the unsplit token, margin and state/score hashes on both models. Both ran 17 active helper tiles. The Nano path staged 393,216 bytes and avoided 417,792 bytes of inactive products. Flash staged 786,432 bytes and avoided 835,584 bytes. Both recorded zero direct peer bytes. This measures a reduction in payload size. Physical concurrency, P2P correctness under load and link throughput still require real pairs.

**Build and proof coverage.** Verus with `--no-cheating --compile rust-port/check.rs` reported 302 verified and zero errors. [Exchange bounds](exchange_bounds.rs) cover packed transfer lengths and coordinates, non-overlapping writes assuming unique and correctly owned job lists, two-pass top-two indexing, carry positions, speculative windows and replay. [Prefix verification](pipeline.rs) bounds the number of target rows retained after a shortened or rejected proposal. The proof does not establish driver ordering, DMA correctness, floating-point equivalence, faithful code generation or that external states came from a target. Tests exercise all possible rejection positions through depth seven.

ROCm 7.1.1 with clang 20 produced 21 checked GPU objects including gfx906, gfx950 and gfx1201. Intel ocloc 26.40.40196.8 compiled 23 direct and 22 XMX targets, 1,417 kernel entries in total. The six additional kernels compiled without spills. PVC-VG 0x0bd4 stays direct-only. Windows and Linux Intel sources matched SHA-256 `9f868059b92043f4e0953973a2fdc5de425b66ef49f0ea9a6034cb06cc6a3ca5`. No AMD or Intel hardware was available. Other NVIDIA architectures and Apple paths were not run in this pass.

## Checks for this handoff

* The Windows CUDA and Intel build passed 24 worker tests and 27 comparison tests. The Linux HIP and Intel build passed 17 worker tests and 20 comparison tests. Release Clippy passed for both builds. CUDA-only and Intel-only Windows workers also passed compile checks.
* The 5090 ran the projection-tail and synthetic two-context tests, both real split MTP cases and both checkpoint authentication checks. The paired CUDA, HIP and Intel integration tests compiled. No two-card test ran here.
* The reference crate passed 170 tests, with three external-fixture checks skipped (full Nano block dump, layer dump and tokenizer headers). The compatibility worker passed six tests. The accelerator crate passed 17 host tests. The CUDA peer integration target passed seven host tests.
* The port's 50 Node tests passed. The Windows repository suite first encountered two HTTP fixture timeouts under load. The 18-test file passed in isolation. Repeating the complete test command at four-way concurrency passed 756 tests with one Linux-only check skipped on Windows. Node 22.23.2 was used.
* The modified Rust files passed targeted formatting checks. The full device formatting check also traverses an unchanged extra blank line in `device_bounds.rs`. The previous proof file was left as supplied.
