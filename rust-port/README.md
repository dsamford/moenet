# Moenet Rust port

This is moenet's primary build. To run it, start with [local service](SERVICE.md) for one computer or [the controller](controller/README.md#use) for several. [`package/build.sh`](package/build.sh) builds the programs.

For the 130-episode calibration, see the [Rust pilot and lab handoff](pilot/README.md). It includes multilingual programming problems, long-answer controls and cost per accepted outcome.

See [Nano and Flash kernel fusion](KERNEL-FUSION.md), [two half-width HIP cards](HALF-WIDTH.md), [distributed Nano and INT8 links](DISTRIBUTED-DFLASH2.md), [native DFlash2 and MTP](DFLASH2.md), [the multi-card and sampling test plan](NATIVE-ROUND.md), [authenticated transport](transport/README.md), the [R9700 kernel and accuracy handoff](R9700-HANDOFF.md) and [wide Nano and Flash worker results](WIDE-COORDINATOR.md) for the current qualification paths.

## Testing from main

This directory is a separate Cargo project. The older launcher in the repository's root doesn't use it. From the repository root with Rust 1.97.1, run the following smoke tests without weights or a GPU. Put build output under an unused directory in `.cache/`.

```sh
cargo +1.97.1 test --locked --manifest-path rust-port/Cargo.toml --target-dir .cache/rust-port-test --lib --example prepare_layers
node --test rust-port/tests/*.test.mjs
```

Use Node 22 or later. The [device guide](DEVICE.md) covers native worker builds. The [prefill guide](ADAPTIVE-PREFILL.md) describes the paired worker test. For an isolated test of the new transport, add `--local-slots` to that benchmark. This runs a third worker with a bounded temporary file beside its private plan. Use a trusted, local directory for the plan and activation data. The slot transport requires contiguous sequence numbers starting at 1 and the new ready flag 128. The normal pipe remains the default.

To prepare only the two Nano layers used by the benchmark, run the following once with the authenticated Nano input template and a new output directory.

```sh
cargo +1.97.1 run --release --locked --manifest-path rust-port/Cargo.toml --target-dir .cache/rust-port-prepare --example prepare_layers -- nano-eager.json .cache/nano-layers 3 5
```

Pass `--nano-layers .cache/nano-layers` to the paired benchmark. Both engines then read identical standalone weights. Keep local plans, arrays, private expert assignments, checkpoints and raw logs out of Git. A successful CPU test does not qualify a GPU, a model or a WAN deployment.

The experimental [Flash border worker](device/src/prefill/edge.rs) accepts launcher-approved assignments on a direct FP32 pipe. Use the [v2 admission and MBL1 codec](src/border.rs) before launching it. This path disables joining and local slots. The production launcher is unchanged.

**[Adaptive prefill and worker batching](ADAPTIVE-PREFILL.md)** documents the opt-in Rust residual worker, sender flow control, exact Nano and Flash comparisons and the limits of the timing evidence.

**[Fork convergence review](FORK-CONVERGENCE.md)** maps the public adaptive prefill and native worker revisions, Flash borders, coordinator experiments and exactness gates to the Rust implementation.

**[Local service](SERVICE.md)** loads the model once and answers many requests over HTTP on this machine, with streaming and continued conversations.

**[Expert residency and context tests](CONTEXT.md)** covers GPU expert paging, incremental stress runs, the 1M Nano prefill, and separate CUDA graph qualification. See the [engine comparison](MOE-MEMORY.md) and [quality assessment](tests/quality/LONG.md).

**[Multi-GPU execution and native MTP](PEER-DRAFT.md)** covers expert overlap, peer and staged links, Nano and Flash draft inference, target verification and hardware tests. The original results there predate the dedicated GGML arithmetic profile. Keep proposal generation opt-in.

**[Native GPU selection and wide prompts](NATIVE-PREFILL.md)** covers the preceding Linux and Windows handoff, AMD and Intel device checks, adaptive CUDA geometry, shared attention and prompt qualification.

**[CUDA cold loading and expert uploads](LOADING.md)** covers the preceding Windows handoff and complementary loading order tests. The [earlier CUDA profile](CUDA-RESULTS.md) records the previous full-model measurements.

**[Native matrix acceleration and whole-model comparison](MATRIX.md)** extend the [Rust GPU segment worker](DEVICE.md) with AMD WMMA and MFMA, Intel XMX, Apple SIMD-group matrices and Apple TensorOps. [Validation results](MATRIX-RESULTS.md) distinguish physical 5090 runs, offline compilation and host simulations. Only the separate qualification binary needs a reference GPU library.

**[Native hardware handoff](NATIVE.md)** covers the independent CUDA, HIP, Intel and Metal expert implementations, transferable release builds and full-segment tests with pinned mainline GPU libraries. The [mainline audit](MAINLINE.md) tracks planner and worker changes through `5301a24`, including merged phase-cost calibration.

**[Native CUDA experts and worker integration](CUDA.md)** are opt-in. See [grouped execution and quality checks](GROUPED.md) for the tensor-core path. The RTX 5090 runs both MXFP4 expert projections during Nano and Flash decode. Resident operator tests compare MXFP4, Q8_0 and FP16 with the fork. Production worker qualification is still open.

**Nano and Flash CPU reference.** [Review the controlled CPU comparisons](CONTROLLED.md) or [build the standalone crate](CPU.md). The Rust port reads GGUF and Tekken vocabularies, streams selected experts on demand, and supports text completion, forced logits, greedy generation and draft verification. Stateful segments and in-process chains retain the resident expert experiment, explicit lists and mixed-device admission checks. The existing engine remains independent.

On Windows x64, the GGML profile reproduced every binary32 logit over 32 positions on each Nano target and 24 on the three-part Flash checkpoint, both with and without explicit paging hints. No comparison met the quiet-host criteria. Keep read-ahead opt-in. The native-worker profile separately matched all 40 Nano MXFP4 blocks on a two-row test, including 737,280 residuals and 560 expert IDs. See [Flash measurements](PAGING.md), [mapped-weight validation](MAPPED.md), the [copied-weight baseline](RESIDENCY.md) and the [earlier validation record](VALIDATION.md). The [newer 1M Nano prefill and separate generation test](CONTEXT.md) cover one RTX 5090. Interactive continuation at 1M, equivalent Flash runs and distributed hardware qualification remain open.

**Recommendation — proceed in verified slices.** Preserve the stateful, contiguous pipeline across machines. Keep the model responsible for selecting experts. Let the placement planner assign their weights and the local executor decide how to run the resulting work. This division accommodates new MoEs and mixed hardware while keeping imported optimizations testable. Make overlap, resident pricing and explicit expert pools part of the migration scope from the start.

The highest-value early experiments are to rebalance the measured two-site prefill path, remove host copies in split expert execution and check the resident planner against actual serial and overlapped service. None requires changing the model's routing decisions. There is insufficient matched evidence to claim a performance lead over other engines or to retire any backend.

| Read | Decision it supports |
| --- | --- |
| [Longer CPU comparisons](CONTROLLED.md) | Which trials matched, which were loaded and why paging hints stay opt-in |
| [Expert planning](PLANNING.md) | How to use the hierarchical and private planners, and what still needs integration |
| [Device implementation audit](HARDWARE-PARITY.md) | Which hardware strategies are present, missing or untested in Rust |
| [Current engine and evidence](EVIDENCE.md) | Which revisions, llama.cpp transformations, protocols and local measurements define the baseline |
| [Expert experiment](EXPERTS.md) | How to preserve branch overlap, counters, private demand, placement, Nano suffix work, Flash helpers and explicit ID lists |
| [Architecture and proof plan](ARCHITECTURE.md) | How to separate model semantics, state, placement, execution and verified invariants |
| [Research and performance experiments](PERFORMANCE.md) | What transfers from vLLM, Radiance and primary papers, and how to test local, LAN and WAN improvements |
| [Hardware and release gates](QUALIFICATION.md) | What must pass for each device, numerical profile and deployment before replacement |

The standalone library supports offline planning, CPU execution and optional CUDA expert lanes. It can execute a lane over a supplied duplex connection. The deployed scheduler, registration, worker protocol and other GPU paths remain in the fork. The model-specific planners take measured inputs and caller-supplied device evidence.

* [gpu_bounds.rs](gpu_bounds.rs) checks sequence exhaustion, request and reply sizes, expert indices, distinct-expert admission, device payload and paired matrix offsets. The [driver crate](cuda-driver/src/lib.rs) isolates CUDA FFI and embeds PTX. The driver, PTX, floating-point arithmetic and peer authentication remain outside the proofs.

### What runs here

The proof harness and default Rust tests run without weights, worker registration, network peers or GPUs. The [native differential tests](tests/native/README.md) use separate executables. Opt-in tests use local model data and headers. The [checkpoint runner](tests/checkpoints.ps1) checks the SHA-256 of every target file before execution.

* [pipeline.rs](pipeline.rs) proves exact stage cover and unique ownership, high-water rewind, checked append, joint frame and rollback admission, longest agreeing greedy prefix and its effect on the evaluated frontier.
* [admission.rs](admission.rs) proves overflow-safe interval extension, a minimum owner remainder, payload and IPC capacity, allocation reports and bounded free-memory estimates.
* [experts.rs](experts.rs) proves native row validation, suffix boundary and translation, two-device memory feasibility, explicit non-replicated pool permutations, unique lane and packed index, and an exact selection oracle over ordered score keys.
* [quant.rs](quant.rs) proves the Q8_0 integer dot, IQ2 sign parity, Q6 unpacking, Q8_K group sums and checked matrix offsets. [iqdot.rs](iqdot.rs) and [kdot.rs](kdot.rs) prove the packed MXFP4 and IQ octet integer products, eight K-quant lanes and their affine correction.
* [bpe.rs](bpe.rs) verifies the local BPE merge decision, neighbor bounds and tombstone update. The tokenizer supplies the ranks, links and Unicode classes.
* [resident.rs](resident.rs) proves byte accounting for cache reservation and pair replacement, plus tensor and matrix view bounds, page charges, memory headroom and expert group widths. [quant.rs](quant.rs) and [iqdot.rs](iqdot.rs) verify the packed Q8 and MXFP4 sign transfers and saturation bounds. [kdot.rs](kdot.rs) also verifies the signed integer pair reduction schedule used by the optimized IQ and K paths. [src/iqsign_kernel.rs](src/iqsign_kernel.rs) proves the eight packed IQ2 sign operations given valid codebook entries and sign masks.
* [router.rs](router.rs) ports the post-projection CPU router for probability-bias and logit-bias ranking. It uses the verified oracle. Sigmoid, floating-point arithmetic, key conversion and the [test harness](check.rs) are ordinary Rust outside the verified regions.

Verus reported **302 verified, zero errors** with `--no-cheating` across the proof modules, including [expert transfer bounds and speculative state](exchange_bounds.rs), [attention and recurrent indexing](attention_bounds.rs), [native tile and operand geometry](isa_bounds.rs), [weight bank coverage and chunk boundaries](upload_bounds.rs), [CUDA weight layouts, mixer and router geometry](cuda_matrix_bounds.rs), [CUDA transfer ranges](dma_bounds.rs), [expert job grouping](matrix_partition.rs), [portable matrix grid and output ownership](matrix_bounds.rs), [GPU arena and bank allocation, history and MXFP4 expansion](device_bounds.rs), [admission and phase comparisons](admission.rs), CUDA and worker bounds, [fragment coordinates](gpu_bounds.rs) and [trace tile lengths](trace_tile.rs). The executable checks include 7,533 combinations of ternary score vectors and nonempty subsets for five experts, synthetic 512-way ties, all 15 suffix cuts, unordered helper completion, invalid explicit mappings, exact and one-byte-short budgets, the 65,536 position transition, and all 256 Q8 weight bytes against five signed inputs. The inference crate forbids unsafe Rust. The [private file dependency](private-file/src/lib.rs) isolates platform checks for owner-only reads. The optional [Windows mapping dependency](checkpoint-map/src/lib.rs) isolates unsafe calls for mapping, available memory and page hints and requires immutable local checkpoints. The proofs use no application-specific axioms or external proof bodies. Floating point, file I/O, identity and permission checks, the SIMD dependency, the complete tokenizer, planner search, scheduling and threads remain outside these proofs.

A separate synthetic Flash comparison against the experiment's `flashRoutes` matched **160 of 160 selected IDs** after aligning by ID. **13 weights differed in bits**, maximum absolute difference 2.9802322×10⁻⁸. The JS fixture rounds the sum and division differently and emits rank order. The CPU-style reference sums in double in ascending ID order. Keep these separate arithmetic profiles. This test begins at supplied logits and checks neither the gate projection nor model quality.

### Reproduce from the project root

Use the [Verus binary release](https://github.com/verus-lang/verus/releases/tag/release/0.2026.08.30.b432e82) with the [matching Rust toolchain](https://github.com/verus-lang/verus/blob/release/0.2026.08.30.b432e82/rust-toolchain.toml). Tested on Windows x64 with Verus `0.2026.08.30.b432e82`, Rust `1.97.1-x86_64-pc-windows-msvc`. The official x86-win ZIP SHA-256 is `fe078439aa6ce6b45a86559a804cd9101f36f0adb449d5a317e95739a954d45a`. The local tool was unpacked in an ignored cache. No system compiler defaults were changed. The entry point uses Verus directly so the same executable bodies are checked and compiled.

```powershell
$verus = '.cache/rust-port-verus-b432e82/verus-x86-win/verus.exe'
$out = New-Item -ItemType Directory -Path ('.cache/rust-port-check-' + [guid]::NewGuid().ToString('N'))
$check = Join-Path $out.FullName 'check.exe'
& $verus --no-cheating --compile rust-port/check.rs -o $check
if ($LASTEXITCODE) { throw 'Verification or compilation failed' }
& $check
if ($LASTEXITCODE) { throw 'Executable checks failed' }
```

Optional differential check with Node 22.23.2 and the experiment reference available under `.cache/expert-overlap`. Use `50d270e` in a separate worktree. Verify the reference modules match the pinned version. The active checkout does not contain that implementation.

```powershell
git -C .cache/expert-overlap diff --exit-code 50d270e -- runtime/wan/flash-experts.mjs runtime/wan/flash-model.mjs
if ($LASTEXITCODE) { throw 'Changed Flash reference' }
node --input-type=module -e "import {flashRoutes} from './.cache/expert-overlap/runtime/wan/flash-experts.mjs';
const bias=Float32Array.from({length:512},(_,i)=>(i%7-3)/64);
for(let t=0;t<16;t++){
  const z=Float32Array.from({length:512},(_,i)=>((i*17+t*29)%101-50)/16);
  const {ids,weights}=flashRoutes(z,bias);
  console.log(Array.from(ids,(id,j)=>id+' '+weights[j]).join(' '));
}" | & $check --compare-flash
if ($LASTEXITCODE) { throw 'Flash comparison failed' }
```

### Historical evaluation before the CPU port

See [the CPU run record](CPU.md) for subsequent builds, new source pins, skipped platforms and timings.

Test target was Windows x64 CPU verification and offline/loopback fixtures. Inventory showed an RTX 5090, driver 610.88. No kernels, native checker, actual model inference or live distributed sessions were launched. No new throughput figures are claimed. Existing local artifacts were reviewed in aggregate. Compiler and driver details unavailable for those historical runs remain unknown.

| Scope | Outcome |
| --- | --- |
| C targeted Node tests | `gpu-calibration`, `mtp-proposal`, `target-output`, `native-stages` and `network-records`. 17 passed, 2 compiler-dependent skips in the initial shell. Full rerun included MSVC. |
| D targeted Node tests | `resident-demand`, `resident-planner`, `flash-resident-placement`, `nano-resident-placement`, `expert-inspect`, `expert-stability`, `expert-totals`, `flash-compression`, `flash-chain` and `flash-handoff`. 71 passed, 25 skipped, zero failed. The skipped TLS fixture was then exercised in a separate `flash-chain` run with OpenSSL 3, 13 passed. Remaining 24 skips require Linux. Counts overlap across these runs. |
| C full `npm.cmd test` | Sandbox run had 78 failures including Windows hard-link EPERM errors. First host run had 753 passes, three failures including a parent test and one skip. Report publication hit rename EPERM. Final host run with isolated TEMP/TMP, MSVC 14.44.35207 and OpenSSL 3.2.4 passed **756**, failed **0**, skipped **1** Linux-build fixture. The intermittent rename issue remains open. |
| Out of scope for this run | Full D suite, P execution, uncommitted Nano changes, merged candidate, Linux/macOS builds, physical accelerator qualification, long-context numerical tests, WAN trials, packaging and release. |

Tests refer to the snapshots in [the evidence ledger](EVIDENCE.md). The full checkout suite also discovers the existing untracked pipeline tests. The other worktree was actively changing and its later edits were excluded from the pinned results. Raw Node output stayed in ignored `results/local/`. Only this study directory is intended for version control.
