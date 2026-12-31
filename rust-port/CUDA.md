# CUDA experts and the worker boundary

[Grouped matrix reuse, tensor cores and checkpoint quality](GROUPED.md) · [Earlier direct-kernel validation](#single-rtx-5090-results).

**Scope.** The optional Rust worker executes paired expert projections on one native CUDA device. A mapped Nano or Flash MXFP4 decoder can delegate every routed expert, or delegate selected IDs and compute the remainder on CPU. The normal CLI and deployed engine are unchanged. There is no automatic GPU fallback on an error.

## What runs

* [Dispatch](src/dispatch.rs) retains the CPU router, bias, tie order, logical IDs and slot weights. After selection it groups work by approved lane. It sends only participating latent rows, with one row shared by its jobs. Returned products scatter into the original top-10 slots. The reduction preserves the reference order regardless of completion order. Attention, other mixers, shared branch, normalization, head, KV and rollback remain with the CPU owner. A failed lane fails the batch.
* Use a [planner binding](src/binding.rs) pool, `Pool::explicit`, `Pool::suffix` or a whole pool. Attach an executor with `Pool::on` before `Target::with_experts`. Unbound lanes use CPU. Keep the worker grant in logical ID order, restricted to the agreed blocks and IDs. Model identity, arithmetic and epoch must agree across all attached lanes, including later installations and chained stages. The host must supply verified checkpoint identity and check placement and budget approvals. The planner does not discover or launch devices.
* [CUDA state](src/cuda.rs) holds an immutable checkpoint and a paired-matrix LRU cache. A wave ends before a new distinct ID would displace a matrix needed by that wave. Direct and FP16 matrices remain in GGUF order. Grouped quantized matrices are tiled once per upload without increasing resident weight bytes. The worker allocates whole pairs, counts scratch against its budget and leaves at least 2 GiB free at admission after opening a private context. This check cannot reserve display headroom against subsequent allocations by other processes. Counters distinguish hits, uploads, bytes, evictions and jobs. GPU faults invalidate the worker.
* The [isolated driver](cuda-driver/src/lib.rs) loads the installed NVIDIA driver dynamically, pushes and restores its own context, and bounds-checks device ranges, source rows and alignment. It embeds hand-written [MXFP4, pack and activation PTX](cuda-driver/src/expert.ptx) and [Q8_0 and FP16 PTX](cuda-driver/src/linear.ptx). No C++ or fork library is linked into the Rust application. NVIDIA's driver JIT compiles the device code. SM80 is the minimum in this implementation. Only SM120 was exercised. The main Rust crate still forbids unsafe code.

## Numerical contracts

| Path | Data and rounding | Independent check |
| --- | --- | --- |
| MXFP4 mapped target, `Ggml` | CPU packs Q8_0 rows and applies the original activation. The GPU executes both signed integer projections via direct DP4A or grouped MMA, preserving the AVX2 lane accumulators and FMA order. | Compare every binary32 logit against the same forced token prefix from the original [CPU fork runs](CONTROLLED.md). |
| `Cpu` MXFP4 | Native CPU activation, FP32 scales, integer blocks and binary64 accumulation on device. | CPU product differential with repeated and out-of-order IDs. |
| `Cuda` MXFP4 and Q8_0 | Device quantization of latent and hidden vectors. Signed INT8 dot products within 32-value blocks, INT32 partial sums, binary32 scale products, FMA and clamped squared activation. Q8_0 stores an FP16 scale. | Compare every unweighted output bit to the untouched fork's resident matrix path. Both matrix paths use INT8 MMA. Rust also exposes direct DP4A. |
| `Cuda` F16 | FP16 weights widened exactly, FP32 input, FP32 lane-local FMAs, ascending XOR warp sum, FP32 activation and output. | The fork's floating-point kernel for paired FP16 matrices. The matrix selector has no effect on that kernel. |
| Independent device probes | Signed INT8 × INT8 with INT32 output and FP16 × FP16 with ordered FP32 accumulation. | [Separate test kernels](cuda-driver/src/precision.ptx) against [scalar oracles](cuda-driver/src/precision_tests.rs). Neither requires the fork or model files. |

Only `Ggml` and `Cpu` profiles can enter the decoder. The standalone `Cuda` profile permits a like-for-like operator comparison. F16 and Q8_0 expert fixtures exercise both projections at real dimensions. Full Q8_0 or FP16 checkpoints, IQ2 GPU execution, FP16 accumulation, FP4 tensor cores and a fully GPU-resident decoder have not been qualified. A single operator match cannot validate router choices or model quality.

The CPU [precision regressions](src/precision_tests.rs) use the four model widths and distinguish F16 from F32 reduction order. In the pinned AVX/F16C DLL, F16 folds eight-value tails into the first accumulator and pairs accumulators 0+1 and 2+3. Rust previously reused the F32 reduction. Two cancellation cases, non-vector tails, signed Q8 boundaries, half midpoints and malformed multirow latent inputs guard the corrected behavior.

## Process and network contract

[MEW1](src/expert_wire.rs) is a private Rust protocol. A [Remote](src/execution.rs) and `serve` take a duplex byte stream. A 64-byte header binds model family, digest, arithmetic, epoch, sequence, block and shape. The handshake must complete before sending expert IDs or activations. One outstanding request carries at most 16 rows and 160 jobs. The reply echoes the ordered descriptors and returns unweighted binary32 products. Both endpoints reject invalid lengths, out-of-order frames, nonfinite values and session mismatches. The client discards the stream on failure. A worker also checks its installed ownership.

The test modes in [cuda_trace](examples/cuda_trace.rs) cover in-process execution (`local`), private TCP loopback (`wire`), a child over pipes (`process`) and a split with IDs 0–255 on CPU and 256–511 on the child (`split`). The relay harness also starts the coordinator and worker independently. Coordinator stdout and worker stdin form the request direction. Worker stdout and coordinator stdin form the reply direction. Keep stderr separate. Only the coordinator receives forced tokens and writes logits.

For external use, supply a mutually authenticated, confidential channel with deadlines, previously verified immutable local files at each endpoint and the same fresh nonzero `MOENET_WORKER_EPOCH`. Set `MOENET_LOGITS_FILE` to a fresh private path for `coordinator-stdio` or `coordinator-split-stdio`. Pair with `worker-stdio` or `worker-split-stdio` respectively, passing `0 1` as the worker token and pass placeholders. Discard output unless both processes succeed. The digest field alone cannot authenticate a peer. Latent vectors and expert IDs are sensitive. No registration, public listener, TLS implementation, deployed wire compatibility, multi-host or WAN qualification is implied.

## Reproduce on Windows x64

Start at the checkout root with Rust 1.97.1, Node 22+, the pinned dependencies and an available GPU. Follow the [Windows guide](../docs/windows-build.md) and [CUDA adapter build](tests/native/CUDA.md). Record the tested revision, patches, driver and binary hashes. Keep binaries under a fresh `.cache` directory and raw outputs under `results/local`. Leave any serving worker alone.

```powershell
git rev-parse HEAD
git status --short
nvidia-smi --query-gpu=index,name,driver_version,memory.free,utilization.gpu --format=csv
$id = 'cuda-' + [guid]::NewGuid().ToString('N')
$env:CARGO_TARGET_DIR = (New-Item -ItemType Directory ".cache/$id").FullName
$env:RUSTFLAGS = '-Ctarget-cpu=native'
$cargo = @('--release','--offline','--locked','--manifest-path','rust-port/Cargo.toml','--all-features')
cargo +1.97.1 build @cargo --example cuda_experts --example cuda_trace
cargo +1.97.1 test @cargo --lib cuda:: -- --include-ignored --test-threads=1
cargo +1.97.1 test @cargo --example cuda_trace
cargo +1.97.1 test --release --offline --locked --manifest-path rust-port/cuda-driver/Cargo.toml -- --include-ignored --nocapture --test-threads=1
$bin = Join-Path $env:CARGO_TARGET_DIR 'release/examples'
# Set $oracle to the independently built adapter executable from tests/native/CUDA.md.
node rust-port/tests/cuda-bench.mjs --rust "$bin/cuda_experts.exe" --oracle $oracle --out "results/local/$id-matrix" --dtype all --rounds 2 --repeats 20 --wait 40 --device 0
```

[Checkpoint validation](tests/cuda-trace.mjs) requires the corresponding fork binary32 trace and the exact same forced token prefix. Pass one Nano shard or the three Flash shards in order. It checks every file against the repository pins and compares every row on every pass. Hashing reads the checkpoint before inference. This is an accuracy run with a warmed file cache. Use one physical GPU for this harness.

```powershell
$tokens = '1,21424,1019,9056,1398,10188'
# Set $nano, $flash (three ordered paths), $nanoRef and $flashRef locally.
node rust-port/tests/cuda-trace.mjs --rust "$bin/cuda_trace.exe" --oracle-f32 $nanoRef --family nano --mode relay --device 0 --budget-mib 4096 --threads 8 --tokens $tokens --passes 2 --out "results/local/$id-nano" -- $nano
node rust-port/tests/cuda-trace.mjs --rust "$bin/cuda_trace.exe" --oracle-f32 $flashRef --family flash --mode relay-split --device 0 --budget-mib 4096 --threads 8 --tokens $tokens --passes 2 --out "results/local/$id-flash" -- @flash
```

## Measurement boundaries

The [operator harness](tests/cuda-bench.mjs) rotates process order and reverses it in the second round. Each process preloads its bank, then makes a first call and 20 synchronous resident calls with the same input. The harness compares complete output buffers and checks every replay for deterministic bits. The one-row case selects all 10 experts. Eight rows rotate the selected top 10 across 12 experts, with nine shared between adjacent rows. These are predetermined jobs. Changing checkpoint routes and evictions are measured separately.

Reported latency includes host dispatch, uploads, arithmetic, result download, synchronization and, for the Rust wire arm, framing and TCP loopback. The first wire call includes negotiation. Initialization costs differ. Rust combines raw pairs in host banks and creates a private PTX context. The fork prepares a native segment and repacks matrices. Neither load timer includes checkpoint read time. No cache flush, power changes, deployment restart or synthetic host isolation is used.

By default each launch requires three consecutive one-second host samples at or below 35% CPU, GPU utilization at most 20% and at least 2 GiB VRAM free. A qualified round also requires post-run CPU at most 35%, no more than 10 percentage points of spread across the paired boundary samples and a passing post-run GPU check. These boundary readings cannot exclude transient in-call contention. `--allow-loaded` permits diagnostic CPU timeouts and retains the classification of each round. It never overrides the GPU start check.

## Single RTX 5090 results

Windows x64, Ryzen 9 9950X3D, 32 logical CPUs, approximately 128 GiB RAM. One RTX 5090 (SM120, 32,607 MiB, display attached), ordinal 0, driver 610.88, driver CUDA 13.3. Native hardware. The C++ comparison used MSVC 14.44.35207, CUDA 13.2.51 and `sm_120a`. The Rust release used 1.97.1 MSVC with `-Ctarget-cpu=native`. No deployed worker was restarted or reconfigured.

The base was `experiment/converge-cards` at `b29265ecdd7b9a0e8cfca670478910af71622c87` with zero tracked patches. The standalone work was untracked in `rust-port/`. Pre-existing untracked pipeline tools, tests and notes were excluded from the fork build. The benchmark used the precision build with shared source rows, before the final CPU FP16 reduction fix, frame allocation check and standalone coordinator CLI. Test binary SHA-256 values were `532767e503b23b3ba10f5cdd7e75deb296be17cf27a8001cfb95764db41a5b8a` for Rust and `30ff3c730189e88267abbb291620c4225f89d8b7bc9b63d618a4d60a8ba586c7` for the fork adapter. The original checkpoint oracle and file pins are recorded in [the CPU run](CONTROLLED.md).

### Accuracy

* The fork's own checker passed 438 small INT8, 429 regular INT8, 300 small FP4 and 294 regular FP4 checks with four CPU threads. Those checks include tolerances. The fork's FP4 control uses a different numerical profile from INT8.
* [Independent arithmetic](cuda-driver/src/precision_tests.rs) passed 27,136 INT8 and 27,136 FP16 results. Each exercised two input vectors for 768→4096, 4096→768, 1536→7168 and 7168→1536. Signed extremes, odd INT32 sums above 2²⁴, subnormals, tie rounding and cancellation are included.
* Both Rust operator arms matched the fork on all **2,488,320 binary32 comparisons** across 24 rounds. This counts 829,440 scalar comparisons per format, excluding the 20 self-replays per process. The totals include repeated values, separate process orders and local and loopback comparisons against the same oracle.
* The initial MXFP4 checkpoint replays compared all 262,144 logits per forced position. Both families matched on two six-position in-process passes, one six-position child-process pass and one six-position CPU/child split. The split handled 837 of 1,680 Nano jobs and 1,105 of 2,160 Flash jobs on the GPU. The independent TCP loopback runs matched two 12-position passes on Nano and two six-position passes on Flash. With an 8 GiB GPU budget the Nano wire run uploaded 1,817 pairs and had no further misses on replay. Flash had 733 slots, 3,027 uploads and 2,294 evictions over both passes. These are changing routed jobs from the actual checkpoints.

### Validation after the precision changes

The updated Rust executables had SHA-256 `f2eaebc59486bcbe1644e3c60332fc4e0039393a4166937476e418f78fa4da0a` (expert operator) and `9648e008b48af9cd4195e50d978b90108a88e985e4a22286fde835d5a90cfc81` (checkpoint runner). The operator replay regenerated all 12 fixtures, verified their digests, and matched all saved first-round fork products on both local and wire paths. The final Flash FP16 wire replay waited for the GPU availability gate and matched on retry.

The two independent process tests hashed the entire pinned checkpoint first. Each exercised two six-position passes with eight CPU threads, a 4 GiB device budget and successful exits from both endpoints. Every one of the 3,145,728 logits per family matched the fork. Both endpoints ran on the same Windows machine.

| Family | Offload | GPU jobs | Uploads | Evictions | Request / response bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Nano | All routed jobs | 3,360 | 1,265 | 0 | 1,067,200 / 10,356,928 |
| Flash | Upper half of each bank | 2,210 | 1,547 | 1,181 | 2,690,760 / 13,614,792 |

These are correctness runs. CPU utilization during execution reached 100.0% for Nano and 99.6% for Flash. Checkpoint runs overlapped other validation work. No multi-host latency was measured.

The longer loopback runs used the [same forced IDs](CONTROLLED.md) and 8 GiB VRAM budget. Per-pass hashes include all logits in position order.

| Family | Positions × passes | GPU jobs | Evictions | SHA-256 per pass |
| --- | ---: | ---: | ---: | --- |
| Nano | 32 × 2 | 17,920 | 2,790 | `f84eabe46cd2c52e3b6ee1408c6e8ddb122bf7dccc84c9e4bc1eafd92d3287ea` |
| Flash | 24 × 2 | 17,280 | 8,613 | `67dab0cf266493d4e929785f8ed0d913a9f6099ec37ef15788df8647ccee602e` |

All 29,360,128 loopback logit comparisons matched exactly. The 733 Flash slots served 9,346 pair uploads over the two passes. The second pass still required 4,626 uploads. Optimizing weight traffic under eviction pressure is separate from tuning the resident operator.

### Test and proof scope

* `cargo test` in the release configuration with all features and ignored fixtures included passed 168 tests. The native CPU block test reproduced 737,280 Nano residuals and 560 IDs. The default library run passed 142 and skipped three fixture tests, all included in the full run. The CUDA driver passed four tests including its precision probe. The checkpoint example passed its CLI test. Clippy with warnings denied passed on the default, all-feature and driver targets.
* Verus `--no-cheating --compile` verified 120 obligations with zero errors and the compiled harness passed. The [new contracts](gpu_bounds.rs) cover sequence increments, wire and payload sizes, bitset indices, capacity transitions for repeated experts, memory headroom and paired offsets for the six weight layouts. This is partial host-side verification. It excludes the LRU implementation, authorization, I/O, floating-point behavior, PTX, JIT and driver calls.
* `npm.cmd test` on Node 22.23.2 passed 756 and skipped one Linux-only build fixture. The fork source and active deployment remained unchanged. Raw traces and manifests are private under `results/local/`.

### Diagnostic latency under load

**Zero of 24 rounds qualified.** The strict run timed out before its first comparison after 40 samples at 52.0–95.3% CPU. A second strict attempt on the final build, after the other validation processes finished, also timed out at 72.1–100% CPU across 40 samples. The GPU was 3% busy with 26,104 MiB free. The classified run used `--dtype all --wait 3 --allow-loaded --rounds 2 --repeats 20`. Among 288 attempted boundary samples across 72 launches, 285 were valid, ranging from 39.3% to 100% with a median of 99.3%. The invalid readings were excluded from the descriptive statistics. GPU boundary utilization ranged from 0 to 18% and free memory from 19,220 to 26,263 MiB. No priority changes or other attempts to displace ongoing work were made.

Each cell is the median resident call time in **microseconds for round 1 / round 2**. The data supports identifying targets for profiling. It cannot establish low-contention parity, a throughput advantage, cold-start performance or full-decoder tokens per second.

| Weights | Family | Rows | Fork | Rust local | Rust TCP loopback |
| --- | --- | ---: | ---: | ---: | ---: |
| mxfp4 | nano | 1 | 136.6 / 163.9 | 225.6 / 121.9 | 484.8 / 700.1 |
| mxfp4 | nano | 8 | 160.7 / 180.8 | 360.6 / 355.6 | 2335.3 / 1760.1 |
| mxfp4 | flash | 1 | 238.3 / 288.0 | 373.8 / 334.8 | 993.6 / 981.9 |
| mxfp4 | flash | 8 | 511.9 / 336.5 | 1229.1 / 1243.8 | 14565.5 / 5508.4 |
| q8_0 | nano | 1 | 164.6 / 140.7 | 148.7 / 118.5 | 407.4 / 461.1 |
| q8_0 | nano | 8 | 182.2 / 378.4 | 450.1 / 484.4 | 1621.7 / 2005.7 |
| q8_0 | flash | 1 | 353.8 / 337.1 | 277.9 / 305.6 | 748.5 / 729.8 |
| q8_0 | flash | 8 | 563.0 / 490.9 | 1347.0 / 1152.0 | 4706.3 / 4398.9 |
| f16 | nano | 1 | 247.3 / 247.2 | 167.1 / 200.8 | 481.9 / 492.4 |
| f16 | nano | 8 | 385.8 / 363.0 | 525.9 / 495.4 | 2144.6 / 2018.5 |
| f16 | flash | 1 | 605.3 / 576.6 | 390.2 / 409.9 | 941.3 / 919.0 |
| f16 | flash | 8 | 880.4 / 953.8 | 2895.8 / 2658.3 | 13280.8 / 10895.9 |

The single-row ordering varied by precision. Every eight-row pair favored the fork in this earlier direct-kernel run. The [grouped comparison](GROUPED.md) now tests both Rust paths against the fork. A Flash batch of eight rows sends 480 KiB of products per return. Keep the CPU and deployed defaults pending full device and link qualification.
