# Native matrix execution and full checkpoint validation

**Use `moenet-gpu` for independent execution.** Use `moenet-compare` only in a test environment with a separately trusted, SHA-256 pinned GPU library from the fork. Both use the same [Rust graph](device/src/graph.rs). Loading the reference in the qualification process lets the two engines share authenticated input files and compare each block on the same physical GPU. The standalone worker has no dependency on the reference implementation.

See [CUDA cold loading](LOADING.md), [the previous CUDA qualification](CUDA-RESULTS.md), [the original matrix measurements](MATRIX-RESULTS.md), [worker and plan format](DEVICE.md) and [the earlier 4,096-position test](DEVICE-RESULTS.md). Repository revision `b29265ecdd7b9a0e8cfca670478910af71622c87` plus the local `rust-port` snapshot is the working tree. Keep the actual patches and artifact hashes with the test log.

## Device selection

The default is `auto`, which uses `matrix` where the card supports it. See [wide prompts and automatic tile selection](NATIVE-PREFILL.md) for `auto` and the expanded target list. Set the Rust device's `path` to `matrix` to request native grouped projections. The Rust driver rejects an unsupported request. Each backend has its own compiler and instruction family. A GPU product name alone does not qualify the path. `moenet-gpu probe BACKEND ORDINAL` returns a `matrix` field with the instruction family, output columns per workgroup and workgroup size. A null field means the device cannot run this matrix path. Check the effective kernel in each operator report.

| Device | Matrix label | Threads | Operation per 32 codes |
| --- | --- | ---: | --- |
| CUDA SM80+ including RTX 5090 | `cuda-imma-s8` | 128 | Signed integer 16×8×32 MMA |
| RDNA3 and RDNA4 including R9700 gfx1201 | `amd-wmma-s8` | 128 | Two signed WMMA 16×16×16 operations on wave32 |
| MI100 and MI200 | `amd-mfma-s8` | 256 | Two signed MFMA 16×16×16 operations on wave64 |
| MI300 and MI350 | `amd-mfma-s8` | 256 | One signed MFMA 16×16×32 operation on wave64 |
| DG2, PVC and Xe2 with XMX | `xmx-dpas` | 64 | SIMD8 or SIMD16, one, two, four or eight rows, signed K32 dots |
| Apple M4 | `simdgroup-f32` | 128 | Four 8-wide K slices, SIMD-group matrix multiply and accumulate |
| Apple M5 Max | `tensor-int8` | 32 | Metal Performance Primitives INT8 tensor operation with INT32 output |

[The shared Rust group builder](device/src/group.rs) records up to eight occurrences of one expert in routing order. A nonleader has count zero. Both projections reuse the same records, including across weight banks. Dense projections group consecutive rows. The standard grid covers 64 columns per workgroup. Adaptive CUDA also supports 32 and 128 columns. Tail loads repeat a valid row or column and stores are masked to the live rectangle. The same selection works for owner and helper devices.

For MXFP4, the Rust nibble transform supplies signed half-unit codes. Q8_0 supplies signed bytes. Each block dot starts at zero. A 32-term signed byte dot and any of its partial sums are within the consecutive integer range of binary32. This makes M4's FP32 matrix accumulation suitable for the integer dot. The separate FP32 block scales are multiplied first and accumulated by increasing K using one FMA per block. Actual instruction behavior and math-library rounding still require physical verification. FP16 weights keep the ordered widened FP32 kernel, including under a matrix policy. An FP16 result must report `float_project` and no matrix tile.

* [AMD implementation](device/amd_matrix.cl) follows AMD's [RDNA4 WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html) and [CDNA4 MFMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cdna/cdna4-dense-mfma-builtins.html) operand layouts. Require ROCm Clang, device libraries and the bundled `llvm-objdump`. [The build check](device/amd.rs) inspects the matrix entry, including signed input flags on gfx1201. A build may include several exact targets.
* [Intel implementation](device/intel_matrix.cl) uses the [Intel subgroup matrix extension](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html). The driver checks hardware capability, the actual compiled subgroup width and the kernel workgroup limit. If optional XMX compilation fails, the device can still expose the direct program. The Rust graph rejects `matrix` without its pipeline.
* [Apple implementation](device/apple_matrix.metal) compiles separately from the direct library. M4 uses [SIMD-group matrix operations](https://developer.apple.com/videos/play/tech-talks/10858/). M5 needs Apple10, Metal 4 and the [integer tensor support introduced in OS 26.4](https://developer.apple.com/videos/play/tech-talks/111432/). If the 8×64×32 descriptor fails at compilation, the host tries the 16-row form with eight padded rows. Both use the same active coordinates. Record the selected MPP descriptor from stderr and confirm the hardware unit in a device trace. Runtime failures end the run.
* CUDA SM61 and SM75 keep their direct signed dot path. This change does not enable approximate FP4 math, change service settings or replace the fork's deployment.

## Build and qualification

Use the [isolated CUDA build setup](DEVICE.md#build-or-use-the-handoff) or [portable toolchains](accelerator/README.md). The new CUDA archive targets Windows x86-64 only. The original cross-vendor handoff contains the two executables side by side under `bin/windows-x86_64` for CUDA and Intel, and under `bin/linux-x86_64/gfx1201` and `bin/linux-x86_64/gfx950` for the corresponding HIP architecture and Intel. The Windows and Linux `cuda_experts` binaries write fixtures. Extract into a fresh checkout and verify `SHA256SUMS` from its root. Apple requires a local build.

Add `qualification` to the chosen backend feature list to build the comparison executable. A normal build without this feature produces only the independent worker. For example, after setting up the CUDA environment in a fresh process and pointing Cargo at a fresh target directory, run

```powershell
cargo +1.97.1 build --locked --release --manifest-path rust-port/device/Cargo.toml --features cuda,intel,qualification --bins
cargo +1.97.1 test --locked --release --manifest-path rust-port/device/Cargo.toml --features cuda,intel,qualification
node --test rust-port/tests/*.test.mjs
```

On a confirmed idle card, run `probe` followed by the [operator and stored residual checks](DEVICE.md#qualification-sequence). Each ID below must be new. Select the actual backend, ordinal and physical identity. Start with direct. Repeat on the native matrix path when advertised.

```text
node rust-port/tests/native/operator-check.mjs --rust-gpu --id RUN --generator GENERATOR --runner WORKER --backend hip --device 0 --path matrix --repeats 3
```

These checks cover 18 combinations of geometry, precision, grouped routing and padding. Preserve every mismatch. Confirm the matrix instructions in the device trace or disassembly before claiming acceleration. Neither compilation nor a dispatch name proves a speedup.

### Whole model

[Build the untouched reference separately](NATIVE.md) and prepare its device JSON with an absolute local library path, verified digest, ordinal, backend, exact product, architecture, path, optional PCI binding and budget. The reference backend name `sycl` maps to Rust `intel`. In a comparison, each side must enumerate the same physical board. Only use trusted libraries and immutable checkpoint files. Prefer an explicit PCI address on multi-device systems.

The [case writer](tests/native/full-case.mjs) sets a reproducible 27-position prompt, the original GGUF digests and four warm rounds. The full-model comparator uses the same budget for both engines. The tested 5090 case used 8,192 MiB **per engine**. Provide room for two simultaneous copies of the largest block, both sets of workspace and driver reserves. The Node timing gate monitors CUDA ordinal 0 and requires the two budgets plus 2,560 MiB free at start. For other backends, perform the corresponding vendor load and identity checks and use the comparator directly.

```text
node rust-port/tests/native/full-case.mjs NEW_NANO_CASE.json DEVICE.json matrix NANO_MXFP4.gguf
node rust-port/tests/native/full-case.mjs NEW_FLASH_CASE.json DEVICE.json matrix PART1.gguf PART2.gguf PART3.gguf
node rust-port/tests/native/compare-full.mjs NANO_RUN COMPARATOR NEW_NANO_CASE.json
node rust-port/tests/native/compare-full.mjs FLASH_RUN COMPARATOR NEW_FLASH_CASE.json
```

Run sequentially. Keep private plans and raw logs under `results/local/`. The monitored runner waits up to 45 one-second samples by default. Append `--wait 7200` to allow up to 7,200 samples for a quiet start, with the final 120 recorded. Both CPU and GPU must pass before it launches. Three consecutive valid samples must each show at most 35% CPU busy with a spread no greater than ten percentage points. The post-run and in-run CPU, GPU, sample validity and memory checks in [the benchmark gate](tests/grouped-bench.mjs) can independently reject a result. `--allow-loaded` permits an accuracy run if the CPU stays busy. It does not override the device guard. A failed quiet check cannot substantiate a performance comparison.

For an unmonitored correctness run on another platform, use `moenet-compare CASE.json NEW_LOGITS.f32`. Capture stdout as JSON Lines and stderr separately. [The comparator](device/validation.rs) authenticates all model files, validates the complete target and checks every planned block before execution. It uses Rust tokenization, embedding lookup and the same Rust head on both sides. The entire trunk runs on the GPU. Only one paired block is resident at a time. It processes the whole prompt in 16-row tiles before advancing to the next block. No CPU model substitutes for a GPU block.

The two independent residual streams advance only after a bit comparison. On each block the holder of the first loading slot alternates, and timed execution order reverses each round. Each warm round starts at position zero after reset. The final round also rewinds and replays up to seven positions per tile. A digest covers each complete block result. The checker compares every final vocabulary logit, rejects nonfinite values and reports next-token IDs and teacher-forced negative log likelihood. [The Node verifier](tests/native/compare-full.mjs) checks layer coverage, the file hash and size, predictions and loss against the raw logits. Monitored runs also require per-block device, matrix policy and dispatch evidence from the current comparator.

Timing pairs are in **Rust, fork** order. Sum the matching decode round across all blocks before taking warm medians. Decode includes host-to-device and device-to-host transfers at each boundary. It excludes checkpoint verification, uploads, resets, suffix replay, head calculation and log writing. The first recorded round is the first decode of uploaded weights. Both engines share the OS page cache in a single process. Do not label these data as cold storage throughput, resident full-model throughput or a WAN trial.

### Check another machine against the RTX 5090

Use the identical `full-case.mjs` prompt, original pinned checkpoint files and a matching reference library for the local backend. Capture the comparator's JSON Lines as UTF-8, with stderr kept separate. Then run

```text
node rust-port/tests/native/verify-full.mjs CASE.json TRACE.jsonl LOGITS.f32
```

[The cross-device checker](tests/native/verify-full.mjs) compares input token IDs, ordered per-block residual SHA-256 digests and the complete logit digest against the [5090 controls](tests/native/full-vectors.json). It verifies the actual logit file, shape, predictions and loss. Residuals are checked from the trusted comparator's per-block reports. If both engines on a new device agree with each other but differ from the 5090, the first differing boundary is still a failure. Preserve the trace and isolate that layer. A difference in the shared host projection may surface only at the final digest. This step checks accuracy and does not qualify timing.

## Formal scope

[The verified launch function](matrix_bounds.rs) is used in the actual graph. It checks geometry, mode, batch count and products before dispatch. [The grouping proof](matrix_partition.rs) shows every job has exactly one aligned leader and jobs in that group occupy strictly ordered slots, even if expert IDs are interleaved. This models the two scans mathematically. The [ISA-specific proofs](isa_bounds.rs) additionally model RDNA3 replication, both MFMA variants, both DPAS subgroup widths and adaptive CUDA tiles. The executable harness checks all 2,560 live coordinates and exercises partial and full grid sizes. [Existing signed dot proofs](gpu_bounds.rs) bound the intermediate integers. Run [the Verus commands](README.md) with `--no-cheating --compile`, then run the produced binary. The proofs do not verify GPU machine code, the vendor compiler, floating-point functions or the complete numerical equivalence of the engines.
