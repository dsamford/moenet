# Native GPU command queues

See [native matrix acceleration](../MATRIX.md) for the device-specific implementations, matrix capability report and evidence requirements. HIP builds also require ROCm's `llvm-objdump`. Intel XMX compilation uses `-DMN_INTEL_XMX=1` together with the direct build flags. DG2 also requires `-DMN_INTEL_DPAS8=1` for XMX. Repeat the offline inspection below in both modes. Confirm signed DPAS in the `matrix_project` entry. The Apple matrix path requires a separately compiled, device-appropriate pipeline.

This crate owns the Rust queues for the Nano and Flash worker in [device](../device). The worker embeds its own generated kernels and selects a physical device at startup. No fork libraries or software GPU devices are used. NVIDIA dispatch lives in the device crate.

| Backend | Device selection and limits | Device code |
| --- | --- | --- |
| `hip` | HIP 7 or Linux HIP 6 with a matching [AMD target](../amd_targets.rs). | ROCm Clang produces one HSA code object per target. HIP loads the exact matching image from the worker. |
| `intel` | Intel GPU OpenCL ICD with a listed [PCI ID](../NATIVE-PREFILL.md), native signed packed 4×8 dot, half conversions, SIMD16 and strict FP32. | The ICD compiles OpenCL C 3.0. Verify the compiled subgroup width of every kernel. |
| `metal` | Apple Silicon, unified memory, Apple9 family or newer with 32-wide execution. Target hosts include M4 and M5 Max. | Metal compiles the generated MSL with fast math disabled. Buffers use shared storage with checked guards. |

## Building

Run these commands from the repository root on the respective hosts. Use an isolated Cargo target directory. HIP requires the ROCm LLVM tools and device libraries in the selected SDK.

```sh
# Linux with ROCm 7
export ROCM_PATH=/opt/rocm
MOENET_HIP_TARGET=gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1100,gfx1200,gfx1201 cargo build --release --locked --manifest-path rust-port/device/Cargo.toml --features hip,intel --target-dir .cache/worker-multi
MOENET_HIP_TARGET=gfx950 cargo build --release --locked --manifest-path rust-port/device/Cargo.toml --features hip,intel --target-dir .cache/worker-gfx950

# Linux or Windows with an Intel GPU
cargo build --release --locked --manifest-path rust-port/device/Cargo.toml --features intel --target-dir .cache/worker-intel

# Apple Silicon with the macOS SDK
cargo build --release --locked --manifest-path rust-port/device/Cargo.toml --features metal --target-dir .cache/worker-metal

# Host contract checks, no GPU required
cargo test --locked --manifest-path rust-port/accelerator/Cargo.toml --target-dir .cache/accelerator-tests
```

## Queue and kernel contract

A device owns its buffers and queue. Only trusted worker programs, valid offsets and kernel-specific launch shapes belong on this interface. Host transfer sizes and offsets are bytes. Each launch supplies a one-dimensional group count, a positive multiple of 32 threads through the compiled limit, and three arguments in order.

1. A writable arena.
2. A read-only weight bank. An unused bank argument may reference the arena.
3. A fresh snapshot of 32 unsigned 32-bit parameter words. Word 31 is reserved for the HIP workgroup width.

The AMD compiler can introduce hidden OpenCL parameters if an entry uses `get_local_size`. The host supplies the width in the snapshot so the [build helper](../device/amd.rs) can require a 144-byte argument segment and the correct wave size on every entry. The current AMD workgroup limit is 256 threads.

HIP and Intel OpenCL pass the 128-byte record by value at launch. Both skip the clear of a newly reserved weight bank. Its handle becomes readable only after a successful contiguous upload. Metal uses [setBytes](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbytes(_:length:index:)) and sends a command buffer after 64 launches, at `flush` and at a mark. Launches run in order, except a pair from `launch_beside`. Reads and writes complete earlier work. Call `finish` before consuming results or closing a queue. A native error invalidates the queue.

## Pauses on Intel GPUs

Arc cards lower their clock in pauses between batches, for example while a worker waits for another computer. `MOENET_GPU_KEEP_AWAKE=10` runs a tiny kernel on its own queue every 10 ms, until 0.9 seconds after the last batch. It is off by default because it needs power. The results stay the same, byte for byte.

Batches of 4 rows through whole Flash layers, median time and average power of the card:

| Card, routed layers | no pause | 200 ms pause | with `=50` | with `=10` |
|---|---|---|---|---|
| Arc Pro B70, 4 | 6.8 ms | 12.7 ms, 17 W | 9.2 ms, 31 W | 7.0 ms, 87 W |
| Arc Pro B60, 2 | 4.9 ms | 8.3 ms, 15 W | 8.0 ms, 23 W | 5.2 ms, 49 W |
| Arc Pro B50, 2 | 5.4 ms | 8.0 ms, 10 W | 6.9 ms, 18 W | 5.6 ms, 42 W |

## Apple GPUs

The GPU shares its memory with macOS. `free_bytes` is the smaller of Metal's recommended limit less what the process has allocated, and what macOS can free at once less a reserve of 1/16 of the memory, at least 4 GiB. 2 GiB of that reserve are the ones that every caller leaves free. The device name for plans is `metal:0`.

macOS lowers the GPU's clock in every short pause. Between batches the driver keeps one small kernel running for up to 0.9 seconds, except on battery, in Low Power Mode and when the Mac is hot. `MOENET_GPU_KEEP_AWAKE=0` turns this off, `1` allows it on battery too. It uses a few more watts.

A failed command buffer ends the session with Metal's reason. The driver first waits for the buffers that it already sent, also when it is closed. macOS itself ends commands that run too long.

The rules for batches, marks, memory and pauses are in `src/apple_*.rs`, and their tests run on every system. The kernels have not run on a Mac yet. With `--features driver-tests`, the driver's own tests also accept older and virtual Apple GPUs, such as GitHub's.

`tests/apple_driver.rs` compares random mixes of launches, pairs, marks and transfers with a model of memory. On Linux it runs with the emulated Metal in [tests/apple](../tests/apple), and `tests/apple/driver.sh` repeats it with every setting. On a Mac, run in this folder:

- `cargo test --release --test apple_driver`: the same comparison on the real GPU. It includes two queues that share a buffer, and transfers next to memory that the GPU writes.
- `cargo test --release --test apple_driver -- --ignored --nocapture measure_pairs`: whether `launch_beside` saves time.
- `cargo test --release --test apple_driver -- --ignored --nocapture measure_calls`: the cost of `free_bytes`, and of small and large command buffers.
- `cargo test --release --test apple_driver -- --ignored --nocapture measure_pauses`, once as it is and once with `MOENET_GPU_KEEP_AWAKE=0`: what the small kernel saves after a pause. Run `sudo powermetrics --samplers gpu_power` beside it for the power.
- `cargo test --release --test apple_driver -- --ignored --nocapture runs_too_long`: whether macOS ends a launch that runs for minutes. The screen may stand still.

## Direct peer copies

`try_peer_copy` accepts byte offsets in initialized buffers. It returns `Ok(false)` for unsupported pairs before submitting a payload copy. A failed submission invalidates both queues. Call `flush` to submit queued work without waiting, and `finish` when the host requires completion.

* HIP checks whether the destination can read the source and enables that directed mapping before submitting `hipMemcpyPeerAsync`. [HIP stream events](https://rocm.docs.amd.com/projects/HIP/en/develop/doxygen/html/group___stream.html) order previous producer work and subsequent source reuse. The events use system-scope release. The mapping belongs to the primary context and can be shared by other queues.
* Intel keeps separate OpenCL contexts. Both devices must expose PCI identities, [external memory imports](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html) and distinct device memory. The optional Level Zero loader must find the same PCI devices on one driver with [peer access](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/PROG.html) and a copy queue. Each directed link reserves one 4 MiB GPU allocation per endpoint. Each local OpenCL queue imports its own buffer by DMA-BUF on Linux or an opaque NT handle on Windows. OpenCL receives a duplicate of the [Level Zero export](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/api/apis/mem.html).
* The Intel path includes two local GPU copies per chunk. The host waits for the producer queue, the prior destination release when reusing its allocation, and the synchronous Level Zero peer copy. Destination consumption is queued asynchronously. No model bytes pass through a host buffer on this path. Qualify actual extension availability, link traffic and cost on every card pair before enabling it in production.

After confirming both cards are available, point `MOENET_TEST_GPU_DIR` at the trusted device build's Cargo `out` directory containing `hip-gfx*.hsaco` or `intel.cl`. Set `MOENET_TEST_GPU_0` and `MOENET_TEST_GPU_1` to the worker ordinals if they differ from 0 and 1. Select the matching hardware test below. Both directions must support native peer copies. The test checks unaligned bytes, guard regions, multiple chunks, source reuse and closing a producer with a pending transfer.

```sh
cargo test --release --locked --manifest-path rust-port/accelerator/Cargo.toml --target-dir .cache/peer-test --test peer_hardware hip_peer -- --ignored --exact --nocapture
cargo test --release --locked --manifest-path rust-port/accelerator/Cargo.toml --target-dir .cache/peer-test --test peer_hardware intel_peer -- --ignored --exact --nocapture
```

## Qualification

Compile checks cover the Rust host and the code generated for the selected target. Inspect AMD metadata and disassembly with `llvm-readelf --notes` and `llvm-objdump -d`. For Intel, run `ocloc compile -file intel.cl -device 0xe211 -options "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"` on the generated source, repeat for `0xe212` and `0xe223`, and inspect the output with `ocloc disasm`. Confirm SIMD16 and the expected signed packed dot instructions. The Intel checks use the [Khronos extension definitions](https://github.com/KhronosGroup/OpenCL-Headers/blob/main/CL/cl_ext.h).

Physical qualification still requires a run on each target. Compare against the unchanged fork with identical checkpoints, quantization, tokens, context, device placement and expert routing. Record first mismatches by tensor and bit pattern, including transcendental operations. Report latency and throughput separately from accuracy, together with the device, driver, compiler, load and memory pressure. Cross-compilation alone establishes neither output parity nor speed.
