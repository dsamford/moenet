# Direct CUDA experts before Ampere

The Tesla P40 is [SM61](https://developer.nvidia.com/cuda/gpus/legacy). The Turing Quadro RTX 6000 is [SM75](https://developer.nvidia.com/cuda/gpus), distinct from the RTX 6000 Ada. The driver reads compute capability and free memory from the selected CUDA device. Card names are diagnostic only.

[Image selection](src/image.rs) loads a direct-only PTX 8.0 module targeting SM61 on SM61/62/70/72/75. MXFP4 and Q8_0 use native signed DP4A, FP16 uses widened FP32 FMAs. SM80+ retains the original module including grouped kernels. The [PTX ISA](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html) requires SM61 for DP4A and SM80 for the signed integer `m16n8k32` MMA used here. `Kernel::Auto` picks direct on older devices. Explicit grouped requests fail there. `Cuda::capability()` and `Cuda::kernel()` report the hardware and resolved request. An unsupported device, failed module load or CUDA execution error propagates to the caller.

## Segment worker

The [segment worker](../DEVICE.md) has its own image for these GPUs, also PTX for SM61. It contains packed products that share each weight read between up to eight rows, or eight jobs of one expert ([kernels](../device/dot_cuda.rs)). They use `dp4a` and no shuffles. Index search reads each key once for eight rows.

Before Volta all 32 lanes of a warp must reach a shuffle, vote or barrier together. Otherwise the result is undefined. The build therefore [checks the finished PTX](../device/convergence.rs) of every kernel in this image. The worker refuses to start a kernel on SM6x that the check could not prove. Today that is only `ggml_project`, which belongs to the GGML qualification.

Qualification builds run this image on a newer card with `MOENET_CUDA_AS=61`. That tests the results and the generated code for the newer card. It says nothing about the speed of an older card, or about the warp rule, which newer cards don't have.

The packages contain this image in binary form for SM61, assembled by `ptxas` of CUDA 12.9, because CUDA 13 no longer supports Pascal. `MOENET_PTXAS_SM61` names that program for a build. Without it, or if the driver rejects the binary, the driver compiles the PTX when a worker starts. The line `cuda_image` says which one runs.

## A Tesla P40

One Tesla P40 (24 GB, driver 580, 140 W) ran parts 1 to 3 of [the first session](../package/first-session-nvidia.sh) with commit `4fdcf964`, whose kernels the driver compiled from PTX. All known answers were right. Blocks 1 to 4 of Nano stayed within the limits against the CPU. Seven routed layers and paged experts gave the same bytes as an RTX 4090 that ran the same image. Milliseconds per product:

| Product | Rows | General | Packed or shared |
|---|---|---|---|
| Dense 3072x6144 | 512 | 106.6 | 4.49 |
| Expert up 768x4096 | 512 | 114.0 | 9.12 |
| Expert down 4096x768 | 512 | 116.8 | 9.43 |
| Router 3072x512 | 2 | 0.060 | 0.191 |
| | 4 | 0.118 | 0.194 |
| | 8 | 0.189 | 0.122 |
| | 16 | 0.334 | 0.201 |
| | 512 | 10.6 | 3.52 |

The SM61 binary and the measured choice for the router came after this run and have not run on a P40 yet.

## Offline evidence

On Windows x86-64, revision `b29265ec` plus this local Rust port, Rust 1.97.1 and CUDA 12.9.41 assembled the selected SM61 and SM75 images. Disassembly showed `IDP.4A.S8.S8` in both expert projections and the separate INT8 probe, with no MMA. The grouped image retained IMMA on SM80 and SM120 using CUDA 12.9.41 and 13.2.51 respectively. That was the direct module of this crate. **Neither it nor a Quadro RTX 6000 was run.** The worker's own image did run on a P40, see above.

Run `pwsh -NoProfile -File rust-port/cuda-driver/check-legacy.ps1` from the repository root. Use `-ToolDir` to point at a CUDA 12.9 `bin` directory. Only the host compiler, assembler and disassembler run. The script records revision, source hashes, compiler and disassembly under `results/local/`.

## Native qualification

For Pascal use [NVIDIA branch 580 and CUDA 12.9 for offline assembly](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). Inference uses [driver PTX JIT](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#just-in-time-compilation) and needs no installed toolkit. Keep the Rust worker on x86-64 Windows or Linux. Check the CUDA ordinal, idle state, cooling, driver and free VRAM first. Set the intended ordinal below. Capture raw logs privately in `results/local/`.

```powershell
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) ".cache/legacy-$([guid]::NewGuid())"
$env:MOENET_CUDA_DEVICE = '0'
$env:MOENET_CUDA_KERNEL = 'direct'
cargo +1.97.1 test --locked --release --manifest-path rust-port/cuda-driver/Cargo.toml native_int8_and_fp16 -- --ignored --nocapture
cargo +1.97.1 test --locked --release --all-features --manifest-path rust-port/Cargo.toml --lib cuda:: -- --ignored --skip tensor_fragments --test-threads=1 --nocapture
```

Follow with the [Nano and Flash traces](../CUDA.md) using the selected ordinal. Compare both model outputs to the fork and the three operator formats to a native CUDA 12 dot oracle on that card. Record CPU load and GPU contention separately. A CUDA-only pass leaves Vulkan, worker registration and deployment unqualified.

Moenet history `243212e`, `46b5048` and `e769899` motivated the split module, Pascal warp review and device queries independent of product naming. Pascal requires converged shuffles. Direct projections use uniform K and profile branches, with lane-specific stores after the shuffles. Packing uses complete 128-thread blocks for all admitted shapes. This is source review. The historical newer-card checks do not establish native Pascal behavior.
