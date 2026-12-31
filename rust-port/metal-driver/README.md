# Experimental resident expert pairs on Apple Metal

This standalone crate reads the same little-endian fixtures as [cuda_experts](../examples/cuda_experts.rs). It runs both projections and the intervening activation on a unified Apple GPU. It returns unweighted binary32 products in the original job order. It has no Cargo dependencies, CPU fallback, router, worker protocol, checkpoint loader or full-model path.

**Validation status.** On a Windows host, five tests cover file shape, tail parsing, dispatch validation, permutation and padding. Rust 1.97.1 checked the host code for both Darwin targets. Neither the macOS link nor the shader compiler, device execution, parity, performance or model quality has been validated here. Treat these kernels as experimental until the physical checks below pass.

## Reproduce on a Mac

Use an Apple Silicon Mac with Xcode's command line tools, Rust 1.97.1 and sufficient free unified memory. From the repository root, choose fresh local build and results directories. The executable compiles its embedded [shader](src/expert.metal) on the selected device at startup.

```sh
set -eu
id="metal-$(uuidgen)"
export CARGO_TARGET_DIR="$PWD/.cache/$id"
logs="$PWD/results/local/$id"
mkdir -p "$logs"
manifest=rust-port/metal-driver/Cargo.toml
git rev-parse HEAD > "$logs/revision.txt"
git status --short -- rust-port/metal-driver runtime/backend >> "$logs/revision.txt"
shasum -a 256 rust-port/metal-driver/src/{*.rs,*.metal} >> "$logs/revision.txt"
sw_vers > "$logs/platform.txt"
xcrun --sdk macosx --show-sdk-version >> "$logs/platform.txt"
rustc +1.97.1 -vV >> "$logs/platform.txt"
cargo +1.97.1 test --offline --locked --manifest-path "$manifest"
cargo +1.97.1 build --release --offline --locked --manifest-path "$manifest"
exe="$CARGO_TARGET_DIR/release/moenet-metal-experts"
"$exe" --help
```

Use existing fixtures or generate them on the CUDA comparison host. In this example `$rust` is the Rust `cuda_experts` example built with `--features cuda`, and `$fork` is the separate executable from the [unchanged CUDA oracle instructions](../tests/native/CUDA.md). Both examples use the same fixture. Keep the binary products private under `results/local/`.

```powershell
& $rust fixture nano 8 10 12 "$logs/nano.bin" mxfp4
& $fork nano matrix 8 10 12 20 "$logs/nano.bin" "$logs/expected.f32" 0 mxfp4
Get-FileHash "$logs/nano.bin", "$logs/expected.f32"
```

On the Mac, place both files under `$logs` and verify their digests against the original. Check CPU and GPU load, thermal status and available memory before measurement. Leave resident workers alone.

```sh
shasum -a 256 "$logs/nano.bin" "$logs/expected.f32"
for mode in direct matrix; do
    "$exe" nano "$mode" 8 10 12 20 "$logs/nano.bin" "$logs/$mode.f32" 0 mxfp4 \
        > "$logs/$mode.csv" 2> "$logs/$mode.log"
done
cmp "$logs/direct.f32" "$logs/matrix.f32"
cmp "$logs/expected.f32" "$logs/matrix.f32"
```

```text
moenet-metal-experts nano|flash matrix|direct ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [0 [mxfp4|q8_0|f16]]
```

- Rows range from 1 to 16, jobs per row from 1 to 10, expert count from `USED` to 512 and warm repetitions from 1 to 100000. Device 0 selects the first unified Apple7-or-later GPU. The default weight type is MXFP4. Output paths must be new.
- The input contains `EXPERTS` tightly packed GGUF up/down matrix pairs, then `[ROWS,K]` finite binary32 inputs and `[ROWS,USED]` u32 IDs. IDs must be distinct within each row. Output is `[ROWS,USED,K]` little-endian binary32. Nano uses `K=768, N=4096` and Flash uses `K=1536, N=7168`. The pair occupies `2*K*N/32` blocks of 17, 34 or 64 bytes respectively.
- Repeat for both families and all three formats. Cover 1, 2, 3, 4, 5, 8, 15 and 16 rows, including low reuse and rotated IDs with a partially filled last group. Stop on a changed byte, device error or guard failure. Verify a fresh run with Metal API and Shader Validation enabled separately from timing. A within-device match establishes only agreement between these two variants.
- For timing, alternate direct and grouped process order with new output files. Record device, OS, SDK, compiler, local changes, shape, input digest, load and thermal state. Report first and warm distributions separately. `load_ns` includes device setup, shader compilation, buffer allocation and bank file reads. Parsing the tail and grouping precede the timer. `first_ns` and `warm_ns` include latent copy, encoding, dispatch, synchronization, guards, finite checks and output copy. Replay comparisons and file writes are outside those timers. The CUDA oracle groups on each call and excludes bank file reads from load. Compare these Metal timings only against like-for-like boundaries on the same Mac.

## Design and precision limits

The [Rust host](src/metal.rs) calls Metal through the system Objective-C runtime. Tracked shared buffers persist across calls. The bank must fit in one allocation. Admission enforces the device's maximum buffer length and treats the [recommended working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) as a conservative cap. This does not guarantee free physical memory. Every launch checks command completion, guards on both ends of each buffer, finite products and raw replay bytes.

Apple lists M4 as Apple9 and M5 as Apple10 in the [Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf). Both use the SIMD path here. Each pipeline must report [32 lanes](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth) and permit groups of 128 threads. The driver disables fast math, selecting [safe arithmetic and precise library functions](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode).

- `direct` assigns a single job per group. `matrix` groups by expert, using width 1, 2 or 4 according to maximum reuse. Tail groups repeat the last valid source and suppress padding writes. Weights stay in GGUF order. This path uses register reuse and SIMD broadcasts. There are no Metal 4 tensor operations or M5-specific acceleration claims.
- MXFP4 and Q8_0 pack each distinct latent row once, with another GPU pack after activation. Signed codes are widened to binary32 for four-element dots. Integer products and all block partial sums fit exactly in 19 magnitude bits. Each block contributes one ordered binary32 FMA after multiplying the scales. MXFP4 exponent 0 or 1 fails closed because the corresponding scale is a binary32 subnormal.
- FP16 weights use integer bit conversion including binary16 subnormals. Each lane performs a strided FP32 FMA chain, followed by XOR reductions at offsets 1, 2, 4, 8, 16. All paths use the CUDA reference's clamped squared tanh activation with its short polynomial for small inputs. Metal's larger-input exponential and reciprocal can differ from NVIDIA's approximate instructions. Binary32 subnormal behavior and division also require hardware checks. An exact integer sum alone cannot establish cross-vendor parity.

### Fork history applied

Review the native implementation at `69345d18391bcd6898f3f4522d4e97df56bccff1` with `git show 69345d1:runtime/backend/metal/simd.metal`, `git show 69345d1:runtime/backend/metal/engine_metal.mm` and `git show 69345d1:docs/macos-worker.md`. Commit `d3e9e53` reports that staging codes through threadgroup memory for matrix operations was costly on M4 and M5 Max. It motivated register broadcasts here. Commit `6dd3e6f` removed a four-row tensor shape the SDK rejected. The four-job variant here uses ordinary SIMD instructions. Commit `43314ff` motivated buffer guards and short-row cases. Commit `4b4c706` measured paths per row count after loading. This crate exposes explicit variants so that tuning can follow hardware parity checks. The native worker's historical measurements do not qualify this independent implementation.
