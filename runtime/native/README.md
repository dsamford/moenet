# Nano expert workers

Each worker pins a single GPU for its lifetime. The native targets compile the same inference code with CUDA or HIP. The Windows DirectCompute backend uses D3D11 and the same pipe protocol. Each target runs the 768 → 4096 expansion, tanh-clamped squared ReLU and 4096 → 768 contraction. These FP32 workers accept already unpacked weights. Routing, contribution weighting, shared experts and the wider model belong to the caller.

## Windows

From the project root use Visual Studio 2022 with C++ and the Windows SDK, CMake 3.24 or newer, and Node.js 22 for the smoke test. The CUDA build additionally requires the CUDA toolkit and its Visual Studio build customizations. The DirectCompute build needs no vendor SDK.

```powershell
& .\runtime\native\build.ps1
& .\runtime\native\build\nano-cuda.exe --list
node runtime/d3d11/smoke.mjs 0 runtime/native/build/nano-cuda.exe

& .\runtime\d3d11\build.ps1
& .\runtime\d3d11\build\nano-d3d11.exe --list
node runtime/d3d11/smoke.mjs 0
```

Select the desired adapter from each backend's own list. Device numbering can differ, and virtual display adapters can duplicate the same physical GPU. The CUDA build targets visible hardware by default. For a different deployment architecture, pass the toolkit-supported architecture number to `build.ps1 -CudaArchitectures`.

## Linux

Use a compatible locally installed toolkit. The following builds can run in separate environments. An AMD-only worker needs no CUDA install. CMake can also build both targets in one build directory when both toolchains are available.

```sh
# AMD ROCm
cmake -S runtime/native -B runtime/native/build -DCMAKE_BUILD_TYPE=Release \
  -DMOENET_CUDA=OFF -DMOENET_HIP=ON
cmake --build runtime/native/build --target nano-hip
runtime/native/build/nano-hip --list
node runtime/d3d11/smoke.mjs 0 runtime/native/build/nano-hip

# NVIDIA CUDA
cmake -S runtime/native -B runtime/native/build -DCMAKE_BUILD_TYPE=Release \
  -DMOENET_CUDA=ON -DMOENET_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build runtime/native/build --target nano-cuda
runtime/native/build/nano-cuda --list
node runtime/d3d11/smoke.mjs 0 runtime/native/build/nano-cuda
```

For cross-compilation specify `-DCMAKE_HIP_ARCHITECTURES=gfx942` or another architecture matching the actual AMD target, or replace `native` with the NVIDIA architecture number. Re-run both builds and the smoke test on the target host before accepting a device. The HIP path needs real AMD verification.

## Local pipe

`--list` prints a JSON array with index, numeric vendorId, name, dedicatedBytes and sharedBytes. CUDA and HIP also report pciBusId. Their sharedBytes value of zero indicates no host memory advertised for placement.

`--adapter INDEX` serves little-endian binary frames on stdin and stdout. Each process holds 1–16 experts, 24 MiB of GPU weight data per expert. All matrix rows are contiguous.

| Direction | Frame |
|---|---|
| Host → worker, once | uint32 expert count, followed per slot by float32 W1[4096,768] and W2[768,4096] |
| Worker → host | uint32 value 1 once all weights are loaded |
| Host → worker, repeat | uint32 zero-based slot, float32 input[768] |
| Worker → host | float64 elapsed GPU milliseconds, float32 output[768] |

Close stdin at a frame boundary for normal shutdown. Incomplete frames, invalid slots and runtime errors terminate the process with nonzero status and a diagnostic on stderr. Discard outstanding work on process failure. Only a trusted local coordinator should write this pipe.

GPU elapsed time spans both dispatches, excluding input upload, output readback and framing. DirectCompute returns zero for unavailable or disjoint timestamps. Do not qualify an untimed run. Measure caller wall time separately, including initial model load and warm-up. The smoke test checks dense and saturation fixtures against a CPU reference, with an absolute tolerance of 5e−5. It validates only the expert operator. Full-model quality and a mixed request require separate tests.
