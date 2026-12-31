# Native CUDA expert differential oracle

[The test executable](cuda_experts.cu) compiles the unchanged `runtime/backend/cuda/moenet_cuda.cu` from `b29265ecdd7b9a0e8cfca670478910af71622c87` directly into the adapter. The public ABI exposes complete segments and individual projections. To obtain unweighted per-slot expert products, this test uses the segment's internal product interface after uploading only the two routed tensors. The Rust application neither loads this program nor links CUDA C++.

The benchmark compares a resident group of expert jobs on one GPU. It uses the fork's [grouping and routed projections](../../../runtime/backend/cuda/moenet_cuda.cu#L594) with predetermined expert IDs and binary32 latent inputs. The up projection applies `max(0, 16 * tanhf(x / 16))²` before the down projection. Each expert is a local matrix index. Output slots retain the input job order even when grouping reorders the computation. The test omits gate projection, router selection, shared experts, weighted reduction, the rest of the block, remote transfers and model startup. A match here only establishes agreement for this operator, path, device, compiler and fixture.

Both projections use the selected [GGUF weight type](../../../runtime/backend/tensors.hpp#L50). The fork [dispatches the kernels](../../../runtime/backend/cuda/moenet_cuda.cu#L409) according to the uploaded tensor type.

- `mxfp4` and `q8_0` use [signed INT8 products](../../../runtime/backend/cuda/linear.cuh#L219). The fork [quantizes](../../../runtime/backend/cuda/linear.cuh#L80) the latent and the activated hidden values in groups of 32, retaining a binary32 scale per group. Each block contributes an integer dot product multiplied by the rounded product of its weight and activation scales, accumulated by binary32 FMA in block order. The path selector chooses matrix, dot or scalar instructions.
- `f16` uses [float_kernel<8>](../../../runtime/backend/cuda/linear.cuh#L283) for every path selector. The selector still configures the device. Each lane loads binary16 weights and uses binary32 FMA on columns `lane + 32*i`. Warp sums use [XOR offsets](../../../runtime/backend/cuda/linear.cuh#L63) 1, 2, 4, 8, 16 in order. Activations and output remain binary32 throughout. This measures FP16 weight storage with FP32 arithmetic.

## Build on Windows

Use the [Windows build guide](../../../docs/windows-build.md) to prepare the CUDA 13.2 toolkit and confirm the x64 compiler. The following example starts in an ordinary PowerShell 7 process at the tested checkout root. It writes compiler products under a fresh `.cache` directory. The environment changes end with the shell.

```powershell
$ErrorActionPreference = 'Stop'
git rev-parse HEAD
git diff --exit-code -- runtime/backend
if ($LASTEXITCODE) { throw 'Record the backend patch before comparing' }
git diff --cached --exit-code -- runtime/backend
if ($LASTEXITCODE) { throw 'Record the staged backend patch before comparing' }
$id = 'expert-oracle-' + [guid]::NewGuid().ToString('N')
$out = (New-Item -ItemType Directory -Path ".cache/$id").FullName
$logs = (New-Item -ItemType Directory -Path "results/local/$id").FullName
$src = (Resolve-Path 'rust-port/tests/native/cuda_experts.cu').Path
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$env:CUDA_PATH = (Resolve-Path '.cache/cuda-13.2.0').Path
$env:TEMP = (New-Item -ItemType Directory -Path "$out/tmp").FullName
$env:TMP = $env:TEMP
Push-Location $out
try {
    & "$env:CUDA_PATH\bin\nvcc.exe" -std=c++17 -O3 --threads 2 --prec-div=true --prec-sqrt=true --ftz=false -cudart static -gencode 'arch=compute_120a,code=sm_120a' -Xcompiler '/EHsc,/O2,/MT' -use-local-env $src -o cuda_experts.exe *> "$logs/build.log"
    if ($LASTEXITCODE) { throw 'CUDA oracle build failed' }
    & "$env:CUDA_PATH\bin\cuobjdump.exe" -lelf .\cuda_experts.exe
    if ($LASTEXITCODE) { throw 'Cannot inspect CUDA code objects' }
} finally {
    Pop-Location
}
Get-FileHash "$out/cuda_experts.exe"
nvidia-smi --query-gpu=index,name,driver_version,memory.free,utilization.gpu --format=csv
```

Check the `sm_120a` code object, device, current load and available VRAM before running. Do not interrupt a resident worker.

## Fixture and command

```text
cuda_experts.exe nano|flash matrix|dot|baseline rows used experts warm_runs fixture.bin output.f32 [device [mxfp4|q8_0|f16]]
```

The file is little endian, has no header and contains these three sections in order.

1. One pair per local expert, in local ID order. Each pair contains raw GGUF up weights with `F` rows of `L` values, then raw down weights with `L` rows of `F` values. In MXFP4 each 32 values occupy 17 bytes. In Q8_0 each block contains a binary16 scale followed by 32 signed bytes. F16 uses one binary16 value per weight. All rows are tightly packed.
2. A finite binary32 latent of shape `[rows, L]`. One latent per input token, shared among its jobs.
3. Unsigned 32-bit local IDs of shape `[rows, used]`. Every ID must be less than `experts`. IDs must be distinct within each token.

| Family | L | F | MXFP4 pair bytes | Q8_0 pair bytes | F16 pair bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 768 | 4096 | 3,342,336 | 6,684,672 | 12,582,912 |
| Flash | 1536 | 7168 | 11,698,176 | 23,396,352 | 44,040,192 |

Use 1–16 rows, 1–10 jobs per row, `used` through 512 local experts and 1–100000 measured warm iterations. The defaults are zero-based device index 0 and `mxfp4`. To select Q8_0 or F16 on the first GPU append `0 q8_0` or `0 f16`. Only use distinct fixture and output paths under `results/local/`. Compare the complete `[rows, used, L]` binary32 output byte for byte within each format. Keep raw outputs private.

The program validates all warm replays against the first output before printing timings. Its CSV on stdout has `load_ns,ns` for device open, segment allocation, tensor upload and any repacking after reading the file, `first_ns,ns` for the first synchronous resident call, and `warm_ns,index,ns` for each subsequent call. Calls include input and ID transfers, grouping, any quantization, both grouped launches and output transfer through stream synchronization. Timers exclude comparisons and file I/O. Do not treat load as a checkpoint time. Use matched inputs and arithmetic, alternate process order, and report CPU and GPU load separately.
