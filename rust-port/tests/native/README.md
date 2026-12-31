# Differential testing against the native CPU backend

The [adapter](oracle.cpp) runs as a separate executable. Cargo never compiles or links it. It passes fixture tensors to the native CPU backend, requests one thread, decodes a single batch at position zero and writes the resulting residuals and expert selections. The [Rust tests](../reference.rs) require identical residual bits and identical expert IDs in slot order when the executable is configured. With `MOENET_CPU_ORACLE` unset, the synthetic tests run their Rust checks alone.

## Windows x64

Start a fresh PowerShell process in the repository root with the pinned commit available locally, Visual Studio 2022 C++ tools, and Rust 1.97.1 installed. Adjust `$vs` for other editions. The developer shell and environment variables apply only to this process. The commands extract four unmodified source files from the mixed-vendor experiment at `50d270e`. To reproduce the earlier timing runs, repeat the steps in a fresh process with `$rev` set to `daa8a065c8ad5a220f021c83075f011b225b18af`. The CPU implementation, tensor and GGUF headers match across these two pins. The backend API header differs, so compile each pin with its own headers.

```powershell
$ErrorActionPreference = 'Stop'
$rev = '50d270ec45b25e01216de6d4a13b82fd837dc066'
$id = 'rust-port-cpu-oracle-' + $rev.Substring(0,7) + '-' + [guid]::NewGuid().ToString('N')
$out = (New-Item -ItemType Directory -Path ".cache/$id").FullName
$logs = (New-Item -ItemType Directory -Path "results/local/$id").FullName
$zip = Join-Path $out 'src.zip'
git archive --format=zip --output=$zip $rev runtime/backend/cpu/moenet_cpu.cpp runtime/backend/tensors.hpp runtime/backend/moenet_backend.h runtime/backend/host/gguf.hpp
if ($LASTEXITCODE) { throw 'git archive failed' }
Expand-Archive -LiteralPath $zip -DestinationPath $out
Copy-Item -LiteralPath rust-port/tests/native/oracle.cpp -Destination $out
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Push-Location $out
try {
    cl.exe /std:c++17 /utf-8 /EHsc /fp:precise /openmp /O2 /Fe:oracle.exe oracle.cpp runtime/backend/cpu/moenet_cpu.cpp *> (Join-Path $logs 'build.txt')
    if ($LASTEXITCODE) { throw "MSVC failed, see $logs/build.txt" }
} finally {
    Pop-Location
}
$env:MOENET_CPU_ORACLE = Join-Path $out 'oracle.exe'
$env:MOENET_TEST_DIR = (New-Item -ItemType Directory -Path (Join-Path $logs 'fixtures')).FullName
$env:CARGO_TARGET_DIR = Join-Path $out 'target'
Get-FileHash -Algorithm SHA256 -LiteralPath $env:MOENET_CPU_ORACLE | Select-Object Hash
cargo +1.97.1 test --locked --release --manifest-path rust-port/Cargo.toml --test reference -- --nocapture
if ($LASTEXITCODE) { throw 'Reference tests failed' }
```

Check the printed mismatch and slot counts for both Nano and Flash, each using the baseline and decoded FP4 paths. The synthetic cases use reduced widths with three streams, sparse attention, recurrent mixing, dense and routed layers, and 10 selections among 512 experts. The decoded FP4 path is CPU emulation. These comparisons cover numerical results on the chosen compiler and fixtures. They establish no GPU, network, model-quality or performance guarantees.

If the local Nano MXFP4 tail GGUF is available, run the ignored test in the same shell. Adjust the fixture path as needed.

```powershell
$env:MOENET_NANO_TAIL = (Resolve-Path '.cache/trials13/tail-fixture/nano-tail-mxfp4.gguf').Path
Get-FileHash -Algorithm SHA256 -LiteralPath $env:MOENET_NANO_TAIL | Select-Object Hash
cargo +1.97.1 test --locked --release --manifest-path rust-port/Cargo.toml --test reference -- nano_tail --exact --ignored --nocapture
if ($LASTEXITCODE) { throw 'Nano tail test failed' }
```

Keep the model, build products and raw fixtures local. Each build creates a unique directory under `.cache/` and stores the build log and fixture files under `results/local/`. For a comparison across builds, record both source revisions, the adapter version, compiler versions, flags and fixture hashes.

## Optional single-row timing

After configuring the three paths above, run the same ignored test with timing enabled. Choose a quiet CPU and record the processor and concurrent load. Use the release build and retain the full sample sequence.

```powershell
$env:MOENET_BENCH_TAIL = '1'
try {
    cargo +1.97.1 test --locked --release --manifest-path rust-port/Cargo.toml --test reference -- nano_tail --exact --ignored --nocapture
    if ($LASTEXITCODE) { throw 'Nano tail timing failed' }
} finally {
    $env:MOENET_BENCH_TAIL = $null
}
```

The test compares single-row, position-zero decodes of Nano blocks 38 and 39 using the same residual input and loaded weights. Each implementation warms up twice and reports nine samples in execution order. Reset and bitwise comparison take place outside each measured decode. The native adapter reuses input and output buffers and times only `mnb_segment_decode` with `std::chrono::steady_clock`. The Rust timer includes allocations performed by `Segment::decode`. Both paths check every repeat against a saved result.

Native samples appear on stderr in **nanoseconds**. Divide by 1,000,000 to compare with Rust **milliseconds**. Timing preserves the binary output and the cross-implementation equality check. Synthetic fixtures ignore this switch. The samples exclude GGUF loading, readout and token sampling, so use them only to compare this two-block CPU workload.

## Check the active Nano source too

Keep the first executable as `MOENET_CPU_ORACLE`. In a separate shell repeat the build section through `Pop-Location` with `$rev = 'b29265ecdd7b9a0e8cfca670478910af71622c87'`. Set `MOENET_NANO_BASELINE` in the original shell to this second executable's absolute path. Run the same tests again. The older CPU API has no Flash router or expert observer. The adapter rejects Flash with this revision and returns residuals only. The tests compare every Nano residual against both adapters. When timing with both configured, the first native line is the experiment and the second is the active checkout.

## Full Nano blocks and llama.cpp

Continue in the first shell with the `50d270e` archive, `MOENET_CPU_ORACLE` and `MOENET_TEST_DIR` set. [nano_blocks.cpp](nano_blocks.cpp) uses the same archived CPU backend. [llama_oracle.cpp](llama_oracle.cpp) needs a matching existing Windows fork build. The commands read its b13735 headers, import libraries and runtime DLLs without rebuilding the engine. All new binaries stay in `$out`.

```powershell
$headers = (Resolve-Path '.cache/llama.cpp-b13735').Path
$libs = (Resolve-Path '.cache/wan-build').Path
$engine = (Resolve-Path '.cache/wan-engine').Path
Copy-Item -LiteralPath 'rust-port/tests/native/nano_blocks.cpp','rust-port/tests/native/llama_oracle.cpp' -Destination $out
Push-Location $out
try {
    cl.exe /std:c++17 /utf-8 /EHsc /fp:precise /openmp /O2 /Fe:nano_blocks.exe nano_blocks.cpp runtime/backend/cpu/moenet_cpu.cpp *> (Join-Path $logs 'blocks-build.txt')
    if ($LASTEXITCODE) { throw "See $logs/blocks-build.txt" }
    cl.exe /std:c++17 /utf-8 /EHsc /fp:precise /MD /O2 "/I$headers\include" "/I$headers\ggml\include" /Fe:llama_oracle.exe llama_oracle.cpp "$libs\src\Release\llama.lib" "$libs\ggml\src\Release\ggml.lib" "$libs\ggml\src\Release\ggml-base.lib" *> (Join-Path $logs 'llama-build.txt')
    if ($LASTEXITCODE) { throw "See $logs/llama-build.txt" }
} finally {
    Pop-Location
}
$env:PATH = $engine + ';' + $env:PATH
$env:MOENET_BLOCK_ORACLE = Join-Path $out 'nano_blocks.exe'
$env:MOENET_VOCAB_ORACLE = Join-Path $out 'llama_oracle.exe'
```

Adjust the model paths below. Verify the single-file [Nano MXFP4 target](../../../runtime/wan/gpu-model.mjs) and [Flash first-shard header](../../../runtime/wan/flash-model.mjs) against their pins. The [tokenizer test](../tokenizer.rs) turns the pinned `.gguf.meta` prefix into a temporary vocabulary-only GGUF under `MOENET_TEST_DIR`.

```powershell
$models = 'D:\models'
$env:MOENET_NANO_MX = (Resolve-Path "$models\NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf").Path
$env:MOENET_TOKENIZER_NANO = $env:MOENET_NANO_MX
$env:MOENET_TOKENIZER_FLASH = (Resolve-Path "$models\NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf.meta").Path
$env:MOENET_NANO_TAIL = (Resolve-Path '.cache/trials13/tail-fixture/nano-tail-mxfp4.gguf').Path
cargo +1.97.1 test --locked --release --all-features --manifest-path rust-port/Cargo.toml -- --include-ignored --skip compare_layers --test-threads=1 --nocapture
if ($LASTEXITCODE) { throw 'Native comparison failed' }
```

For a focused run, replace the arguments after `Cargo.toml` with `--test tokenizer -- --ignored --nocapture` or `--lib -- all_native_nano_blocks --ignored --nocapture`. The [block test](../../src/checkpoint_tests.rs) provides embedded rows and compares residual bits after every block plus the ordered expert IDs. The C++ adapter loads one block at a time. Rust keeps the non-expert tensors resident and reads selected pairs with one item of lookahead. Full vocabulary logits require a separate [checkpoint comparison](../checkpoints.ps1).

* `nano_blocks.exe INPUT OUTPUT MODEL.gguf [IDS] [THREADS]` reads a `u32` row count (1–16) then `f32[rows][3072][3]`. Output is headerless `f32[40][rows][3072][3]`. The optional IDs file holds 28 records, each a `u32` block number followed by `u32[rows][10]` in ascending expert-ID order per row.
* `llama_oracle.exe vocab MODEL INPUT OUTPUT` uses vocabulary-only loading. Each file starts with a `u32` request count. Each request contains `u32` flags for adding and parsing special tokens followed by length-prefixed UTF-8 bytes. Each reply contains length-prefixed `u32` IDs then two length-prefixed byte strings, rendering special tokens first and hiding them second. All lengths count elements and use `u32`.
* `llama_oracle.exe logits MODEL CSV_IDS OUTPUT CPU_DLL [THREADS]` loads `$engine\moenet-cpu.dll` before backend initialization. It decodes one supplied Nano ID at a time, writing 262,144 headerless `f32` logits per ID. Both threaded adapters default to one thread. All binary fields are little-endian.
* `llama_oracle.exe flash-logits PART1 PART2 PART3 CSV_IDS OUTPUT CPU_DLL [THREADS]` supplies the three exact paths to `llama_model_load_from_splits` and checks Flash dimensions. The [runner](../checkpoints.ps1) sets `MOENET_DEMAND_MMAP=1` for the Flash baseline to suppress whole-model prefetch. Both graph modes honor `MOENET_PROFILE_TRACE`.

## Optional layer comparison

The CPU adapter can record one graph position for a private test. Captures contain activations and may include model data. Use a fresh directory in `results/local/`, allow at least 2 GiB free and keep these files private. Do not time a captured run. The callback reads contiguous binary32 and i32 outputs up to 2 MiB per tensor. Each CSV entry gives the byte offset, element count, name, op, dtype, four dimensions and two input names. The corresponding binary file has no header.

```powershell
$dir = (New-Item -ItemType Directory ("results/local/graph-" + [guid]::NewGuid().ToString('N'))).FullName
$env:MOENET_GRAPH_MODEL = $env:MOENET_NANO_MX
$env:MOENET_NANO_GRAPH = "$dir/first"
$env:MOENET_NANO_GRAPH_NEXT = "$dir/second"
try {
    $env:MOENET_TRACE_PASSES = '1'
    foreach ($pos in 0,1) {
        $env:MOENET_ORACLE_CAPTURE = @($env:MOENET_NANO_GRAPH,$env:MOENET_NANO_GRAPH_NEXT)[$pos]
        $env:MOENET_ORACLE_POSITION = "$pos"
        & $env:MOENET_VOCAB_ORACLE logits $env:MOENET_GRAPH_MODEL '1,21424' "$dir/$pos.f32" "$engine/moenet-cpu.dll" 8
        if ($LASTEXITCODE) { throw 'Graph capture failed' }
    }
} finally {
    $env:MOENET_TRACE_PASSES = $env:MOENET_ORACLE_CAPTURE = $env:MOENET_ORACLE_POSITION = $null
}
cargo +1.97.1 test --locked --release --all-features --manifest-path rust-port/Cargo.toml --lib -- compare_layers --ignored --nocapture
```

Without capture, `MOENET_TRACE_PASSES` requests one to sixteen passes per process. Each begins at position zero with cleared sequence state. See [the CPU benchmark](../../RESIDENCY.md) for the paired runner.

## Synthetic and tail adapter format

Use trusted test files on a little-endian host. Inputs are packed without padding. Counts and tags are `u32`, residuals are `f32` and selected expert IDs are `i32`.

* `oracle.exe INPUT OUTPUT` reads the Flash and decoded-FP4 flags (each 0 or 1), then the layer count. Each layer contains the block number, mixer (1 attention, 2 recurrent), FFN (0 absent, 1 dense, 2 routed), tensor count and tensors. Each tensor has a byte count and UTF-8 block-relative name, then dtype (0 F32, 1 F16, 8 Q8_0, 30 BF16, 39 MXFP4), dimensions `k, n, m`, byte count and raw payload. After all layers come the row count and `rows × 3 × 32` residual values. The headerless output contains the same number of residuals, then IDs by routed block, row and slot.
* `oracle.exe INPUT OUTPUT NANO_TAIL_GGUF` uses the native GGUF loader for blocks 38 and 39. Input contains the row count followed by `rows × 3 × 3072` residual values. These blocks have no routed experts. The output ends at the final block residuals. The separate Rust readout check has no native comparator in this mode.

Both modes accept 1–16 rows and configure capacity 32 and maximum rollback 7. The native adapter exercises one forward pass by default. Timed tail runs require exactly one row. The Rust tests check replay, rollback and helper execution separately.
