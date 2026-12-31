# Checking CUDA draft graphs against GGML

Use [draft-wide.mjs](draft-wide.mjs) with Node 22 or later. The script uses
only Node built-ins. It generates plans and validates saved outputs offline.
The GPU runs use an opt-in CUDA worker built with the `qualification` feature.
Keep the unredacted plans, binaries, logs and captures in private
`results/local/` directories.

## Fixtures

Both suites replay synthetic hidden states and use a 4,096-slot cache.
The regular suite is the four-round fixture from [draft-check.mjs](draft-check.mjs).
The wide suite cycles those same eleven rows into two longer commits.

| Suite | Confirmed rows | Proposals per round | Graph calls | Nano captures | Flash captures |
| --- | --- | --- | ---: | ---: | ---: |
| `--regular` | 2, 1, 6, 2 | 7, 1, 3, 2 | 17 | 421 | 404 |
| default | 8, 16 | 1, 1 | 4 | 98 | 94 |

For the wide suite, the first proposal is rolled back before the second
commit. Eight rows still use MMVQ for routed projections on the RTX 5090.
Sixteen select few-row MMQ except for Nano's 768-wide expert up projection,
which uses native W4A4. A wrong activation in the commit FFN can leave the
later proposal unchanged because attention wrote its KV state earlier.
That is why the checks require intermediate captures as well as final hashes.

## Replaying on Rust

Start with an existing [direct CUDA draft plan](DRAFT.md) for the same
machine and MTP checkpoint. Set `$template` to its file name and `$worker`
to the qualification worker. Use a fresh directory for every run. Set
`$suite = @('--regular')` to check the shorter commits or use the empty
array below for the wide checks. Repeat for Flash with its own plan.

```powershell
$script = 'rust-port/tests/native/draft-wide.mjs'
$family = 'nano'
$suite = @()
$dir = (New-Item -ItemType Directory -Path 'results/local/nano-wide-001').FullName
$trace = (New-Item -ItemType Directory -Path (Join-Path $dir 'captures')).FullName
$plan = Join-Path $dir 'plan.json'
$result = Join-Path $dir 'result.json'
node $script @suite prepare $family $template $plan
if ($LASTEXITCODE) { throw 'Fixture preparation failed' }
nvidia-smi --query-gpu=name,driver_version,memory.free,utilization.gpu --format=csv
```

Check the card and system load before proceeding. Leave resident workers
running unless the operator has agreed to interrupt them. On an available
RTX 5090, run the following in the same session.

```powershell
$oldTrace = $env:MOENET_DRAFT_TRACE
try {
    $env:MOENET_DRAFT_TRACE = $trace
    & $worker draft $plan $result 2> (Join-Path $dir 'worker.log')
    if ($LASTEXITCODE) { throw 'GPU draft failed' }
} finally {
    $env:MOENET_DRAFT_TRACE = $oldTrace
}
node $script @suite check $family $result $trace
if ($LASTEXITCODE) { throw 'GGML parity failed' }
```

Preparation verifies the complete checkpoint SHA-256. The checker compares
tokens, rounded gaps, committed positions and raw output digests. For each
round the digest covers little-endian token, best logit, runner-up triples
followed by the normalized FP32 states of all proposals. Timings are excluded.
Every dispatch capture must match, including full pending logits. For softmax
the checker compares all live causal entries in row/head order. It excludes
padding and extracts only the selected 10 IDs from GGML's 512-wide argsort.
[Wide references](draft-wide.json) record one digest per captured tensor.
[Regular references](draft-regular.json) hash the ordered JSON object of
labelled tensor digests per graph call and also record softmax separately.

## Reproducing the reference

[ggml-trace.cpp](ggml-trace.cpp) is a test-only Windows adapter for b13735.
Use the include directories and import libraries of the exact pinned
coordinator, as described in the source header. Put its matching DLLs beside
the executable. The adapter accepts the MTP GGUF, CPU DLL, CUDA DLL, width
(3072 for Nano or 5632 for Flash) and an optional absolute CUDA runtime
directory. By default it loads the runtime from the bin directory below
`CUDA_PATH`. Use absolute paths and an empty private working directory.

Generate binary stdin with `node $script @suite input $family $inputFile`.
Redirect this file directly into the adapter and its stdout to a new binary
file. Preserve binary data during redirection. Keep stderr separate. Compare
the output byte for byte with the same decode on an uninstrumented coordinator
before interpreting a trace. Evaluation callbacks can change kernel fusion.
Check the returned binary and the directory containing `index.tsv` and
`data.bin` with `node $script @suite oracle $family $outputFile $traceDir`.

These references were captured on an RTX 5090, SM120, CUDA driver API 13.3,
runtime 12.9, using GGML built with CUDA 12.9.41 for SM120a and MSVC
19.44.35207.1. The traced and untraced outputs matched. GPU utilization
before capture was 3–4% and observed CPU load was 97.8–100%. These traces
measure arithmetic agreement only. They do not qualify latency, throughput,
long-context quality or another device.

| Binary | SHA-256 |
| --- | --- |
| GGML CUDA DLL | `ebb792f93ad9d2156398f1d12f0cb0c98fbf02bfa51d7acb85b68b1ebbdb7770` |
| Uninstrumented test adapter | `6ea372c1186a14ced424afd42d322e165da89ed0a42ed507248c1bb0287baac8` |
| Original trace adapter with fixed 12.9 runtime lookup | `3ca980d6ac522aa3fd1aa0b210984ad65d7b9cb6994b66e55e0b74be4401edfc` |
| Rebuilt trace adapter with configurable runtime lookup | `926e42119e963e1c847259f2e57e5dec0f1c074c796bb4f63e3e3ac3b13a1973` |

The configurable loader was compiled and linked after capture. The saved
reference outputs came from the original trace adapter.
