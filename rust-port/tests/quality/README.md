# Nano free-generation checks

Run from the repository root on Windows x86-64 with Node 22+, Rust 1.97.1, and cached locked Cargo dependencies. Use a fresh isolated directory under `.cache` for each build. The checked target is the full 40-block Nano MXFP4 checkpoint. No draft, GPU, llama.cpp, network service, retrieval or generated-code execution is involved.

```powershell
$build = '.cache/nano-free-answers'
$results = (New-Item -ItemType Directory -Path 'results/local/nano-free-answers').FullName
pwsh -NoProfile -File rust-port/tests/quality/build.ps1 -Out $build
if ($LASTEXITCODE) { throw 'Answer build failed' }
node rust-port/tests/quality/run.mjs "$build/answers.exe" $nanoMxfp4 $results 8
if ($LASTEXITCODE) { throw 'Answer evaluation failed' }
node rust-port/tests/quality/review.mjs $results --exact
if ($LASTEXITCODE) { throw 'Answer replay differs or capture is incomplete' }
```

The launcher verifies the public GGUF's size and SHA-256. Keep the file immutable throughout the test. The reference crate uses mapped weights, streamed experts, GGML CPU products, SIMD, a worker pool, overlap and 512 MiB of advisory page hints. Its 16 GiB budget covers the streamed working tensors and persistent mixer state. Leave ample extra physical memory for file-backed pages and scratch.

The user prompts follow the single-user low-effort format in `tools/compliant-handover.mjs`. The Rust tokenizer adds BOS exactly once. The test additionally supplies an empty `[THINK][/THINK]` pair immediately after `[/INST]` to request final answers within a bounded output budget. The pair supplies no answer text. An initial pilot without it exhausted 170 generated tokens on the first problem without closing that block. That pilot is excluded from the six fixed evaluations. The answer runner rejects unexpected control IDs and records cap stops separately from EOG. Keep raw logs private.

All six cases use independent reset state and greedy decoding. Answers are captured in fixed order, with the exact input and generated token IDs, a stop flag, host load and timing in each result file. Review each response against [the criteria](RUBRIC.md) and disclose omissions or surface-format failures. The report writer checks case identity and transcript structure and renders the captured text verbatim. It does not judge semantic quality. This short-prompt exercise does not evaluate long-context behavior, accelerator equivalence or speculative acceptance.

The optional `--exact` flag fails on divergence from the [reviewed CPU run](RESULTS.md). The SHA-256 input is the UTF-8 encoding of `JSON.stringify([prompt,input,ids,answer,done])` per case, including BOS and any EOG token. A matching digest covers tokens and decoding only. Logits and intermediate state require separate comparisons. Changed answers need fresh grading. Each review writes a new `transcripts.md` and refuses to replace an existing report.

## Normal chat with 2,048 generated tokens per question

See the [normal-chat results](LONG.md) for the visible-answer review.

Use the same build and a fresh results folder. This opt-in mode asks the same six questions with the normal low-effort template ending at `[/INST]`. Scheduling, packing and base rates run first. The model can use any part of its 2,048-token allowance before producing the visible answer. Generation still stops at EOG. This is an answer-quality run with a larger cap. It does not force 2,048 output tokens or exercise the model's entire context.

```powershell
$long = (New-Item -ItemType Directory -Path 'results/local/nano-long-answers').FullName
node rust-port/tests/quality/run.mjs "$build/answers.exe" $nanoMxfp4 $long 8 --long "$long/pause-cpu"
if ($LASTEXITCODE) { throw 'Long answer evaluation failed' }
node rust-port/tests/quality/review.mjs $long
if ($LASTEXITCODE) { throw 'Long answer review failed' }
```

The optional final path is a pause signal. While that file exists the launcher waits between complete answers and retains the mapped target. The Rust capture returns only tokens after a complete reasoning block. An incomplete or unrecognized block produces an empty answer for review. The total generated count includes all generated tokens. Only the retained final answer contributes to the word count. Each case is saved separately. Grade the visible answers with the same [rubric](RUBRIC.md), keeping the two runs separate because both the prompt template and allowance changed.
