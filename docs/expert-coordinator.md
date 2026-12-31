# Coordinator expert totals

This experiment is off by default. It needs a matching native recorder that advertises support for explicit stream boundaries. Older workers still run inference and supply their ordinary timing reports. A profile written by an older worker gives no whole-model totals. Test the recorder's write-failure handling before using the experiment in a live session.

## Enable it locally

Use a private directory on each participating machine. Keep ordinary run reports enabled. The coordinator records its own local segments when profiling is on. Each remote operator explicitly opts in to sending counts to the coordinator.

Windows coordinator, in the PowerShell window that starts the existing server

```powershell
$env:MOENET_EXPERT_PROFILE = Join-Path $env:LOCALAPPDATA 'moenet\expert-profiles'
```

Linux worker, in the shell that starts the existing worker

```sh
export MOENET_EXPERT_PROFILE="$HOME/.local/state/moenet/expert-profiles"
export MOENET_EXPERT_SHARE=1
```

The same environment variables work on either OS. Leave `MOENET_EXPERT_SHARE` unset for local analysis only. When supported by the native writer, `MOENET_EXPERT_TIMING=0` and `MOENET_EXPERT_PAIRS=0` disable timing and pair capture independently. Expert overlap is a separate switch. The ordinary launch, placement and inference commands stay the same.

Intel counting requires a SYCL worker and library with the #41 observer. It reports expert choices without GPU timing events. For counts alone, set both `MOENET_EXPERT_TIMING=0` and `MOENET_EXPERT_PAIRS=0` and leave `MOENET_EXPERT_OVERLAP` unset. A request for concurrent expert execution on SYCL fails explicitly. The reader reports missing timings and pairs as unavailable. Do not compare them as zero time or zero co-activation.

After the run, on the coordinator

```sh
moenet experts
moenet experts --state DIR --json
moenet experts DIR/reports/run-TIMESTAMP-ID.json
```

On Windows use `.\moenet.cmd` and on Linux use `./moenet`. The optional file is an ordinary coordinator run report. The CLI reads its private companion under `reports/experts/` with the same filename. With no file argument, it checks the newest report, including when that run has no counts. It never substitutes an older run.

## Interpret the numbers

The model view covers 28 Nano or 36 Flash routed blocks. The MTP draft model and shared experts are excluded. Each evaluated row contributes ten selections per routed block. Kept counts exclude rejected proposals. Pending rows may still be rolled back. Rejected row totals subtract kept and pending from evaluated. Per-expert differences can include pending work. Summing across layers gives block rows, not generated token counts.

Only unique owners count. A local helper's work appears in its owner's logical block. Missing or duplicated blocks, dropped batches, pending rows, incomplete streams, inconsistent phases and interrupted requests prevent a complete result. A missing counter is unknown.

For a Flash run with `fillContextFromPrefix`, the coordinator knows the exact prompt length before the first batch. A profiled worker offering `expertPrompt: 1` receives that count once on its enrolled connection before the Flash handshake, even if both neighbours use direct links. This one-way message carries no prompt content and needs no extra round trip. Ordinary requests with an unknown tokenized length may report `inference` instead of separate prefill and verification. For a fixed benchmark only, set `MOENET_EXPERT_PROMPT_TOKENS` to the known token count on participating machines. Remove that hint before changing prompts.

## Data boundaries and recorder contract

- The private native file contains process history. Only the specifically numbered stream is read for a request. Lifetime totals are never substituted. The launcher requests `MNB_EXPERT_FRAMES=1` and accepts `MOENET_GPU_EXPERT_FRAMES 1` before or after `MOENET_GPU_EXPERT_OPTIONS`. The memory announcement closes the capability list. The native process must number explicit starts from one. Unmarked warm-up work must never consume a stream number.
- Local `EXS1` records are 16 bytes. After the tag are three little-endian uint32 values. Kind 1 carries the prompt length, kind 2 carries the final evaluated position, and the reserved word is zero. Zero in the value field means unknown. These records have no reply. For a negotiated successful report, the coordinator sends the final position with a versioned report request. Legacy requests and interrupted runs keep the original request. The launcher does not use the last speculative batch width as evidence of commitment.
- The upload uses the existing authenticated worker-to-coordinator report exchange. The optional field contains only the local stream number, completeness, native block, phase, evaluated, kept and undecided row counts and two vectors of 512 nonnegative integers. It omits original files, prompts, token IDs, pairs, per-row choices, run IDs, model digests, paths and clocks. The coordinator validates counts and layer assignments and strips the field before broadcasting the common report. The private companion remains on the coordinator. Expert usage can reveal workload information even in aggregate. Share it only with a trusted coordinator.
- Collection occurs after inference, with a bounded wait for an atomic snapshot. A missing or invalid profile, a legacy peer or a failed supplement write must leave ordinary reporting and the inference result intact. Counts describe worker observations and cannot prove honest computation.
