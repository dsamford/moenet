# Qualifying native MTP

Use Node 22 or later. Build the Rust GPU worker for the target architecture.
Confirm that the device is idle before starting a run and leave resident
workers alone. Each run creates a new `results/local/<id>/` directory with
private plans, binary inputs, raw logs and timings. Inspect before sharing.

```powershell
node rust-port/tests/native/draft-check.mjs --self-test
node rust-port/tests/native/draft-check.mjs --id nano-draft --runner $worker --backend cuda --device 0 --family nano --checkpoint $nanoMtp
node rust-port/tests/native/draft-check.mjs --id flash-draft --runner $worker --backend hip --device 0 --family flash --checkpoint $flashMtp
```

* `--checkpoint` takes the standalone MTP GGUF for the chosen family. The
  worker authenticates the complete file before launching inference.
* `--backend` accepts `cuda`, `hip` or `intel`. The probe binds the product and
  available PCI address to the selected ordinal. `--direct-only` omits the
  matrix comparison and records the omission.
* `--budget-mib` defaults to 8192 for Nano and 16384 for Flash. The driver
  must report at least 2048 MiB more than the budget. On a device with no
  free-memory telemetry, use `--free-mib` with a current independent reading.
  Check HIP and Intel device activity externally. CUDA additionally checks
  the physical card in `nvidia-smi` before each trial. CUDA load must be at
  most 20 percent. The host CPU limit defaults to 20 percent. Use
  `--max-cpu-pct` up to 100 to gather diagnostic results under contention.
  The report marks the trial and run as contested if the starting CPU sample
  or mean CPU load exceeds 20 percent. `--wait` limits the wait for a quiet
  sample to 30 seconds by default.

The deterministic fixture supplies synthetic target states and 2, 1, 6 and 2
confirmed tokens across four rounds. The checker compares every token, gap,
state digest and committed position from `draft`, `draft-serve` and the
matrix path. It varies the first proposal depth from seven to one, checks
the common proposal, then requires exact equality of all later rounds.
Durations are recorded separately. These checks establish internal
consistency. They do not establish model quality or fork agreement.

## Two-device runs

Add `--helper HELPER.json --transfer peer` to a full draft check. Supply
the second device's probe values in a local JSON file, for example

```json
{"backend":"hip","index":1,"pci":"0000:04:00.0","product":"AMD Radeon AI PRO R9700","budget_mib":8192,"path":"matrix"}
```

Both cards need distinct canonical PCI addresses. Same-backend cards must
also use distinct ordinals. Select `direct`, `matrix` or `auto` for the
helper path. Omission inherits the owner's path. Use `--helper-free-mib`
for a second device without free-memory telemetry. The primary card must
fit the solo control. Check both cards for other workloads before starting.

The helper owns every odd expert in Nano block 40 or Flash block 52.
`peer` requires matching backends and rejects any staging. The default
`auto` permits host transfers, including between vendors. Both modes run
a second split with `staged` as a control. Requesting `staged` alone runs
that control once. Each split must match the single-card rounds bit for
bit, including state digests. The checker reconciles exchanged and saved
bytes with the actual commit and speculative tile sizes. Inspect each
trial's `exchange` in `summary.json` for the measured direct and staged
bytes. These counters alone cannot establish device overlap.

## CUDA Nano projection comparison

Build the adapter from the unchanged fork with `draft-reference.ps1`. Use an
architecture matching the device. The adapter requires Ampere or later.

```powershell
pwsh -NoProfile -File rust-port/tests/native/draft-reference.ps1 -CudaRoot $cuda -Out .cache/mtp-reference -Arch 120a
node rust-port/tests/native/draft-check.mjs --id nano-projections --runner $worker --backend cuda --family nano --checkpoint $nanoMtp --reference .cache/mtp-reference/draft-reference.exe --rows 1,16 --repeats 64 --reference-only
```

Omit `--reference-only` to run the four-round fixture first. Each requested
row count from 1 through 16 uses identical bytes for the two executables.
The checker requires exact binary32 normalized pairs, projected inputs and
all vocabulary logits, plus identical integer token IDs and gaps. The output
head receives an independent fixture, bypassing the attention and expert
block. Compare per-stage wall microseconds across runs. Process wall time
includes authentication, initialization and transfers. The adapter also
records CUDA event times.

## Full draft comparison and target acceptance

The standard check separately records the full GGML CUDA control in
`summary.json`. Add `--require-ggml` to fail on any difference from those
pinned proposals, gaps or hidden-state and score hashes. The 5090 reference
uses ordinary GGML projections. Expect this stricter gate to fail until
the remaining numerical differences have been resolved. A native Nano
projection match alone cannot certify the complete graph.

The verifier test supplies actual decisions from a synthetic target batch,
forces rejection after two matches, then compares against replaying exactly
the retained target rows. It also tests a commit with no proposals. The
caller owns target-model execution, cache rollback, end-of-generation
handling and generation limits. See the [protocol](../../PEER-DRAFT.md).
