# Calibration pilot for Moenet

Use the Rust runner to compare the same model across hardware, then compare models at a fixed operating point. The runner, fixture expansion, tokenizer audit, service client, report matching, scoring and tests use Rust. Programming languages in candidate submissions vary. The runner never executes candidate code or sends it to a third party.

[Study design and cost definitions](outcome-benchmark.md) · [Research comparison](outcome-research.md) · [Reviewer training](outcome-calibration.md) · [Service](../SERVICE.md) · [Controller](../controller/README.md)

## What runs

The public v2 pilot contains 130 scored episodes in 70 problem groups, 210 generation calls and 12 optional length controls. There are 65 law, 64 science and one general case. The 65 development and 65 validation episodes have separate ID lists. Use these public cases for calibration. Keep future evaluation cases private and split by problem group. Never present pilot scores as evidence against contamination.

The ten programming problems cover five languages. Each language occurs in both folds and both subject areas. Use the supplied independent vectors and inspect submitted tests in an isolated environment. Keep the ten additional UX exercises as interactive browser tasks with real screenshots.

| Candidate language | Development | Validation |
| --- | --- | --- |
| Rust 2021 | Telescope capacity | Withdrawn exhibits |
| Python 3.12 | Contract upgrade | Streaming peak detection |
| Go 1.23 | Review minutes | Rainfall aggregation |
| Java 21 | Observatory policy | Intake reference matching |
| JavaScript ES2022 | Hearing calendar | Sounding import |

Compare language slices descriptively. Two different tasks per language cannot isolate a language effect. The larger plans rotate languages across five task families and balance the input and output profiles within each language. A panel of 840 assigns 24 coding tasks to each language. Ten panels assign 240 each. These are private authoring plans. Only the pilot ships with actual questions and keys.

## Build and check

Start at the repository root. Record the full commit, local diff, platform, GPU and driver. Keep builds and measurements in fresh, private directories. The examples use PowerShell on Windows. Use the corresponding binary without the .exe suffix on Unix.

```powershell
git rev-parse HEAD
git status --short
cargo +1.97.1 test --locked --manifest-path rust-port/pilot/Cargo.toml --target-dir .cache/pilot-build
cargo +1.97.1 build --release --locked --manifest-path rust-port/pilot/Cargo.toml --target-dir .cache/pilot-build
$pilot = '.cache/pilot-build/release/moenet-pilot.exe'
& $pilot inventory
& $pilot plan pilot
& $pilot plan condensed
& $pilot plan comprehensive
$run = 'results/local/nano-local-cold-01'
& $pilot init $run
& $pilot status $run
```

To check all 222 request shapes on Windows, set `MOENET_PILOT_VOCAB` to a local Nano GGUF or the first Flash GGUF shard containing the full vocabulary. Set `MOENET_PILOT_FAMILY` to `flash` for the latter. The default is `nano`. Both calibrated tokenizers are checked against the frozen counts. With the Windows Intel build prerequisites available, run the following. The tests require no GPU time. They use the service parser, a fixed provisional assistant reply on multi-turn prompts and a synthetic 256,000-token answer sink. This establishes transport and accounting behavior. Live inference and model quality require a separate run.

Distributed Flash requires per-turn `remotePrompt` evidence in the captured calls. The runner checks the number of workers, frame and tile sizes, negotiated windows, formats and exact attention. It copies only those public settings and block ranges. A change in placement, link format or kernel policy during a paired run needs a separate result. See [Flash qualification](../FLASH-LINKS.md).

```powershell
cargo +1.97.1 test --locked --release --manifest-path rust-port/device/Cargo.toml --target-dir .cache/pilot-audit --features intel --bin moenet-gpu -- --ignored pilot_requests --nocapture
```

## Match the hardware and route

Use one new run directory for each condition and replicate. Agree on card availability with the operator. Build the coordinator and workers from the same pinned source. Follow the [Windows guide](../../docs/windows-build.md) and the Rust device instructions for the selected backend. Keep resident workers intact until the operator schedules a change.

* For local Nano or Flash, use `moenet-gpu serve CONFIG.json`. For distributed Nano, use `moenet-net session --state DIR --plan SESSION.json` on the coordinator with approved workers. Put the runner on the coordinator. A session is pinned on the first dispatch. A restart requires a fresh replicate.
* A full-window plan can use `capacity` 1048576, empty initial `tokens`, `max_output` 256000 and `body_mib` 16. Check memory for every stage, draft and cache. The benchmark reserves at most 1,000,000 tokens including the request, chat template, prior visible history and complete generation allowance. Thinking and end tokens consume the generation allowance. A smaller server is usable for an explicitly labeled subset. Never clip requests to make them fit.
* In `condition.json` keep the generated `runId`. Set `sourceRevision` to the full engine commit and `patchDigest` to `clean` or the 64-character SHA-256 of the saved patch. Fill `system` with a blind label, `policyId` with the frozen configuration, `family` with nano or flash, `model` with the advertised name, and `remoteCount` with the number of remote stages. Supply a positive whole-route `routeUsdPerHour`. Default `timeoutMs` is 48 hours per turn, including counting and generation.
* Record GPU models, memory, backend, compiler, drivers, CPU load, weights, quantization, layer split and draft under `hardware`. Under `conditions` record attention mode, batch sizes, cache and warmup policy, link format, bandwidth, measured latency, loss, concurrency and any emulation. Keep private host identifiers out of shared reports.
* Start with local cold and warm runs. Repeat with one and two approved workers where feasible. Compare LAN and WAN, native and shaped links, float32 and int8, then draft strategies. Change one factor per comparison. Log actual attention mode because link format can change it. Counterbalance order across replicates. Preserve the same order within a paired comparison. Keep development and validation IDs separate.

## Dispatch and recover

```powershell
$env:MOENET_RUST_URL = 'http://127.0.0.1:8600'
& $pilot check $run
& $pilot run $run 570695c2a49491b9
& $pilot run $run 72d953cadfc4dcaa
& $pilot run $run development --limit 2
& $pilot status $run
& $pilot run $run development
```

Set the actual numeric loopback address. `check` verifies the native service and counts each first turn without entering the generation queue. Supply a single ID to check a subset. The first two dispatches above are a small factual question and a five-turn forecast. Batch runs skip saved attempts. Count and completion use identical bytes, greedy decoding and low reasoning effort. Each later turn includes the actual visible answer history. Inspect status after each batch. Unknown bills and pending attempts stop dispatch.

Freeze grading criteria, judge snapshot, target service levels, pricing and repair policy before validation. Then run `& $pilot run $run validation`. The main run reserves up to 1,063,168 generated tokens across its calls. A cap is a ceiling. Report actual generation and truncation separately.

| Example ID | Fold | Nano first input | Final allowance |
| --- | --- | ---: | ---: |
| 3063fc5725823e60 | Development | 252 | 4,096 |
| 53a660ed8a4b3c79 | Development | 242 | 8,192 |
| 376aa784fe1c0efb | Development | 37,738 | 65,536 |
| efc32790953b50eb | Validation | 141,477 | 128,000 |
| ce2b09db37105539 | Validation | 247,904 | 256,000 |
| 63c0bfc785e71f92 | Validation | 990,932 | 2,048 |

The longest reference answer encodes to 181,308 Nano tokens with BOS. For an output-length experiment use a separate replicate. Run the six parent registers and their 12 controls by ID from `plan.json` in counterbalanced order. Each trio matches first-turn input length and cap, while requesting every twentieth, every fourth or every record. Use `lengths DIR` for common-record accuracy, duplicate and unexpected IDs, quarter-by-quarter position, spend and realized lengths. Controls stay outside the scored basket.

Each attempt stores its intent, verified visible replies, counts, timing and result. Keep the keys and private captures off the inference path. Do not edit intake while dispatching. After an interruption, verify the original writer and engine have stopped before clearing a stale `dispatch.lock`. Use `collect DIR ID` only for a saved result that did not reach intake. It never replays a call. Preserve an incomplete attempt without a result for investigation and start a new replicate. Reconcile errors or timeouts against the route ledger before filling missing `serviceUsd`. Retain spent work on failures.

At the end of a distributed session, use `join DIR REPORT.json` and optionally `join DIR REPORT.json controls` with the matching report under `enrolment-2/reports`. Save the JSON output privately. Verify the engine session, answer sequence, prompt, cached and generated counts, finish reason and timings. Report gaps and missing workers. At eight workers only the newest 218 answers survive. Keep controls, warmups and repeats separate from the 210-call run.

## Validate the cost of finished work

1. In `study.json` set `judgeModel` to a fixed frontier multimodal snapshot, `hourlyUsd` to the loaded labor rate and keep `rubric` at `handoff-v1`. Grade with the corresponding `keys/ID.json`. Direct-answer cases use the deterministic key. For every completed reviewed case record a boolean and concrete evidence for each check in order, plus `observedBlocker` and evidence for any blocker. Count words and verify the requested deliverable separately.
2. Test candidate software only in an isolated evaluation environment. Record real compiler or browser observations. For UX capture `desktop.png` at 1440 pixels wide, `mobile.png` at 390, `recovery.png` and `success.png` in `images/ID/`. Follow the case-specific states. Supply keyboard, focus and persistence evidence separately.
3. Run `judge DIR ID` to write a blind structured request in `requests/ID.json`. It includes the submission, references, observations, anchors and required images. Send only approved material through the authorized judge channel and copy the structured verdict into `frontier`. The reviewer scores each dimension and gives a separate holistic opinion about design, readability or maintainability. Keep the source model, price and other verdicts hidden. The runner makes no external judge calls.
4. Record independent `humanA` and `humanB` verdicts. Resolve disagreements on functional status, blockers, ratings or uncertainty with an independent `adjudicated` verdict. Confirm every axis has an integer score from 0 to 4 and a reason. A usable submission with any score below 3 still needs work. Holistic appeal cannot override a blocker.
5. Independently record the recipient's actual `handoff.accepted`, active `reviewSeconds`, `repairSeconds`, additional production `extraUsd` and `finalAccepted` for every assignment, including failures. Exclude benchmark-only grading costs. The native service estimate is whole-route price times elapsed hours. Reconcile additional production charges from the billing ledger. At $15/hour, a hypothetical 7.4-minute edit costs $1.85. Use measured seconds for scoring.
6. Run `analyze DIR` once the 130 rows are complete. Read `analysis.json` for functional, ready, premium and recipient-accepted prices, human agreement, false accepts, language and output-cap slices, and assisted cost at half, base and double wages. The primary price averages spend per ready outcome across the seven domains. Failures retain their cost. Zero yield in any domain or unsupported coverage withholds the full basket price. The 2,000-draw cluster bootstrap compares judge and recipient pricing on the same work. Report validation results separately and investigate price reversals before using judge labels alone.

## Lab handoff

> Pin the same tested rust-fast revision on every participating machine. Have the local agent own the condition matrix and one dispatch per replicate. Have lab agents confirm availability and report exact binaries, cards, memory, link, draft, attention mode and hourly route price. Run the Rust pilot tests and tokenizer audit, then preflight and smoke-test on an approved route. Complete development, freeze the rubric, then run validation and a separate length trial. Reconcile the native session reports and costs. Return anonymized coverage, failures, actual token lengths, quality-adjusted prices and untested combinations. Keep keys, raw captures and machine details private.
