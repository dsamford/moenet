# Calibration pilot for Moenet

> **Public calibration pilot.** Prompts, keys and checks are in this repository. Neither half is a held-out set, and a result never shows that a model or its settings are free of contamination. Every report repeats this.

Use the Rust runner to compare the same model across hardware, then compare models at a fixed operating point. The runner, fixture expansion, tokenizer audit, service client, report matching, scoring and tests use Rust. Programming languages in candidate submissions vary. It never sends candidate code to a third party, and executes it only in closed containers (see "Run the code of an answer").

[Study design and cost definitions](outcome-benchmark.md) · [Research comparison](outcome-research.md) · [Reviewer training](outcome-calibration.md) · [Service](../SERVICE.md) · [Controller](../controller/README.md)

## What runs

The public v4 pilot contains 130 scored episodes in 70 problem groups, 210 generation calls and 12 optional length controls. There are 65 law, 64 science and one general case. The 65 development and 65 validation episodes have separate ID lists. "Validation" means kept apart from development, not secret. Use these public cases for calibration. Keep future evaluation cases private and split by problem group.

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

To check all 222 request shapes on Windows, set `MOENET_PILOT_VOCAB` to a local Nano GGUF or the first Flash GGUF shard containing the full vocabulary. Set `MOENET_PILOT_FAMILY` to `flash` for the latter. The default is `nano`. Both calibrated tokenizers are checked against the frozen counts. With the Windows Intel build prerequisites available, run the following. The tests require no GPU time. They use the service parser, a fixed provisional assistant reply on multi-turn prompts and a synthetic answer of 800,672 tokens that fills the context. This establishes transport and accounting behavior. Live inference and model quality require a separate run.

Distributed Flash requires per-turn `remotePrompt` evidence in the captured calls. The runner checks the number of workers, frame and tile sizes, negotiated windows, formats and exact attention. It copies only those public settings and block ranges. A change in placement, link format or kernel policy during a paired run needs a separate result. See [Flash qualification](../FLASH-LINKS.md).

```powershell
cargo +1.97.1 test --locked --release --manifest-path rust-port/device/Cargo.toml --target-dir .cache/pilot-audit --features intel --bin moenet-gpu -- --ignored pilot_requests --nocapture
```

## Match the hardware and route

Use one new run directory for each condition and replicate. Agree on card availability with the operator. Build the coordinator and workers from the same pinned source. Follow the [Windows guide](../../docs/windows-build.md) and the Rust device instructions for the selected backend. Keep resident workers intact until the operator schedules a change.

* For local Nano or Flash, use `moenet-gpu serve CONFIG.json`. For linked runs, use `moenet-net session --state DIR --plan SESSION.json` on the coordinator with approved workers. Linked Flash requires a Flash-capable engine and controller on every site. Put the runner on the coordinator. A session is pinned on the first dispatch. A restart requires a fresh replicate.
* For uncached 4K, 16K and 128K performance checks, use [workload and replay](../tests/resident-lab/README.md) in separate sessions. The scored pilot keeps its original output policy.
* A full-window plan can use `capacity` 1048576, empty initial `tokens` and `body_mib` 16. Leave `max_output` out: the runner refuses a service that limits its answers. Check memory for every stage, draft and cache. A smaller server is usable for an explicitly labeled subset. Never clip requests to make them fit.
* In `condition.json` keep the generated `runId`. Set `sourceRevision` to the full engine commit and `patchDigest` to `clean` or the 64-character SHA-256 of the saved patch. Fill `system` with a blind label, `policyId` with the frozen configuration, `family` with nano or flash, `model` with the advertised name, and `remoteCount` with the number of remote stages. Supply a positive whole-route `routeUsdPerHour`. `timeoutMs` is null, so no deadline ends an answer. If the service dies, its closed connection ends the turn as an error. A service that hangs needs an operator. For unattended runs a number of milliseconds per turn can serve as an emergency stop, far above the longest expected answer. It is recorded as `timeout`, never as a full context, and `compare` refuses runs with different values.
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

Freeze grading criteria, judge snapshot, target service levels, pricing and repair policy before validation. Then run `& $pilot run $run validation`. Report actual generation and full contexts separately.

No case tests an output limit, so no request has one. Word counts in a prompt are instructions and belong to grading. An answer ends by itself or when it fills the context. Each call records `room`, the tokens that its prompt left.

* **Admission.** A case is sent if its first prompt and a fixed reserve of 8,192 tokens fit the context. A register also needs room for its known answer. The rule is the same for every engine. The reserve never limits an answer. Each result has `admission` with reserve, need and window. What does not fit is recorded as `unsupported`, and the run continues.
* **Full context.** An answer that reaches the end of the context has the status `context-full`. So does a case whose next turn no longer fits. What was received is kept and its cost counts. The case is not solved, and the run continues.
* **Loops.** The runner describes how a reply ended but never stops one.

| Context | Main cases that fit, of 130 | Controls, of 12 |
| ---: | ---: | ---: |
| 270,336 | 123 | 11 |
| 524,288 | 124 | 12 |
| 1,048,576 | 130 | 12 |

| Example ID | Fold | Nano first input |
| --- | --- | ---: |
| 3063fc5725823e60 | Development | 252 |
| 53a660ed8a4b3c79 | Development | 242 |
| 376aa784fe1c0efb | Development | 37,738 |
| efc32790953b50eb | Validation | 141,495 |
| ce2b09db37105539 | Validation | 247,904 |
| 63c0bfc785e71f92 | Validation | 991,014 |

The longest reference answer encodes to 181,308 Nano tokens with BOS. For an output-length experiment use a separate replicate. Run the six parent registers and their 12 controls by ID from `plan.json` in counterbalanced order. Each trio matches first-turn input length, while requesting every twentieth, every fourth or every record. Use `lengths DIR` for common-record accuracy, duplicate and unexpected IDs, quarter-by-quarter position, spend and realized lengths. Controls stay outside the scored basket.

Each attempt stores its intent, verified visible replies, counts, timing and result. The private `attempts/ID/turn-N.json` also keeps the returned `thinking` text of each accepted reply, or null if the service left it out. It never enters the study, a judge or AI packet, `join` or a report. Those get `finish`, the thinking token count and `thinkingText` (`kept`, `none` or `missing`). Every reply also gets `ending`, measured on the last 4,096 characters of the thinking or answer it ended in: `blockChars` is the size of the block that the end repeats, `repeats` how often, `repeatedChars` how far back, and `distinctPhrases` the share of different four-word phrases. Many repeats mean a loop. A low share without an exact block suggests one with small changes. `repetitive` marks both for a reader: a block that comes at least 8 times over 1,024 characters, or a share below 0.1. An ordered list can set it too. Keep the keys and private captures off the inference path. Do not edit intake while dispatching. After an interruption, verify the original writer and engine have stopped before clearing a stale `dispatch.lock`. Use `collect DIR ID` only for a saved result that did not reach intake. It never replays a call. Preserve an incomplete attempt without a result for investigation and start a new replicate. Reconcile errors or timeouts against the route ledger before filling missing `serviceUsd`. Retain spent work on failures.

At the end of a distributed session, use `join DIR REPORT.json` and optionally `join DIR REPORT.json controls` with the matching report under `enrolment-2/reports`. Save the JSON output privately. Verify the engine session, answer sequence, prompt, cached and generated counts, finish reason and timings. Report gaps and missing workers. At eight workers only the newest 218 answers survive. Keep controls, warmups and repeats separate from the 210-call run.

## Compare with other engines

Other engines answer the same cases through their OpenAI-style service on a numeric loopback address. The native service and its strict checks stay as they are. Give each engine its own run directory, set `sourceRevision` to the full commit of that engine, `remoteCount` to 0 and add an `engine` block to `condition.json`. Without the block a run is native. A native run may declare the same block with `kind` set to `moenet`, and should do so before a comparison.

```json
"engine": {
  "kind": "radiance", "version": "2.14.0", "base": "name of the original model",
  "weights": [{"file": "nano.rad", "bytes": 1, "sha256": "..."}],
  "settings": {"quantization": "", "context": 1048576, "kv": "", "attention": "", "cards": "", "cardCount": 2, "powerLimitW": 210},
  "drafter": "none", "reuse": "none", "reuseNote": null, "lookup": false, "pair": "A", "request": {}
},
"prices": {"own": {"usdPerHour": 1, "source": "", "date": ""}, "rental": {"usdPerHour": 1, "source": "", "date": ""}}
```

| `kind` | Checked before the run | Prompt check before every call |
| --- | --- | --- |
| `radiance` | Version, weights name, drafter, limits, no default thinking budget, effort map or control vector, no token limit, no prompt lookup | Token IDs from `/tokenize` |
| `basalt` | Version, owner, context | Text from `/apply-template` |
| `llama` | Build, weights name, context. For servers with the routes of llama.cpp | Text from `/apply-template` |
| `openai` | Model name. Declare `window` and `audit` | `audit` is `tokens`, `text` or `count` |

```powershell
& $pilot weights nano.rad
$env:MOENET_PILOT_VOCAB = 'C:\models\nano.gguf'
$env:MOENET_ENGINE_URL = 'http://127.0.0.1:8000'
& $pilot check $run
& $pilot run $run development
& $pilot compare $run $other
```

* The runner renders the chat template and counts tokens itself with the vocabulary of `MOENET_PILOT_VOCAB`. A different prompt, prompt count, limit, answer text, version or a restart ends the run without credit. With `audit` set to `count` only the number of prompt tokens is proven, not the text.
* Every call is greedy with neutral sampling values, low effort and no output limit. Radiance, Basalt and llama.cpp then use the rest of the context. Start them without a limit of their own: `check` refuses Radiance with `default_max_tokens` or `max_tokens_cap` and llama.cpp with `-n`. Another service gets the calculated rest as `max_tokens`. `request` adds engine-specific fields and cannot change these.
* `reuse` is `none`, `turns` (earlier turns of the same case) or `any`. The runner clears the cache where the engine offers it and refuses reused tokens that the condition does not allow. An engine that does not report them needs a `reuseNote` that says how reuse is turned off.
* `lookup` declares drafts copied from the prompt. Only Radiance shows it. `lookupVerified` is false for the others.
* Counts, times and drafts that an engine leaves out stay null. `recountedVisible` and `recountedReasoning` encode the returned text again and are not the generated count. Each call also stores the raw usage, finish reason, HTTP status, error text, wall time and its start and end in Unix milliseconds. The error text is the engine's own. Read it before sharing.
* `elapsedMs` covers the prompt check and the generation, without the runner's own counting or the cache reset.
* A reply that ends with `length` must fill the context. Engines may keep up to 16 tokens free. If it stops earlier, the engine has its own limit and the turn is an error.
* Radiance and Basalt show when they started, so a restart is noticed. The other kinds do not. Declare their start time in `started` and use a new directory after a restart.
* `compare` refuses different editions, prompts, prompt counts or timeouts. It names different context sizes and counts full contexts. It lists every case, measures only cases both runs completed, and gives direct answers on the common subset and with unsupported cases as unsolved. It names different base models, drafters or cache policies. Money is shown at the route price, own cost and rental price, each also at half and double.

## Direct keys

Edition and keys have separate versions. The edition binds the prompts, the grading material and the output rule, so runs of two editions cannot be mixed or compared. Score an older directory with the program that made it. `analyze`, `lengths` and `compare` write `keys`, the version that scored the result, and the ledger edition contains it. Never mix scores under different `keys`.

Edition 4 states 89 of the 130 cases more precisely. Each of the 72 direct questions now has one reading and one accepted answer. The other 41 cases and ten of the twelve length controls keep every prompt byte of edition 3. `data/prompts-v3.json` holds the prompt hashes of edition 3, and `plan` derives `sameAsV3` from them. An answer of edition 3 can be taken over where that is true and the conditions are equal:

```bash
pilot init NEW                # then copy OLD/condition.json, keep the new runId
pilot carry OLD NEW           # OLD is only read and must not be running
pilot run NEW development     # answers the open cases
```

`carry` takes complete answers to unchanged prompts and lists the others with a reason. Everything in the two conditions except `runId` and a declared `engine.started` must be equal. Each carried attempt has a `carried.json` with its source run, edition, keys, condition, service and result hash, and the row repeats it. Every later command checks both. New answers need a service with the same reported properties. `analyze` prints how many answers were carried, and its times and costs include them. Reviews, page checks, observations and grades stay with the old run. `compare` counts all pairs for quality and leaves a pair out of times and prices if only one of its answers was carried. The private turn files with thinking text stay with the old run too.

The 40 evidence cases ask for a fixed order: the decision, the index, file and sheet row IDs, then the signed reading rows at the exact revision in ascending order. An example is `NO R100346 R100386 R100091 R100054 R100280`. The numbers inside the rows are not row IDs. Another order, separator, decision or set of IDs is wrong.

`evidenceParts` shows beside the score whether the decision is right and whether the set of IDs is right in any order. It explains a wrong answer and never changes a score. The prompts fix the order, so another order stays wrong.

## Check pages in a browser

The ten UX cases need a real browser. `page check` opens the answer's page in a container without a network, carries out a tester's steps and records what happened. Linux with Docker only.

```bash
pilot page prepare RUN CASE FOLDER      # takes the page out of the answer
$EDITOR FOLDER/steps.json               # one or more parts per check of the case
pilot page check FOLDER moenet-page     # FOLDER/try-1, try-2, ...
$EDITOR FOLDER/result.json              # the tester's reading of one try
pilot page take RUN CASE FOLDER         # observations and pictures go to the run
```

Build the image once from `page/Dockerfile`. Its name is recorded with every try, as are the hashes of page, steps and trace.

**Isolation.** No network, read-only system, no rights, 2 CPUs, 3 GB and 210 seconds. The container sees the page, the steps and its own result folder. The browser also refuses every request except the page itself and writes it down. The steps act from a separate JavaScript world, so a page cannot change what they see.

**Steps.** `{"parts":[{"check":1,"fresh":true,"steps":[...]}]}`. A part continues on the page of the one before unless it is `fresh`. An element is `{"css":"#a"}` or `{"role":"button","name":"Add"}`, with `nth` if several match.

| Step | Meaning |
|---|---|
| `{"click":E}`, `{"fill":E,"text":""}`, `{"select":E,"option":"West"}`, `{"press":"Escape"}` | What a user does |
| `{"expect":{"see":"14","in":"#total"}}`, `not`, `order`, `count` with `css`, `value`, `has` or `state` with `of`, `any` | What has to be true within two seconds |
| `{"dialog":"dismiss"}`, `{"wait":500}` | How later dialogs are answered, a pause |
| `{"shot":"recovery"}`, `{"shot":"success"}` | The states that the case names. `desktop` and `mobile` are taken on a fresh load unless a step asks for them |

Every part runs twice: with the mouse at 1440 pixels, then with the keyboard alone at 320. The second run counts for the check that asks for it. It also fails if the focus cannot be seen, a control has no name or is cut off, or the page is wider than the window.

**Result.** `{"try":1,"checks":[{"passed":true,"evidence":""}],"blocker":false,"blockerEvidence":""}`. A tester can add faults that the steps did not find, but cannot pass a check that the trace does not show. A failed step may be the tester's mistake: correct `steps.json` and check again before blaming the page. An answer without exactly one page fails every check without a result file. Let the tester see only `FOLDER`, which never names the engine.

Write the steps from the page's own labels, and keep the expected values of the case the same for every engine.

## Run the code of an answer

The ten code cases need a compiler. `code check` builds the files of an answer, runs its own tests and calls its functions with the vectors of the case. Linux with Docker only.

```sh
pilot code prepare RUN CASE FOLDER   # takes the labelled files out of the answer
pilot code check FOLDER              # FOLDER/try-1, try-2, ...
pilot code take RUN CASE FOLDER      # the observations go to the run
```

`code prepare` takes the files that the task names and further source files that carry their own label, such as a shared helper module, and notes each of those.

Pull the image of the language first; `code check` names it. The five public images (Rust 1.97.1, Go 1.23, Java 21, Python 3.12, Node 24) are pinned by digest in `src/trial.rs`, and every report records them.

**Isolation.** Every build, every test file and every call gets a container of its own: no network, read-only system, no rights, not root, 2 CPUs, limits on memory, processes, file size, output and time. It sees the answer's files and the small program that makes the call. Nothing it writes survives, except the compiled program, which later containers can only read.

**Who decides.** The expected values never enter a container. A program returns a value, and this tool compares it outside, types included. So printing "passed" has no effect. Inputs are compared after the call too. A program could hide such a change or recognise the inputs of a case and return constants, so read the code of an answer that looks made for the check.

**JavaScript** runs in Node without Node's own globals and with relative imports only, in place of the browser that the cases name.

**Result.** The first check covers the build, the submitted tests and unchanged inputs. A test file decides its own exit status, so the tests also run against a planted faulty solution. The check passes by itself only if they fail there. Otherwise a reader decides after reading the tests. `data/code-trials.json` holds the calls that go beyond the vectors and the planted fault for the five development cases. Some checks of the two long cases need a reader, for example for a proof or `HANDOFF.md`. They stay open until `FOLDER/result.json` answers them: `{"try":1,"checks":{"11":{"passed":true,"evidence":""}},"blocker":false,"blockerEvidence":""}`. A reader can lower any check, but cannot pass one that failed when it ran. Times include starting the container, so limits are generous. Repeat a check that failed only on time when the computer is idle.

**Five validation cases need a private file.** Its tests stay out of the repository until a comparison is published: `1772df5b18c599ff`, `1fd6406d4cec4785`, `1aff246b9b4cd260`, `5bff2a3dc662554d` and `d3fd6893f32b9568`. Set `MOENET_PILOT_CODE_TESTS` to that file; its hash is checked. Without it these five answers are still produced, stored and compared for time and price, but `code` refuses them by name and `grade pack` for validation waits for their observations. Whoever keeps the file can test the answers and send the observations back. Everything else works without it. `inventory` shows whether the file was found.

## Grade with AI models

AI grades are kept apart from human review. They never enter `study.json`. Their report opens with `GRADED_BY_AI_MODELS`. Use them where nobody can review every answer, and describe the results as graded by AI models.

```powershell
& $pilot grade new $grading
# Edit rubric.txt if needed, name model and version of aiA, aiB and aiC in graders.json
& $pilot grade pack $grading $mapping development $run $other
& $pilot grade show $grading aiA 0123456789abcdef01234567 NEW_DIR
& $pilot grade enter $grading aiA 0123456789abcdef01234567 verdict.json
& $pilot grade status $grading
& $pilot grade third $grading $mapping
& $pilot grade finish $grading $mapping
& $pilot analyze $run
```

1. Fill `observations`, `observedBlocker` and any blocker evidence in each `study.json` first. Code and UX need every observation from a real test, and UX its four screenshots. A prose check may stay null. Each grader then answers it from the submission.
2. `pack` mixes the completed answers of all runs, once for `aiA` and once for `aiB`. Every answer gets a different random ID per pass, so name order is a different random order for each. A packet holds the task, submission, key, observations, rubric and answer schema. It names no engine, hardware, speed, price, token count, run or case. The word count of the final answer is included.
3. Give a grader only the files in `packets/aiA` or `packets/aiB`. `show` writes one packet as plain files for a grader that reads files: `rubric.txt`, `work.json`, `picture-N.png` with their captions in `contents.txt`, and `verdict-schema.json`. Copy them to a place whose path names neither a run nor an engine, and start a new grader without tools beyond reading for each packet. Never give out `MAPPING`, which must lie outside the grading folder, or the verdicts of another pass. The runner makes no external calls.
4. `enter` stores one verdict per answer and pass. `verdict.json` is `{"model":"","version":"","verdict":{}}` with the model and version that really answered. Anything other than the frozen grader is refused, as is a second verdict.
5. `third` writes packets for `aiC` where the first two differ on functional, blocker or ready, differ by two or more on an axis, or where one is uncertain. Run it even if none is expected.
6. `finish` writes `ai-grades/FOLD-ROUND.json` into each run. Development may be graded again with a clearer rubric in a new grading folder, and `analyze` uses the newest round. Validation is graded once.

**Decision, `ai-two-pass-v1`.** Ready means functional, no blocker, every check met, the word range kept and every axis at least 3. With two passes the lower rating counts. With three the median rating counts and the majority decides functional, blocker, ready and premium. That also holds if only a doubt (`uncertain`) caused the third pass: two of three "ready" verdicts make a case ready, whatever the median of a single axis is. All original verdicts stay in the file.

**Files and fields**

| File | Contract |
| --- | --- |
| `study.json`, `controls.json` | Same format. `humanA`, `humanB`, `adjudicated` and `handoff` now refuse a value with a field `kind`, `pass`, `model`, `version`, `verdict`, `rubricSha256`, `packetSha256`, `grader`, `checks` or `blockerEvidence`. With AI grades present a human verdict that repeats an AI verdict is refused too |
| `ai-grades/FOLD-ROUND.json` | New. `kind`, `edition`, `rule`, `runId`, `fold`, `round`, `gradingSha256`, `rubricSha256`, `graders` with model and version per pass, and `rows` with `id`, `caseSha256`, `answerSha256`, `gradingIds`, `thirdBecause`, `aiA`, `aiB`, `aiC` |
| `ai-analysis-*.json` | New, named after the rounds used, for example `ai-analysis-dev1-val1.json`. Scores by fold, agreement of the first two passes by domain, prices and every decision. `bothFolds` stays null unless rubric and graders are the same |
| `analysis.json` | Same content as before. In a run with AI grades it is written only once people or the frontier judge filled any of their fields |

* `analyze` prints `aiFile` and `aiSha256` for a run with AI grades. `file` and `sha256` are then null without a human analysis. Runs without AI grades behave as before.
* A fold with missing results or grades gets no scores or prices and lists the `missing` cases.
* `below85Percent` marks a domain whose first two passes agree on ready in fewer than 85% of cases. Clarify the rubric on development before validation.
* `recipient` is never derived from a grade. Accepted and repaired work has a price only if a person recorded the whole `handoff` for every case of the fold.
* An answer, observation, rubric, grader or packet that changes after packing invalidates the grading.
* If the graders and the author of the rules are models of the same family, say so next to the results.
* Agreement between two models does not prove a correct grade. Only copies of AI verdicts can be recognized in human fields, not a rewritten one.

## Validate the cost of finished work

1. In `study.json` set `judgeModel` to a fixed frontier multimodal snapshot, `hourlyUsd` to the loaded labor rate and keep `rubric` at `handoff-v1`. Grade with the corresponding `keys/ID.json`. Direct-answer cases use the deterministic key. For every completed reviewed case record a boolean and concrete evidence for each check in order, plus `observedBlocker` and evidence for any blocker. Count words and verify the requested deliverable separately.
2. Test candidate software only in an isolated evaluation environment. Record real compiler or browser observations. For UX capture `desktop.png` at 1440 pixels wide, `mobile.png` at 390, `recovery.png` and `success.png` in `images/ID/`. Follow the case-specific states. Supply keyboard, focus and persistence evidence separately.
3. Run `judge DIR ID` to write a blind structured request in `requests/ID.json`. It includes the submission, references, observations, anchors and required images. Send only approved material through the authorized judge channel and copy the structured verdict into `frontier`. The reviewer scores each dimension and gives a separate holistic opinion about design, readability or maintainability. Keep the source model, price and other verdicts hidden. The runner makes no external judge calls.
4. Record independent `humanA` and `humanB` verdicts. Resolve disagreements on functional status, blockers, ratings or uncertainty with an independent `adjudicated` verdict. Confirm every axis has an integer score from 0 to 4 and a reason. A usable submission with any score below 3 still needs work. Holistic appeal cannot override a blocker.
5. Independently record the recipient's actual `handoff.accepted`, active `reviewSeconds`, `repairSeconds`, additional production `extraUsd` and `finalAccepted` for every assignment, including failures. Exclude benchmark-only grading costs. The native service estimate is whole-route price times elapsed hours. Reconcile additional production charges from the billing ledger. At $15/hour, a hypothetical 7.4-minute edit costs $1.85. Use measured seconds for scoring.
6. Run `analyze DIR` once the 130 rows are complete. Read `analysis.json` for functional, ready, premium and recipient-accepted prices, human agreement, false accepts, language and shape slices, and assisted cost at half, base and double wages. The primary price averages spend per ready outcome across the seven domains. Failures retain their cost. Zero yield in any domain or unsupported coverage withholds the full basket price. The 2,000-draw cluster bootstrap compares judge and recipient pricing on the same work. Report validation results separately and investigate price reversals before using judge labels alone.

## Lab handoff

> Pin the same tested rust-fast revision on every participating machine. Have the local agent own the condition matrix and one dispatch per replicate. Have lab agents confirm availability and report exact binaries, cards, memory, link, draft, attention mode and hourly route price. Run the Rust pilot tests and tokenizer audit, then preflight and smoke-test on an approved route. Complete development, freeze the rubric, then run validation and a separate length trial. Reconcile the native session reports and costs. Return anonymized coverage, failures, actual token lengths, quality-adjusted prices and untested combinations. Keep keys, raw captures and machine details private.
