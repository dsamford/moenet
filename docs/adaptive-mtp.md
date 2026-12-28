# Adaptive depth and recovery for Mistral 5 Nano

The [network-aware policy](network-mtp.md) adds a third speculative mode that uses path and compute costs. This page describes the original confidence-only control.

[Measurements](../results/adaptive-mtp.md) · [Base MTP design](learned-drafting.md) · [Native policy](../runtime/wan/mtp.hpp) · [Verification](../runtime/wan/decode.cpp) · [Report checker](../tools/spec-check.mjs)

## When to draft another token

Use `--mtp HEAD.gguf --widths 0,3,auto` on the local control. The three modes are target-only greedy, fixed depth up to three and adaptive depth up to three. The pre-trained MXFP4 head and the IQ2 target are unchanged. All use the same arithmetic, rollback capacity and logit checks. This experiment uses deterministic greedy selection throughout.

The adaptive mode always tries a first prediction when there is space for a correction. It measures the gap between the two largest draft logits, capped at 100 and rounded to thousandths. A narrow gap stops recursion, leaving fewer rows to send, score and potentially discard. Every request starts with counters of two for each conditional position.

~~~text
for position j starting at 0:
    propose one token and record its gap in thousandths
    stop at EOG, at depth 3, or if only the correction slot remains
    stop if gap[j] < 1500 + 300*j - 250*counter[j]
after the target pass:
    increment each accepted position's counter up to 4
    decrement only the first rejected position's counter down to 0
~~~

A position after a mismatch has an invalid context and receives no update. The third counter never affects a fourth proposal because the recurrent rollback limit is three. Thresholds are initial heuristics. They are independent of prompt identity, acceptance on earlier requests, link identity, timing, and future target scores. This makes local and distributed decisions directly comparable. On a long RTT path a shortened draft may cost a full extra 28-call pass. The timing and traffic measurements test that tradeoff.

## Verification and rejected drafts

The coordinator keeps one selected token pending. Each pass evaluates that token followed by the proposals as a single causal batch. Every emitted token comes from a target argmax, with lowest token ID breaking ties. The verifier commits a matching prefix. At the first mismatch it emits the target correction, discards the remaining proposals and ends the pass. A full match allows a bonus token unless generation has ended.

For example, if the second of three proposals fails, the target consumed four inputs. Only the pending input and the first accepted proposal belong in persistent state. The engine keeps those two rows, removes two provisional target rows and leaves the correction as the next pending input. It has already removed the temporary head state and now synchronizes the head with the retained target rows. It checks both cache positions. The local recurrent backend may redo internal work. The network ledger checks that there was no extra expert sweep. A terminal batch needs no cache reset until the next request.

Each committed position stores a SHA-256 fingerprint of the complete 262,144-element FP32 target logit vector on Windows x64. The digest covers the first token, each accepted position, the correction or bonus and subsequent positions. Provisional outputs after a mismatch are excluded. The offline verifier checks the complete token array, stop reason, hashes, proposal prefix, counter updates, trim counts, head synchronization, and all actual worker frame counts. It rejects a single logit fingerprint difference even when the chosen ID agrees. For adaptive results the paired summary additionally requires the entire draft decision sequence to match across placements.

**Forced check.** With `--probe-recovery`, a separate 14-token request follows the timed suite. The first eligible local greedy sequence supplies four controlled proposal lists. The check replaces suffix tokens using IDs 1032 or 1033 chosen to differ from the reference. Only this diagnostic receives oracle tokens. The head and ordinary target verification still run. A correct implementation reproduces all 14 local IDs and logit fingerprints, including three outputs after the four controlled passes. The distributed probe visits every assigned bank without added WAN waits.

| Controlled pass | Matching proposals | Target rows trimmed | New outputs |
|---|---:|---:|---:|
| 1 | 0 | 3 | 1 correction |
| 2 | 1 | 2 | 1 accepted and 1 correction |
| 3 | 2 | 1 | 2 accepted and 1 correction |
| 4 | 3 | 0 | 3 accepted and 1 bonus |

These checks establish observed equivalence to the pinned greedy target on these prefixes. They do not assess task accuracy, the unquantized model, random sampling or malicious worker integrity. An implementation of stochastic speculation would need a different acceptance and correction rule. Fingerprints are run diagnostics computed by the coordinator. Worker operators can still see activations, routes, batch sizes and timing. Use public prompts with trusted operators.

## Reproduce the paired study

Follow the [build, weight verification and split instructions](learned-drafting.md#reproduce). Rebuild after native changes and use fresh report paths. Node.js 22 or later and PowerShell 7 x64 are assumed.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$layout = Join-Path $cache 'phase0\28'
$base = 'results/local/adaptive-local.json'
$wan = 'results/local/adaptive-wan.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--probe-recovery')

node runtime/wan/suite.mjs @trial --model $target --widths 0,3,auto --out $base
if ($LASTEXITCODE -ne 0) { throw 'Review the local control' }
node runtime/wan/suite.mjs @trial --dir $layout --devices CPU --control $base --widths 3,auto --links residential,gig8 --out $wan
if ($LASTEXITCODE -ne 0) { throw 'Review distributed parity' }
node tools/spec-check.mjs $base $wan
node tools/adaptive-summary.mjs $base $wan
node tools/adaptive-summary.mjs $base $wan --sensitivity
~~~

The paired summary requires identical prompt sets, matching caps and repeat counts, local widths 0, 3 and auto, distributed widths 3 and auto, 28 routed blocks and both probes. The CLI retains completed reports on output mismatches and exits unsuccessfully. Use `--runs 3` on both sides to repeat the matrix. Use the same `--public-prompts` JSON file on both runs for other tasks. Make sure one greedy completion has at least 14 non-terminal IDs for the diagnostic. Earlier MTP reports remain readable, but lack per-token fingerprints. Regenerate a matched local reference for new runs.

Replace `--links residential,gig8` with `--up 5,25,100,1000,8000 --rtt 30 --down 300` for a paced fixed-RTT sweep, or with `--peers PEERS.json` for [independent hosts](speculation.md#run-on-independently-managed-hosts). Use explicit peer-local devices for a remote GPU run. For locally hosted banks, `--devices mixed` requires sufficient free memory on both AMD and NVIDIA. Backend changes must pass their own parity checks.

To check the saved measurements without the weights, run the following from the workspace root.

~~~powershell
npm.cmd run --silent adaptive:check
npm.cmd run --silent adaptive:summary
npm.cmd run --silent adaptive:uplink
npm.cmd test
~~~

The uplink command reprices measured application bytes and calls at five fixed upload limits. It adds no estimate of worker, head or coordinator compute. The measured profiles use real elapsed time with the shaper enabled.
