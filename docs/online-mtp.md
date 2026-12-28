# Online calibration of speculative depth

The follow-up [responsive controller](responsive-mtp.md) adds a new depth rule and a live latency-change experiment. This page documents the original `online` control.

[Benchmark](../results/online-mtp.md) · [Native estimator](../runtime/wan/mtp.hpp) · [Timing and verification](../runtime/wan/decode.cpp) · [Independent replay](../runtime/wan/online-cost.mjs)

The `online` controller keeps the trained Nano head, the three-token rollback limit, the prefix confidence rule and the [network-aware extension test](network-mtp.md). Only its cost inputs change. The `net` control freezes those inputs. All policies use the same target, greedy selection and [rejection handling](adaptive-mtp.md).

## What is measured

Each request starts with fresh counters and an empty timing window. At the start of a verification step, the coordinator computes a price from already completed steps. It freezes that price for the entire batch. The pending input always goes to the target. With room for a correction the head drafts at least one token, up to three. It extends the prefix only when the estimated time per committed token falls. The model has no access to future target decisions or local oracle completions in timed requests.

The native driver records the following in integer microseconds using a steady clock.

| Trace field | Meaning |
|---|---|
| `draftUs` | Time in head prediction and temporary draft-state cleanup, across all proposals |
| `targetUs` | Synchronized causal target decode on the pending token and every proposed row, including expert calls and waits |
| `elapsedUs` | Complete step from before pricing until verification, logit hashing, correction, state synchronization, rollback and acceptance feedback have finished |
| `quote` | Price actually used for this step, number of previous samples and strength of support for the target slope |

The timing window uses up to 12 preceding, nonterminal steps with at least one proposal. It includes rejected proposals at their evaluated depth. The next request always starts over. Prefill, previous requests, warmups, controls and the separate forced-recovery probe cannot train the estimator. There is no extra sampling pass. When a width is never tried, its cost cannot be learned directly.

## Price of a batch

For a batch with d proposed tokens the predicted duration is B + d × M. The initial price uses the same link configuration and per-block frame sizes as `net`. B starts at the one-input compute estimate plus all fixed path costs and one row of traffic. M starts at the extra compute estimate plus one row of traffic. The default compute priors are 400,000 µs and 110,000 µs. Of the latter, 40% is initially attributed to local draft work, with a one-microsecond minimum. This split is a heuristic.

1. Estimate draft time per token from the median of `draftUs / d` over the window.
2. Estimate incremental target time only when two or more depths each have at least three observations. Use the difference between median synchronized target durations at the highest and lowest qualifying depths, divided by their depth difference. Otherwise keep the initial target increment. The estimate includes incremental network serialization and worker costs.
3. Estimate B from the median of `elapsedUs − draftUs − d × estimated target increment`. This captures the pending-token work, round trips, coordinator overhead and typical recovery work. Variable verification and synchronization costs are approximated in this term.
4. Set M to the estimated head time plus the estimated target increment. Both B and M now include network effects. The decision function adds no further RTT or serialization charge.

Each estimate is bounded to one quarter through four times its starting value, with a minimum of one microsecond for a positive prior. The bounded value is averaged with four observations at the prior. Head and base updates use the window size as their measured weight. The target slope uses the smaller of the two qualifying sample counts. A zero initial target increment stays zero. All divisions truncate toward zero, including medians of even-sized samples. Elapsed time from one clock includes work on multiple devices. It cannot uniquely identify changes in worker compute, link speed or host scheduling.

## Verification and diagnostics

The [offline checker](../tools/spec-check.mjs) recomputes initial prices from the manifest and link profile. Independent JavaScript reconstructs every quote in order, replays the stop rule and verifies the proposals, prefix lengths, correction, retained state counts and exact target fingerprints. The [coordinator ledger](../tools/group-timing.mjs) separately measures the service and simulated waits of each sweep. Their sum must fit the corresponding target duration and agree with the worker totals. This cross-check detects inconsistent logs. It cannot prove the honesty of an untrusted remote worker.

The [paired summary](../tools/adaptive-summary.mjs) requires all 28 expert blocks, all policies, matched prompts, repetitions, token budgets and forced probes. Timing histories can legitimately cause different depths between online repeats. Wherever the same prefix is visited, draft token IDs and confidence gaps must agree. Every output position must match full-model local greedy inference in token ID and the SHA-256 digest of the entire target FP32 logit vector.

The [calibration analysis](../tools/calibration.mjs) scores the prediction made before each step against that step's measured time. It omits the first step, where both methods start with the same prior, and positions without room for all three proposals plus a correction. Both the frozen and updated forecasts are priced at the actual online width. Mean absolute error measures prediction fit. A separate count records whether the online price changed the first extension decision on which the two policies disagree, holding the current prefix and prior acceptance history fixed. These one-step comparisons cannot reconstruct the rest of a hypothetical generation.

## Reproduce the study

Prepare the [Windows build, GGUF files and split](learned-drafting.md#reproduce). In PowerShell 7, from the repository root, use fresh result paths and rebuild before loading the engine.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$layout = Join-Path $cache 'phase0\28'
$base = 'results/local/online-local.json'
$wan = 'results/local/online-wan.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/network-prompts.json', '--probe-recovery')

node runtime/wan/suite.mjs @trial --model $target --widths 0,3,auto,net,online --out $base
if ($LASTEXITCODE -ne 0) { throw 'Check local reference and recovery' }
node runtime/wan/suite.mjs @trial --dir $layout --devices CPU --control $base --widths 3,auto,net,online --links residential,gig8 --out $wan
if ($LASTEXITCODE -ne 0) { throw 'Check distributed results and recovery' }
node tools/spec-check.mjs $base $wan
node tools/adaptive-summary.mjs $base $wan
node tools/calibration.mjs $base $wan
node tools/calibration.mjs $base $wan --shift
~~~

For more repetitions pass `--runs 3` to both invocations. To change the initial estimates set matching `--base-us` and `--extra-us` values. For a paced upload sweep replace named links with `--up 5,25,100,1000,8000 --rtt 30 --down 300`. For real operators use [peer configuration](speculation.md#run-on-independently-managed-hosts) and replace named links with `--peers PEERS.json --net-paths ESTIMATES.json`. The supplied estimates seed the initial prices only. Physical peers receive no artificial network delay. Use explicit peer-local device IDs for mixed GPUs and verify parity separately for those devices.

To inspect the saved measurements without running inference, use these commands.

~~~powershell
npm.cmd run --silent online:check
npm.cmd run --silent online:summary
npm.cmd run --silent online:calibration
npm.cmd run --silent online:shift
npm.cmd test
~~~

The optional shift diagnostic replays each observed online WAN trace twice at the recorded depths. One replay adds 20 ms of RTT per block to every target duration from the seventh decode step onward. It lengthens the complete step by the same amount. The estimator has no advance notice. The report compares each prediction to its original counterpart at the same depth, averaging only steps available across all four prompts. This isolates the response to additional delay. It cannot predict generation speed or acceptance after a real change in depth.

The JSON reports contain public prompt text, completions, draft IDs, cost estimates and per-step timing. Do not treat them as private or share sensitive prompts with worker operators.
