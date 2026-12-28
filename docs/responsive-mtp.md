# Faster calibration for Nano MTP

The [four-segment experiment](segments.md) keeps this controller and changes the distribution boundary to reduce sequential round trips.

[Measured results](../results/responsive-mtp.md) · [Native controller](../runtime/wan/mtp.hpp) · [Decoder](../runtime/wan/decode.cpp) · [Independent replay](../runtime/wan/online-cost.mjs) · [Analysis](../tools/response.mjs)

The new `responsive` mode makes two changes. It prices an extra draft token against time per committed output, and it discards old cost observations when the cost of a full pass shifts. It is opt-in. All five controllers use the same Nano multi-token prediction head and a maximum of three proposals. Local greedy uses just the target.

| Width argument | What controls depth |
|---|---|
| `3` | Three proposals whenever the output budget and stop rules allow |
| `auto` | Confidence gaps and past acceptance |
| `net` | Prefix confidence and fixed estimates of network and compute costs |
| `online` | The same prefix rule with a calibrated 12-step price |
| `responsive` | A change detector, a new estimate of the value of another committed token and a conditional estimate of the next draft's acceptance |

### Causal timing model

The controller estimates the next pass at **B + d × M** microseconds for d proposals. B includes the pending target token, one traversal of all assigned blocks and the fixed costs of verification. M includes one more head prediction, target row and both directions of serialization. The initial compute terms are 400,000 and 110,000 µs. The link estimate adds RTT and frame costs once, using each block's assigned path. No probe RPCs are added.

Each request begins with no observations. The decoder freezes its price before starting each pass. It uses at most 12 earlier completed nonterminal passes with a draft, including rejected proposals. See the [online estimator](online-mtp.md) for the draft-time median and the target slope, which needs at least three observations at each of two different depths. These terms still shrink toward the initial estimate. The responsive controller updates B as follows.

1. Compute a residual for each observation by removing measured draft time and the estimated marginal target cost times its actual draft depth from elapsed time.
2. Once there are at least five samples, compare the two newest residuals with the median of the preceding three to five. The threshold is the largest of 120 ms, one sixth of that median and three times the median absolute deviation of the reference samples.
3. If both new values exceed the upper threshold or both fall below the lower one, keep only those two timing samples and refit. Record +1 or −1 in `quote.change`. Keep the acceptance feedback. All other steps record zero.
4. Starting with three completed samples, or immediately on a reset, use the median of up to five recent residuals as B, bounded between one quarter and four times the initial full B. Before that, use the original online price.

A change can reflect compute, queuing or another source of delay. The controller cannot attribute the cause from these timings alone. A single outlier cannot trigger a reset on its own. Small or gradual changes can still affect the rolling median. The thresholds, floor and cap are engineering choices for this prototype.

### When another proposal is worthwhile

Let n be the number of retained passes, D their total proposals and C their committed tokens including target corrections. Reprice this work using the current B and M. Four prior passes of two proposals and two outputs each regularize short histories.

~~~text
tokenUs = floor(((4 + n) × B + (8 + D) × M) / (8 + C))
~~~

Draft the first proposal whenever there is room for it and a target correction. For each proposed prefix of length d, estimate the probability that all d proposals and the next one will match. Compare the expected time saved with the marginal cost M.

- Multiply the [network controller's](network-mtp.md) scores for the already observed head gaps. Each gap is in thousandths of a logit. The score in thousandths is 150 + floor(min(gap, 3000) / 4) + 50 × (trust − 2), clipped to 50–950.
- For proposal two, use 600 when the preceding gap is at least 2000 and 450 otherwise. For proposal three use 500 or 400. Add 25 × (trust at the next position − 2). These are coarse heuristics informed by eight earlier prompts. Conditional hit counts above and below the threshold were 67/107 and 19/41 at position two, 35/65 and 8/20 at position three. The [four new prompts](../tools/responsive-prompts.json) were held out from those choices.
- Multiply in thousandths, rounding down after every product. Extend only if this joint score times `tokenUs` exceeds 1000 × M. With exactly d + 2 output positions left, use B in place of `tokenUs`. A full match would save an entire final one-input pass. Stop on ties, end of generation, the three-proposal cap or insufficient remaining space.
- Trust starts at two for each position and stays within zero to four. Increase it for each accepted proposal and decrease it for the first rejected one. Unchecked suffixes do not train the next decision.

The next uncomputed gap and the target's eventual answer are unavailable to the decision. Scores are heuristics. Exact greedy verification determines which tokens are emitted. The target verifies the batch causally, keeps the matching prefix and supplies the correction or bonus. The normal [rollback and head synchronization](adaptive-mtp.md) run before any further prediction.

### What the benchmark measures

All 28 routed layers are split across four separate worker processes. Each owns seven complete routed blocks. Within a prompt, the coordinator waits for each layer's result before proceeding. The shaper delays the requests and replies of real inference calls on loopback with mutual TLS.

| Profile | Effective path |
|---|---|
| `residential` | [Four residential paths](../tools/residential.json) with 30, 45, 12 and 60 ms RTTs. A 1 Gbps coordinator caps each direction. Worker uploads range from 25 Mbps to 8 Gbps. |
| `gig8` | All four paths at symmetric 8 Gbps and 12 ms RTT |
| `surge` | Same initial path as `gig8`. On decode passes 7–14 inclusive the shaper adds 10 ms per direction per block. Pass 15 returns to 12 ms. Prefill is excluded from this count. |

The scheduled change adds 560 ms per affected pass and 4.48 s if the request lasts through all eight passes. The short inventory completion ends during the surge. The decoder receives only its normal initial path prices. Its earliest two-sample response is the quote for pass 9 on the rise and pass 17 on recovery. The schedule uses pass numbers, so the same change can occur at different output positions. The simulation excludes packet loss, independent hosts, cross-traffic and retransmissions. End-to-end request times include prefill, drafting, verification, recovery, transport, shaping and OS delays. Warmup, model loading and the separate forced-recovery probe are outside the measured requests.

The offline checker reconstructs the price and depth before consuming each observation. It verifies proposal IDs and gaps at matching prefixes, validates each group's network timing, and compares every emitted token and target logit fingerprint to greedy. The separate probe forces accept lengths zero through three and checks the subsequent outputs after rollback. Use public inputs. Workers see activations and routes, and the JSON traces contain prompts and completions.

### Interpreting the diagnostics

- `responsive:summary` compares measured requests. Rows aggregate four prompts. Speedups divide baseline mean time by the reported mode's mean time. Ratios headed `timeVsLocal` use the opposite direction. Throughput is total emitted tokens divided by total wall time.
- `responsive:depth` compares absolute pre-step time errors for both estimators on each policy's actual steps, including startup and tail passes. It counts the first differing depth choice per pass at an observed prefix. The static-price comparison freezes B and M while retaining the same history of decisions, work and outputs. The old-rule comparison applies the previous extension rule at the same new B and M. The no-surge comparison removes the known extra delay from the observed histories.
- `responsive:response` replays **both** estimators on **both** sets of measured surge histories. At a given pass the available sample count is the same for both estimators. For each trace a second replay subtracts exactly the scheduled delay from completed target and elapsed timers. The difference in predicted B + d × M at the same recorded depth estimates the response to that delay. Delta MAE compares that difference with the actual added delay. Forecast MAE compares the original prediction with the complete measured step. Reset counts here include replays on the other controller's steps.
- These comparisons hold the observed widths and outputs fixed. They cannot recover alternate full generations or establish a speedup. Live runs supply the speed measurements.

### Reproduce

Use [the build, model and partition instructions](learned-drafting.md#reproduce) and fresh output names. From PowerShell 7 in the project directory run the following.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$layout = Join-Path $cache 'phase0\28'
$base = 'results/local/responsive-local.json'
$wan = 'results/local/responsive-wan.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/responsive-prompts.json', '--probe-recovery')
node runtime/wan/suite.mjs @trial --model $target --widths 0,3,auto,net,online,responsive --out $base
if ($LASTEXITCODE -ne 0) { throw 'Check greedy parity and recovery' }
node runtime/wan/suite.mjs @trial --dir $layout --devices CPU --control $base --widths 3,auto,net,online,responsive --links residential,gig8,surge --out $wan
if ($LASTEXITCODE -ne 0) { throw 'Check distributed run and recovery' }
node tools/spec-check.mjs $base $wan
node tools/adaptive-summary.mjs $base $wan
node tools/response.mjs $base $wan --depth
node tools/response.mjs $base $wan
~~~

Add `--runs 3` to both suites for repeated measurements. The hardware-independent decision rule runs at the coordinator. For separate hosts use [peer configuration](speculation.md#run-on-independently-managed-hosts), `--peers PEERS.json --net-paths ESTIMATES.json` in place of named links, and peer-local device IDs. Physical paths receive no scheduled delay. The response diagnostic requires the simulated surge profile.

To validate the saved data without weights, run `npm run responsive:check`, `npm run responsive:summary`, `npm run responsive:depth`, `npm run responsive:response` and `npm test`.
