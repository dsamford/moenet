# Network-aware MTP for Mistral 5 Nano

The [online calibration study](online-mtp.md) retains this controller as a frozen-cost control and adds an estimator driven by completed steps.

[Results](../results/network-mtp.md) · [Native implementation](../runtime/wan/mtp.hpp) · [Policy replay](../runtime/wan/net-cost.mjs) · [Verification and recovery](adaptive-mtp.md)

## Decision being made

The `net` mode chooses whether to compute a second or third local MTP prediction for the next batched target pass. It uses an explicit network profile, the actual block placement, local compute estimates, draft logit gaps and feedback from prior target decisions in this request. The maximum remains three proposals. Fixed K=3, confidence-only `auto` and greedy K=0 remain available.

A full pass has a fixed delay. Every routed block needs one request and one response, regardless of the number of rows it receives. Each extra row adds bytes at every block. The controller favors additional proposals when sequential round trips are expensive. A slow upload or download can favor a shorter batch. It never moves a layer to make a link look faster.

### Model the price of a pass

The runner sums the following quantities across every assigned block, using its worker's effective directional rates. Rates are decimal Mbps, times in the following expressions are microseconds. The two totals are rounded once after summation.

~~~text
fixedUs = sum(1000 × RTT_ms + 8 × 16 / upload_Mbps + 8 × 16 / download_Mbps)
rowUs   = sum(8 × 3152 / upload_Mbps + 8 × 3072 / download_Mbps)
extra   = extraUs + rowUs
pass(d) = baseUs + fixedUs + rowUs + d × extra
~~~

The first input is the pending token. Each proposal adds a row to the same sweep. The fixed term includes two 16-byte frame headers per call. Serialization is zero on an unlimited direction. A local run has no routed calls, so both network terms are zero. For mixed homes, each effective rate is the minimum of the sender's upload and receiver's download, weighted by the number of blocks at that bank.

The default CPU estimates are 400,000 µs per single-row pass and 110,000 µs for each additional proposal including draft and target work. They are rounded estimates from the earlier [64-token CPU experiment](../results/adaptive-mtp.md). They do not represent measured costs on every machine. Set `--base-us` and `--extra-us` to positive integer microseconds for a different deployment. Keep them matched between local and remote studies. These values stay fixed during a run. The policy does not use measured completion times from the request being decoded.

### Decide whether to extend the prefix

The drafter always starts with one candidate when the remaining budget allows. After each proposed token, the policy first checks the end token, the three-row rollback limit and the reserved correction slot. It estimates how many tokens a verification batch will commit, including the target's correction or bonus. Scores use integer thousandths. This is a heuristic approximation to conditional hit probability, with no guarantee of calibration.

- Each draft position has a counter starting at two, bounded from zero to four. A matched position raises its own counter by one. The first rejected position lowers its own counter by one. Positions behind the mismatch are unobserved.
- For each already drafted position, the conditional score is 150 plus one quarter of the gap in thousandths of a logit, rounded down after capping the gap at 3,000, plus 50 times the counter's deviation from two. Clamp this score to 50–950.
- Start with 1,000 for the guaranteed target token. Multiply the conditional scores cumulatively, dividing by 1,000 and rounding down at each step. Add each resulting prefix score to the expected gain.
- The still-uncomputed second and third candidates start with scores of 500 and 400 respectively, adjusted by 50 times that position's counter deviation. Their own logits are unavailable at the decision point. Multiply the applicable score by the current prefix score and divide by 1,000, rounding down, to estimate the incremental gain.

Extend only if `pass(d) × incrementalGain > extra × expectedGain`. This is the cross-multiplied comparison of estimated time per committed token before and after one more proposal. Ties stop the draft. This one-step rule can miss a benefit that would require two extensions. It ignores EOS probability and interactions with the following batch. All arithmetic is bounded to fit native 64-bit integers and exact integer operations in JavaScript.

Each timed request starts from cleared state. Only verified target decisions change the counters. The measured code path never receives a greedy completion. A distinct post-run recovery probe receives a known prefix to force mismatches.

## Reproduce on Windows

Use the [build dependencies, cached target, head and four-bank split](learned-drafting.md#reproduce). Run in PowerShell 7 with Node.js 22 or later. Rebuild the engine when no inference process is using it. Use fresh output paths.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$layout = Join-Path $cache 'phase0\28'
$base = 'results/local/network-local.json'
$wan = 'results/local/network-wan.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/network-prompts.json', '--probe-recovery')
node runtime/wan/suite.mjs @trial --model $target --widths 0,3,auto,net --out $base
if ($LASTEXITCODE -ne 0) { throw 'Check the local control' }
node runtime/wan/suite.mjs @trial --dir $layout --devices CPU --control $base --widths 3,auto,net --links residential,gig8 --out $wan
if ($LASTEXITCODE -ne 0) { throw 'Check distributed parity and recovery' }
node tools/spec-check.mjs $base $wan
node tools/adaptive-summary.mjs $base $wan
node tools/network-sensitivity.mjs $base $wan
~~~

For repeated measurements add `--runs 3` to both runs. The order rotates by workload, link and repeat. To time a uniform uplink sweep, replace the named links with `--up 5,25,100,1000,8000 --rtt 30 --down 300`. A single `--paths FILE.json` sets a heterogeneous simulated profile using the [residential schema](../tools/residential.json).

For [real peers](speculation.md#run-on-independently-managed-hosts), replace `--links` with `--peers PEERS.json --net-paths ESTIMATES.json`. Supply estimated RTT and access rates in manifest order using the same residential schema. These forecasts inform the drafter only. No synthetic waits are added to physical links. The runner rejects missing estimates for this mode. Refresh the estimates between runs if the links change. Bank devices can be explicit peer-local Vulkan IDs, including a mixture of AMD and NVIDIA. Validate numerical parity separately on each hardware configuration.

## Check the recorded evidence

~~~powershell
npm.cmd run --silent network:check
npm.cmd run --silent network:summary
npm.cmd run --silent network:sensitivity
npm.cmd test
~~~

The first command checks the archived cost inputs against the link and layout, reconstructs the policy and verifies exact greedy tokens, logit fingerprints, stopping, acceptance, rollback, service calls and bytes. The second requires paired measurements at every width, all 28 routed layers, matching compute estimates and separate probes. It also cross-checks the draft IDs and gaps when two modes start at the same output position. Network-aware batch lengths may legitimately differ between profiles.

The sensitivity command uses the local fixed-depth trace. At each position where there was room for all three proposals it replays the extension decision for several hypothetical paths. Each path receives the same prefix, available draft scores and counters from earlier fixed-depth decisions. It excludes budget-shortened tails. A different batch length could alter the next position, so these counts describe individual decisions. Only timed runs measure end-to-end performance. The CSVs contain derived measurements. The JSON traces contain prompt text, completions, tokens, timing and draft evidence. Use only permitted public inputs.
