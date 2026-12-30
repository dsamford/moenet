# Choosing speculative depth on a resident route

The source coordinator accepts `--draft cost` for an experimental, request-local policy. Rebuild the Windows decoder with `costPolicyVersion` 2 and use a seven-slot resident session. The coordinator rejects older decoders for this mode. The Linux peer still verifies ordinary target batches and must advertise the chosen link formats. Fixed-4 remains the control. Activation encoding is independent of the expert kernels and model weights.

## Run a comparison

Follow the [two-site setup](gpu-quickstart.md#start-a-native-session). Keep the same model and head, prompt, worker hashes, GPU placement, context, pipeline and return mode. Start the new server and use its matching CLI. Replace `CODE` with the approved worker ID.

~~~powershell
$trial = @('--tokens','16384','--extended-handover','--rows','16','--pipeline','12','--return','head','--warm-up','--wan-format','int8')
node tools/gpu-cli.mjs run CODE @trial --output-tokens 256 --draft fixed-4 --out prime.json
node tools/gpu-cli.mjs list
~~~

Wait for each report and an idle resident worker before submitting the next command. Discard the primer. Compare fixed-4 against cost within one generation format. Repeat the pair in reverse order and use fresh file names.

~~~powershell
node tools/gpu-cli.mjs run CODE @trial --output-tokens 4096 --draft fixed-4 --out control-a.json
node tools/gpu-cli.mjs run CODE @trial --output-tokens 4096 --draft cost --out cost-a.json
node tools/gpu-cli.mjs run CODE @trial --output-tokens 4096 --draft cost --out cost-b.json
node tools/gpu-cli.mjs run CODE @trial --output-tokens 4096 --draft fixed-4 --out control-b.json
~~~

Check that all reports have the same decoder PID, `residency.reused`, zero startup batches, zero warm-up time and all 28 routed layers. Check `draftPolicy` and `rollbackWindow`. The Node verifier replays every decision in integer microseconds, verifies the accepted prefix, and checks target corrections and rollback counts. Compare completed output, instruction compliance and copying, contradiction and repetition gates independently of speed. Cross-width logits may differ. Record early stops and compare prompt speed separately.

## Measured starting values

The coordinator chooses the **generation** format for this policy on each request. For example, `--wan-format int8:bf16` uses the BF16 estimates. The same rule applies if the active connection selects the LAN setting. The decoder command carries one validated integer for float32 (1), BF16 (2) or INT8 (3). Prior versions of the JavaScript verifier can be reproduced by calling `wanCost(head)` without a format.

The measurements came from the resident MXFP4 trial with a Vulkan decoder on the RTX 5090, native CUDA and HIP INT8 workers on the 5090 and two R9700s, 9/9/10 automatically placed layers, 16 prompt rows, pipeline 12 and head return. Two 16,384-input / 4,096-output requests per link format used identical draft schedules within each format. The table counts duplicate proposal traces once for acceptance. Timings use both runs. Only full four-proposal rounds before the final round enter the timing medians. A final round may skip commit.

| Format | First hits / reached | Second | Third | Fourth | Draft per row, µs | Target at four, µs | Other, µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| float32 | 1074/1152 | 894/1073 | 645/894 | 330/645 | 2864 | 84627 | 2273 |
| bf16 | 1084/1152 | 897/1084 | 624/896 | 338/624 | 2910 | 80892 | 2424 |
| int8 | 1093/1185 | 885/1092 | 616/885 | 316/616 | 3012 | 80380 | 2723 |

The same public handover prompt was used for all six requests. These estimates give a starting point for other workloads and the CUDA coordinator. CPU load, congestion, draft implementation and answer length varied. No throughput improvement follows from fitting the measurements.

To reproduce the estimates from local files, use a directory containing `float32-a.json`, `float32-b.json`, the corresponding `bf16` and `int8` pairs, and each matching `.timing.json`. Run from the repository root.

~~~powershell
node tools/wan-fit.mjs results/local/alpha12/wan-formats-16384
~~~

The fitter verifies the workload, software, placement, prompt and frame format before computing aggregate counts and prices. It exits with a nonzero status if the estimates differ from the JavaScript seeds. It does not change source or live settings. The native parity test covers the same tables on both return modes. Keep raw reports local.

`fixed4Audit` compares the requested depth against the fixed-4 trace before consuming each result. It stops at the first different request because subsequent timings and predictions would then be unknown. On the six fitting traces it retained the nominal depth of four across all 6,978 rounds, including terminal batches shortened by the decoder. This is an in-sample check. To evaluate performance on fresh prompts or a different drafter, run the paired live comparison above.

## Decision rule

The runtime and offline verifier implement the same integer calculation in `runtime/wan/wan-cost.hpp` and `runtime/wan/wan-cost.mjs`. The first proposal count is four. For a candidate depth d the expected committed length is one target token plus the sum of the probabilities of accepting each prefix of length 1 through d. Each prefix probability is the product of conditional acceptance rates. Only verified hits and the first rejection update these rates. The unexamined suffix has no training value.

The controller divides predicted round time by expected committed tokens. The numerator includes drafting, target verification, other work such as scoring and commit, and a switching allowance. Target verification already includes transmission, worker execution, return traffic and queueing. Do not add a separate network charge.

* Conditional acceptance uses a 1/16 update. A position unobserved for 16 rounds moves one quarter of the way back toward its initial estimate, repeated every eight rounds. The fixed-4 data provide **no evidence** for proposals five through seven. Their initial conditional probabilities are assumptions of 40%, 30% and 20%. Increasing to five or more requires at least eight observed decisions at the preceding position.
* A fixed-width trial cannot identify marginal cost. Assume an initial 1,200 µs of extra work and 1,200 µs of float32 traffic per added row with head returns. Scale the traffic term by the actual payload fractions 1, 1/2 and 9/32. Full returns use a 1,800 µs uncompressed traffic term and adjust the four-proposal anchor for five rows. These estimates are replaced by observations as the request progresses.
* For each neighboring pair of depths, compare the last three steady target times before a switch with the first three steady target times after it. Exclude the first round at the new width, whose delay informs the switch allowance. Use the signed difference of the two medians in a bounded 1/4 update to that pair's cost. A truncated draft interrupts the comparison. Other timing estimates use bounded 1/8 updates. When three steady target times all shift by over 25% in the same direction, use their median immediately, after removing the incremental row estimate.
* Compare the current setting and its immediate neighbors within three to seven. Hold a width for six complete rounds and amortize the switch cost over that horizon. Normally require over 3% lower predicted time per committed token to change. After 32 rounds at the same width, allow a cheaper deeper candidate with stale or missing evidence to be tested even when the predicted gain is smaller. End tokens and output limits may shorten individual batches.
* The coordinator resets learning on every request. Existing `adaptive`, `marginal`, `history` and fixed controls retain their selections. In this mode proposal count is chosen before drafting. Confidence gaps are still logged but do not change the width mid-round.

## Interpreting timing

Use `moenet report --compare` with the two matched run reports. Compare per-token costs and proposal position acceptance. Avoid extrapolating speed from the observed averages at each depth, since the selected prefixes differ.

When a control varies between repeats, compare the same positions and verified proposals, CPU time versus elapsed time, GPU clocks, shared memory and paging. Repeat under quieter load before attributing variation to kernels. Keep synthetic multi-stream tests separate from inference measurement.
