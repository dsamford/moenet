# GPU depth and numerical replay experiments

The Windows coordinator controls drafting. The default in this tree is fixed-4 for a seven-slot worker. Published alpha.12 binaries need an explicit `--draft fixed-4` to match it. An alpha.10 Linux worker already understands the seven-proposal rollback window and 12 in-flight prompt batches. Keep both R9700s in a single resident session and use a coordinator built from this tree. The published alpha.10 Windows executable only supports the original `fixed` and `adaptive` choices.

## Paired requests

Hold prompt, pipeline, row count, warm-up, placement and sampling constant. Use one code for both Linux cards. The first command primes the resident route. Wait for `list` to show `resident` and the completed request count after each submission. Substitute the enrolled worker ID for CODE and save to new output files.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --pipeline 12 --draft fixed-4 --out prime.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --draft fixed-4 --out four.json
~~~

Repeat the measured request with `fixed-3`, `fixed-5`, `fixed-6`, `fixed-7`, `adaptive`, `marginal` or `history`. Use `release CODE` after the last report. All these choices share a seven-slot session. The legacy `fixed` reserves only three slots and needs its own session. Validate the report's draft policy, depth histogram, layer counts, model and prompt hashes, decoder PID, residency and transfer status. A fixed draft may shorten near an end token or the output cap. Prompt pipelining and generation depth are independent.

The `marginal` controller samples adjacent widths and estimates the incremental target cost from consecutive sweeps within a 64-round window. It uses pooled adjacent observations on sparse edges, a conservative starting estimate, and recent draft and committed-token times. One extra row adds 36 KiB outbound and 36 KiB back with full returns or 12 KiB back with head returns. The starting cost scales with this total. Target time already includes transmission and Linux execution. Charging transfer again would double count that cost. Occasional neighboring probes refresh the estimates. The report's `costByDepth` shows whole-request medians and signed differences, which can reflect workload and link variation. They are descriptive measurements. See [two-site telemetry](gpu-telemetry.md) for separating Windows and Linux times.

## Verified history drafting

`--draft history` uses the marginal controller unless two disjoint earlier matches for the current four-token suffix agree on at least four following tokens. It proposes up to seven from that shared continuation. Lookup reads only this request's committed output and reserves room for a target correction or bonus. No prompt, discarded proposal or earlier request supplies lookup text. A lookup skips the MTP prediction step. The same target still verifies the whole proposed batch, commits through the first correction, trims unused state and updates MTP from verified hidden rows. The report records `source` and `lookupUs`. Only MTP rounds update the MTP controller. Higher acceptance can accompany undesirable repetition, so compare quality alongside speed. See the [four-way comparison](gpu-return-comparison.md).

## Replay a target decision

The replay input records every retained token and the discarded suffix in each sweep. The target recomputes logits from that tape with a clean cache. A later batch always starts from the recorded pending token even if a prediction disagrees. This measures the numerical effect of a given history without treating forced text as generated output. Replays have a distinct report kind, predictions, logits hashes and top-two scores. They omit quality and generation rates.

For example, when two reports share the first 21 output tokens and have an aligned final sweep, run all four combinations of `--history` and `--tail`. The history supplies earlier batches. The tail supplies the final proposals and width. Keep the same model and fixture. The output count for the diagnostic is one plus the input prefix length. The extended handover fixture requires an output count above 16.

~~~powershell
node tools/gpu-replay.mjs --history fixed.json --tail adaptive.json --prefix 21 --out tape.json
.\moenet.cmd run CODE --tokens 16384 --extended-handover --output-tokens 22 --pipeline 12 --replay-prefix tape.json --out diagnostic.json
~~~

Verify `diagnostic.prefixSha256` is equal across all four traces. Inspect `firstMismatch` within the forced history and `finalRow` as winner token, winner logit, runner-up token and runner-up logit. Confirm the two original shapes reproduce the source logits before interpreting crossed results. A change under a different final width with identical earlier history implicates batch-dependent arithmetic. A change under different histories with an identical final batch implicates accumulated state. Neither result alone attributes the difference to a specific GPU or kernel.

## Quality checks

Run `node tools/gpu-quality.mjs four.json adaptive.json` on free-generation reports from the extended Northport fixture. Exit status 1 indicates failed quality gates. Review the per-check counts. Coverage and truncation are separate. Format checks are specific to the English handover instructions. The copy detector checks contiguous normalized matches of 24 source words or 10 instruction words. The repetition gate flags exact spans of at least 128 tokens or at least 30% repeated 16-token windows over a minimum of 64 windows. The gates are heuristics. Compare speed on like-for-like outputs and report any repetition or instruction failures alongside throughput.

## Analyze proposals on saved text

~~~powershell
node tools/gpu-draft-opportunities.mjs fixed.json adaptive.json
node tools/gpu-draft-opportunities.mjs --through 2285 adaptive.json
~~~

The analyzer measures the share of proposal attempts that contribute at each position, including skipped suffixes. It calculates the break-even cost of the next proposal from the observed milliseconds per committed token. It also scores two possible changes against recorded text. One shortens drafts when an earlier logit gap is small. The other finds two previous disjoint matches of the last four output tokens and proposes four to seven tokens when both continuations agree. These are offline opportunities. Changing a batch can alter target logits, later proposals and the answer. Test such changes live with full target verification.
