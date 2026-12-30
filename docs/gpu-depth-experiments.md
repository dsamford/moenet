# GPU depth and numerical replay experiments

See [cost-based adaptive depth](wan-cost.md) for the experimental `--draft cost` option and [GPU telemetry](gpu-telemetry.md) for prefill and worker timings.

The Windows coordinator controls drafting. The default in this tree is fixed-4 for a seven-slot worker. Published alpha.12 binaries need an explicit `--draft fixed-4` to match it. An alpha.10 Linux worker already understands the seven-proposal rollback window and 12 in-flight prompt batches. Keep both R9700s in a single resident session and use a coordinator built from this tree. The published alpha.10 Windows executable only supports the original `fixed` and `adaptive` choices.

## Paired requests

Hold prompt, pipeline, row count, warm-up, placement and sampling constant. Use one code for both Linux cards. The first command primes the resident route. Wait for `list` to show `resident` and the completed request count after each submission. Substitute the enrolled worker ID for CODE and save to new output files.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --pipeline 12 --draft fixed-4 --out prime.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --draft fixed-4 --out four.json
~~~

Repeat the measured request with `fixed-3`, `fixed-5`, `fixed-6`, `fixed-7`, `adaptive`, `cost`, `marginal`, `history` or `extend`. Use `release CODE` after the last report. All these choices share a seven-slot session. The legacy `fixed` reserves only three slots and needs its own session. Validate the report's draft policy, depth histogram, layer counts, model and prompt hashes, decoder PID, residency and transfer status. A fixed draft may shorten near an end token or the output cap. Prompt pipelining and generation depth are independent.

The `marginal` controller samples adjacent widths and estimates the incremental target cost from consecutive sweeps within a 64-round window. It uses pooled adjacent observations on sparse edges, a conservative starting estimate, and recent draft and committed-token times. With float32 transport, one extra row adds 36 KiB outbound and 36 KiB back with full returns or 12 KiB back with head returns. The starting cost scales with this total. Target time already includes transmission and Linux execution. Charging transfer again would double count that cost. Occasional neighboring probes refresh the estimates. The report's `costByDepth` shows whole-request medians and signed differences, which can reflect workload and link variation. They are descriptive measurements. See [two-site telemetry](gpu-telemetry.md) for separating Windows and Linux times.

## Varying the link format

On a registered internet route use `--wan-format int8:bf16` for INT8 prompt batches and BF16 verification batches. For local links use `--lan-format`. The worker must support both formats. Compare against single-format runs of `float32`, `bf16` and `int8`. The coordinator saves `linkFormat` and, for mixed runs, `prefillFormat` and `decodeFormat`. Depth cost estimates use the verification format. Run the [paired quality suite](gpu-quality-suite.md) to score varied public cases on the same hardware.

## Verified history drafting

`--draft history` uses the marginal controller unless two disjoint earlier matches for the current four-token suffix agree on at least four following tokens. It proposes up to seven from that shared continuation. Lookup reads only this request's committed output and reserves room for a target correction or bonus. No prompt, discarded proposal or earlier request supplies lookup text. A lookup skips the MTP prediction step. The same target still verifies the whole proposed batch, commits through the first correction, trims unused state and updates MTP from verified hidden rows. The report records `source` and `lookupUs`. Only MTP rounds update the MTP controller. Higher acceptance can accompany undesirable repetition, so compare quality alongside speed. See the [four-way comparison](gpu-return-comparison.md).

[Verified history extension](verified-ahead.md) uses `--draft extend` to add up to three previously verified tokens after four MTP proposals in one batch. Every proposed token is verified by the target again.

## Sending ahead of the reply

> **Experimental and off by default.** In one live trial it generated about 6% faster than `fixed-4`, but both send-ahead outputs failed copying and repetition checks. Without a long round trip it is much slower. See [what is not tested](#not-tested).

Normally the coordinator drafts, sends one batch and waits. Over the internet that wait costs a full round trip per batch. `--draft ahead` keeps going. The MTP head drafts on from its own predicted state, and the next batch leaves before the previous reply is back.

### Switching it on

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --draft ahead --out ahead.json
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --draft ahead-1-4 --out ahead-1-4.json
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --draft fixed-4 --out fixed.json
~~~

Both sites need a matching build with send-ahead support. A worker without it refuses an ahead session. Sessions started without it keep their existing wire format.

In a resident session, start with `--draft ahead` to reserve the extra rollback states. The same session accepts `fixed-3` through `fixed-7`, `cost`, `marginal`, `history` and `extend` without a reload. Omitting `--draft` in that session selects the default ahead pattern again. Release the route before switching to plain `adaptive` or legacy `fixed`, or before enabling send-ahead on a route that started without it.

`ahead-FIRST-NEXT` sets the pattern. The first batch of a chain holds the last confirmed token and FIRST guesses, each later one NEXT guesses more. Plain `ahead` means `ahead-1-2`. FIRST and NEXT together can be at most 7, because no more than seven guesses may be unconfirmed. Up to four batches are under way, fewer with a smaller `--pipeline`, which must be at least 2.

### How it works

Each reply confirms the guesses of its own batch and the first guess of the next one. At the first wrong guess the target's token is used, every later batch is thrown away and a new chain starts. No token is emitted before the target has confirmed it.

Workers still compute discarded batches because a cancellation would travel behind them on the same connection. The coordinator reads and drops their replies. Sending ahead therefore costs extra upload and GPU work.

The pattern, pipeline depth and tokens determine batch grouping. The two repeats below reproduced the same hashes within each policy. Another pattern or policy groups the rows differently. On a GPU that can change the last bits of a logit, exactly as another draft length does.

### Rollback over several batches

A wrong guess can lie several batches back, but llama.cpp keeps the recurrent state it needs for a rollback only for its latest batch.

- **Coordinator's first blocks and Vulkan workers.** `runtime/wan/state-ring.hpp` saves the recurrent state after each short batch, up to three copies. When a batch starts at an earlier position, the worker loads the matching copy, or uses llama.cpp's own rollback within the latest batch. Attention rows are addressed by position and need no copy. The plan counts this memory.
- **HIP, CUDA and SYCL workers.** Their rollback window already spans batches, so they need no copies and no extra memory.
- **Coordinator's last blocks.** They never compute a thrown-away batch, so they go back within one batch only.
- **MTP head.** It keeps its draft rows until the chain ends. Then it drops them all and computes the confirmed rows again from the target's states.

A position outside the kept batches stops the run with an error.

### Measured

**Live, over the internet.** Windows coordinator on an RTX 5090 with CUDA for its layers and the draft model, two R9700s with HIP workers, int8 expert inputs and `--wan-format int8` in every run. The extended handover used 16,384 prompt and 4,096 output tokens, 16 prefill rows, pipeline depth 12 and head returns. After a primer, the policies alternated twice. Speeds are generation tokens per second. Acceptance percentages use all retained rounds as the denominator.

| Policy | Run 1 | Run 2 | Mean | Data per request, both ways | Rounds accepting at least 1, 2, 3, 4 guesses |
|---|---:|---:|---:|---:|---|
| `fixed-4` | 39.7 | 39.0 | 39.3 | 309 MB | 92%, 76%, 51%, 27% |
| `ahead-1-2` | 42.4 | 41.0 | **41.7** | 381 MB | 74%, 54% |

Generation was about 6% faster. Total traffic rose 23%, and generation traffic alone rose 88% (82.1 to 154.2 MB). Each `ahead` request transmitted 5,573 generation batches. It used 2,351 replies, 1,077 of them with a wrong guess, and discarded 3,222 batches.

**Quality fell on this prompt.** All four runs completed but failed instruction compliance. Both send-ahead runs also failed prompt copying and repetition checks, with no complete readbacks versus 29 for fixed-4. Each policy produced one distinct answer across its two runs. The first different choice was at output 17. [Forced-prefix controls](verified-ahead.md#separate-send-ahead-diagnosis) reproduced it without concurrency. Keep fixed-4 as the default.

**Lab.** On two R9700s, with a Linux coordinator using Vulkan on the first one and a simulated round trip of 42 ms at 265 Mbit/s. Greedy chat answers of up to 300 tokens, **one run each** on a busy machine. Speeds are in tokens per second.

| Workers | Prompts | `fixed-3` | `adaptive` | `ahead-1-2` | `ahead-1-4` | `ahead-3-3` |
|---|---:|---:|---:|---:|---:|---:|
| HIP | 7 | 29.9 | 25.9 | **31.8** | 29.4 | 29.6 |
| Vulkan | 2 | 24.3 | | **27.7** | | 24.5 |
| HIP, no added delay | 2 | **72.5** | | 47.3 | | |

- Against `fixed-3` with HIP workers, `ahead-1-2` gained 6% overall and between -1% and +14% per prompt. `fixed-4` was not part of this comparison.
- It gained most where few guesses are right. It computed 3.6 rows per token instead of 1.6.
- All settings gave the same tokens. Logit hashes differed only at the last token of some answers, where the final batch had another number of rows.

### Not tested

- Different kinds of text over a real internet route. The live trial used one.
- Sampling. Every run was greedy.
- SYCL workers in a session that sends ahead, and CUDA workers on the far side of the link.
- A route with noticeable packet loss or a slow upload. Both could cost more here than with waiting.
- The link format `bf16` together with sending ahead. The live trial used `int8`, the lab `float32`.

### In the report

`sendAhead` records the pattern, used batches, discarded batches and discarded rows. Each step gives `batch` (one-based across prefill and generation), `ahead` (`none`, `used` or `discarded`) and `discarded` (batches thrown away just before it). The coordinator records the physical input width in `rows` and new projections in `mtpDrafted`. Steps overlap, so their parts do not add up to `ms`.

### Update a Linux native worker from source

After the resident session releases the GPUs, stop the old supervisor and its reconnect loop. In an existing Linux source checkout on main with Node 22+, a C++17 compiler and the HIP runtime already configured, run the following commands. The update replaces only the native segment executable in the source cache. It keeps the HIP library, model shards and enrollment.

~~~bash
git pull --ff-only origin main
bash runtime/backend/update-linux-worker.sh
node tools/gpu-cli.mjs inventory
~~~

For the two-card R9700 trial, confirm both cards have the HIP matrix path and match the Vulkan PCI addresses. Restart the supervisor from the same checkout. The published alpha.12 launcher uses its own bundled executables.

~~~bash
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 node tools/gpu-cli.mjs --worker \
  --profile mxfp4 --backend native --experts int8 \
  --allow-inference --cache-only --resident --tail
~~~

On Windows check that the enrolled worker reports `limits.ahead` as true and its status is ready. Start a fresh resident session with `--draft ahead` to reserve the rollback window. Then switch to `--draft fixed-4` and back for a comparison on the same placement. Rebuild the Windows coordinator and worker from the matching sources when upgrading from a pre-send-ahead version.

## Replay a target decision

The replay input records every retained token and the discarded suffix in each sweep. The target recomputes logits from that tape with a clean cache. A later batch always starts from the recorded pending token even if a prediction disagrees. This measures the numerical effect of a given history without treating forced text as generated output. Replays have a distinct report kind, predictions, logits hashes and top-two scores. They omit quality and generation rates.

For example, when two reports share the first 21 output tokens and have an aligned final sweep, run all four combinations of `--history` and `--tail`. The history supplies earlier batches. The tail supplies the final proposals and width. Keep the same model and fixture. The output count for the diagnostic is one plus the input prefix length. The extended handover fixture requires an output count above 16.

~~~powershell
node tools/gpu-replay.mjs --history fixed.json --tail adaptive.json --prefix 21 --out tape.json
.\moenet.cmd run CODE --tokens 16384 --extended-handover --output-tokens 22 --pipeline 12 --replay-prefix tape.json --out diagnostic.json
~~~

Verify `diagnostic.prefixSha256` is equal across all four traces. Inspect `firstMismatch` within the forced history and `finalRow` as winner token, winner logit, runner-up token and runner-up logit. Confirm the two original shapes reproduce the source logits before interpreting crossed results. A change under a different final width with identical earlier history implicates batch-dependent arithmetic. A change under different histories with an identical final batch implicates accumulated state. Neither result alone attributes the difference to a specific GPU or kernel.

## Isolate a send-ahead difference

For a first different choice at output 17, force 16 inputs. Choose a common
committed boundary (11 here) so that either schedule can supply the rest.
Use free-generation reports from one route and the same coordinator build.
The tape keeps the proposals actually in each consumed batch. A look-ahead
guess for the next batch is excluded, as are abandoned in-flight batches.
This isolates the verified target path. The replay does not reproduce the
timing of speculative work.

~~~powershell
$sources = @{ F = 'fixed.json'; A = 'ahead.json' }
foreach ($pair in 'FF','AA','FA','AF') {
  $history = $sources[$pair.Substring(0,1)]
  $tail = $sources[$pair.Substring(1,1)]
  node tools/gpu-replay.mjs --history $history --tail $tail --prefix 16 --split-at 11 --out "$pair.tape.json"
  if ($LASTEXITCODE) { throw 'Tape creation failed' }
  node tools/gpu-cli.mjs run CODE --tokens 16384 --extended-handover --output-tokens 17 --pipeline 12 --rows 16 --return head --wan-format int8 --replay-prefix "$pair.tape.json" --out "$pair.json"
  if ($LASTEXITCODE) { throw 'Replay request failed' }
  # Wait for the report before reusing the resident worker.
  $deadline = (Get-Date).AddMinutes(10)
  do {
    Start-Sleep -Seconds 2
    $state = node tools/gpu-cli.mjs list | ConvertFrom-Json
    $worker = $state.workers | Where-Object id -eq 'CODE'
    if (!$worker -or (Get-Date) -gt $deadline) { throw 'Check worker connection and last report' }
  } until ($worker.status -eq 'resident' -and (Test-Path "$pair.json"))
}
node tools/gpu-replay-compare.mjs --split-at 11 fixed.json ahead.json FF.json AA.json FA.json AF.json
~~~

Replace both instances of `CODE` with the worker enrollment. Use fresh output paths.
Require both controls to match all source predictions and hashes, including
output 17. Then compare FF with FA and AF with AA to test the later grouping.
Compare FF with AF and FA with AA to test earlier history. A single-row
control helps check whether speculative execution is necessary to reproduce
the decision. Never use forced tokens to score answer quality.

## Quality checks

Run `node tools/gpu-quality.mjs four.json adaptive.json` on free-generation reports from the extended Northport fixture. Exit status 1 indicates failed quality gates. Review the per-check counts. Coverage and truncation are separate. Format checks are specific to the English handover instructions. The copy detector checks contiguous normalized matches of 24 source words or 10 instruction words. The repetition gate flags exact spans of at least 128 tokens or at least 30% repeated 16-token windows over a minimum of 64 windows. The gates are heuristics. Compare speed on like-for-like outputs and report any repetition or instruction failures alongside throughput.

## Analyze proposals on saved text

~~~powershell
node tools/gpu-draft-opportunities.mjs fixed.json adaptive.json
node tools/gpu-draft-opportunities.mjs --through 2285 adaptive.json
~~~

The analyzer measures the share of proposal attempts that contribute at each position, including skipped suffixes. It calculates the break-even cost of the next proposal from the observed milliseconds per committed token. It also scores two possible changes against recorded text. One shortens drafts when an earlier logit gap is small. The other finds two previous disjoint matches of the last four output tokens and proposes four to seven tokens when both continuations agree. These are offline opportunities. Changing a batch can alter target logits, later proposals and the answer. Test such changes live with full target verification.
