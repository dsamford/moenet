# Verified history extension for a seven-slot GPU session

`--draft extend` is an experimental coordinator policy for a single
verification batch. It sends up to three additional guesses in
the same WAN verification batch as four MTP guesses. Only one generation
batch is in flight at a time. Prefill still uses the normal pipeline.

Use a rebuilt Windows decoder that advertises `extendPolicyVersion: 2`.
Both sites need the seven-slot rollback window. The Linux worker uses its
ordinary segment messages. No new worker-side command or model file is
required. The registered command below assumes a cached resident worker
with the remote head return enabled. Replace `CODE` with its enrollment.

```powershell
node tools/gpu-cli.mjs run CODE --tokens 16384 --output-tokens 4096 --extended-handover --pipeline 12 --rows 16 --return head --wan-format int8 --draft extend --out results/local/extend.json
```

## How verification works

The decoder joins the last two emitted tokens and the four MTP guesses
into a six-token key. It searches the same request's previously emitted
output for up to two disjoint occurrences followed by three tokens. Each
older span must precede the two known tokens of the query. Only committed
outputs from this request are eligible. Version 2 compares up to eight
more tokens on the left. A single occurrence needs at least one matching
left token. With two, the longer context wins. If both match equally,
only the common prefix of their continuations is proposed. An empty
match, an MTP end token or fewer than eight output positions left keeps
the original MTP proposals, shortened at the output cap.

The target scores the pending token and all proposals in order. It emits
only the matching prefix plus its correction or bonus, stopping at the
output cap or end token. An early miss discards the remaining MTP and
history guesses together. The next request starts at the committed
position. The maximum rollback is seven rows, leaving at least one row
of the current batch. To overlap separate batches, start a session with
[send-ahead execution](gpu-depth-experiments.md#sending-ahead-of-the-reply)
using `--draft ahead`. Both sites must support that protocol.

## Reading results

The coordinator JSON records `steps[].extendProposed` (zero through three)
and `steps[].extendAccepted` (zero through the number proposed).
`proposals` includes both sources in order. Confidence `gaps` and native
CUDA MTP projection counts cover only the MTP portion. The decoder
independently reconstructs the extension and validates the accepted
prefix, correction, timing and rollback evidence.

Compare with `--draft fixed-4` on the same warm route, input, cap and
link format. Inspect `decodeSweeps`, output tokens per round, actual
traffic, generation rate and quality. Extra accepted proposals do not
translate directly into saved round trips because later batch boundaries
change. Wider batches can also change close model choices through
floating-point rounding. Use a forced-prefix test for numerical diagnosis.

## Paired version 2 trial

Use the source checkout, a CUDA coordinator with native Q8 draft kernels,
overlap enabled and a verified, resident Linux HIP pair. After connecting,
start the driver in a separate shell. Use a fresh directory for each run.

```powershell
node tools/history-trial.mjs --worker CODE --out results/local/paired --cases original,handover-briefs,stock-json,python-tests,spanish-routing,brief-facts,ledger,python,revision,unknown,brief-facts-2,brief-facts-3,brief-facts-4
node tools/history-trial.mjs --score results/local/paired
```

The driver excludes a 256-token primer, then alternates the first policy.
Every request uses a 16,384-token prompt, INT8, a head return, 16 rows and
pipeline 12. The four short controls have a 64-token cap. Other prompts
stop at EOS or 4,096 tokens. The audit checks every batch, the negotiated
layer coverage, per-round acceptance, traffic, output grading and session
identity. Only use `--resume` with the same options while the original
decoder is still resident. It audits the entire completed prefix and
refuses to overwrite evidence.

The original 48 dispatches would require at least 4,800 words. Keep that
prompt as a stress case. The revised prompt adds instruction controls and
requests twelve dispatches at a time. The brief-facts series separately
tests extraction of every source field for all four pages. A deterministic
renderer can format a validated extraction. Never include a rendered
page or a hand-corrected answer as a passing model output.

For an unsplit reference, create a local JSON array with one object per
case. Use `name`, `prompt` (the exact `inputs.check` returned by
`fixture(name,4096)` in the trial module), `promptTokens` (16384) and
`outputTokens` (4096). Run this on a free GPU, outside the WAN session.

```powershell
node tools/local-original.mjs --plan prompts.json --out results/local/original --load-mode none --batch 512 --cpu-moe 27 --threads 12
```

The local control uses the original GGUF, greedy decoding, Vulkan and
CPU offload. It is a quality reference. Different kernels, grouping and
rounding preclude attributing isolated token changes to transport alone.

### Separating model and presentation errors

The immutable raw scores drive the primary comparison. Use these offline
checks to investigate a failure. They do not edit any session evidence.

```powershell
node tools/nano-answer.mjs results/local/paired
node tools/handover-rescore.mjs results/local/paired/handover-briefs-extend.json results/local/original/handover-briefs.json
node tools/brief-recovery.mjs --recover-label --input results/local/original/brief-facts.json --out results/local/original/label-audit.json
```

* The first command decodes the answer span from stored token IDs with the
  digest-checked Nano vocabulary. Only complete instruction responses are
  eligible. It checks the raw text, distinguishes paired controls from a
  closing control on its own, and reports both scores. A text string that
  resembles a control token cannot truncate an answer. This diagnostic
  does not change what the deployed decoder emits.
* The second command checks numbered headings, spoken clocks and radio
  actions independently. A recognized readback can still contain a
  contradiction. This diagnostic leaves the original word counts intact.
* The third is an opt-in local-original diagnostic. It requires an
  independently verified model receipt, a matching tokenization and
  exactly one unambiguous internal spelling error in a field label.
  All values and sentences must agree with the pinned source. It writes
  a separate derived page marked as generated by the renderer. A raw
  failure stays a failure. This fixture-specific procedure cannot
  establish instruction following on other prompts.

## Earlier live WAN trial with version 1

This source experiment used Mistral 5 Nano MXFP4, a Windows RTX 5090
with a CUDA coordinator and native Q8 draft kernels, and two Linux R9700s
with HIP workers. Automatic placement assigned 9, 9 and 10 layers. The
same resident session ran all four measurements with INT8 WAN transport,
remote head return, 16 rows and pipeline depth 12. Each used the extended
handover fixture with 16,384 input tokens and 4,096 output tokens. Link
probes at the ends of the runs measured 43.9 to 44.2 ms RTT.

| Policy in run order | Generation tok/s | Verification round trips | Generation MB |
|---|---:|---:|---:|
| Fixed-4 A | 39.13 | 1,188 | 82.10 |
| Extend A | 43.20 | 1,107 | 84.28 |
| Fixed-4 B | 40.63 | 1,188 | 82.10 |
| Extend B | 41.47 | 1,107 | 84.28 |

After excluding warm-up and the primer, generation covered 4,095 tokens
per run because prefill produced the first token. Combined throughput
rose from 39.86 to 42.32 tok/s (+6.15%). Extension accepted 323 of 579
extra proposals per run and saved 81 round trips. It increased generation
traffic by 2.66%, measured as application bytes in both directions.
This is one prompt on one live route. Load varied and fixed-4 ran first
in both pairs.

Repeats within each policy matched all tokens and logits hashes. Across
policies only 13 token positions changed, all in one dispatch. Recovery,
copying, contradiction and repetition checks passed. Both policies failed
instruction compliance with only 8 of 29 briefs in the requested length
range, no compliant paragraph breaks and two unsupported no-action claims.
Both hit the output cap during dispatch 30. Keep fixed-4 as the default
pending broader free-generation tests.

### Separate send-ahead diagnosis

On the same fixture, [forced-prefix replay](gpu-depth-experiments.md#isolate-a-send-ahead-difference)
reproduced the first 17 predictions and hashes of each source. At output
17 fixed-4 chose the digit 2 and send-ahead chose 1. Single-row replay
matched send-ahead on every hash. Swapping the grouping after input 11
never changed the winner when the earlier history was held fixed.

With the other inputs grouped identically, putting inputs 8 through 11
in a five-row batch keeping four changed the first affected hash at output
9 and flipped the decision compared with a four-row batch keeping four.
Changing just the discarded fifth input had no effect. Fully retained
batches of 5, 5, 5 and 1 also picked 2 while single-row batches picked 1.
Batch grouping alone can therefore reproduce a change without concurrent
execution or rollback. These tests do not identify a specific layer or
kernel. Use free-generation reports to assess answer quality.
