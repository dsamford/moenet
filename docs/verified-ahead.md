# Verified history extension for a seven-slot GPU session

`--draft extend` is an experimental coordinator policy for a single
verification batch. It sends up to three additional guesses in
the same WAN verification batch as four MTP guesses. Only one generation
batch is in flight at a time. Prefill still uses the normal pipeline.

Use a rebuilt Windows decoder that advertises `extendPolicyVersion: 1`.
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
output for the most recent matching key followed by three tokens. The
entire older span must precede the two known tokens of the query. Prompt
text, earlier sessions and rejected drafts cannot provide continuations.
A miss, an MTP end token or fewer than eight output positions left keeps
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

The coordinator JSON records `steps[].extendProposed` (zero or three)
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

## Live WAN trial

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
