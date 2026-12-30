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
