# Four sequential RPCs for all 28 Nano expert layers

The [version 3 layout and lossless codec](compact.md) keep the same execution boundaries and eliminate replicated target weights. This guide covers the original version 2 layout.

[Measurements](../results/segments.md) · [Graph patch](../runtime/wan/segment-graph.mjs) · [Segment worker](../runtime/wan/segment.cpp) · [Protocol](../runtime/wan/network.mjs) · [Comparison](../tools/segments.mjs)

## Boundary placement

Mistral 5 Nano's routed expert results feed subsequent blocks. The coordinator cannot calculate the next exact expert input before the previous result is available. The version 1 split sends the 768-wide latent, ten selected expert IDs and ten weights per row for every routed block. It retains attention, routing, shared branches, recurrent state and residuals at the coordinator. With all routed blocks remote, every prefill microbatch and target verification pass requires 28 sequential RPCs.

The version 2 split changes where those dependencies execute. It runs a continuous range of the **original trunk graph** in each worker. The coordinator sends all three 3,072-wide residual streams. Each worker computes the assigned attention or recurrent updates, dense layers, routes, selected experts, shared branches and residual mixing in their original order. It returns the updated streams before the next segment starts. One ordered sweep now needs four RPCs. No intermediate result is estimated or cached across different prompts.

| Executor | Global block IDs | Routed IDs |
|---|---|---|
| Coordinator | 0–2 | None |
| Segment 0 | 3–10 | 3, 4, 5, 7, 8, 9, 10 |
| Coordinator | 11 | None |
| Segment 1 | 12–19 | 12, 13, 14, 15, 17, 18, 19 |
| Segment 2 | 20–28 | 20, 22, 23, 24, 25, 27, 28 |
| Segment 3 | 29–37 | 29, 30, 32, 33, 34, 36, 37 |
| Coordinator | 38–39 | None |

The tokenizer, token embeddings, final projection, token selection and separate MTP block 40 stay on the coordinator. The [reversible patch](../runtime/wan/patch.mjs) checks the pinned llama.cpp source before injecting the segment hooks. The graph retains the global layer numbering and the full hybrid memory topology. On the coordinator it keeps mandatory KV index inputs allocated even when the associated work moves off the machine. A worker consumes residuals through a custom input and captures them before the final model readout. Its dummy token IDs satisfy the batch API and never supply model embeddings. Exactly one feed and one capture must occur in a synchronized worker batch.

### Weights, memory and device selection

Each segment GGUF carries only its seven routed expert pairs and a copy of the non-routed spine. This first implementation replicates the spine to reuse the standard Nano loader and cache geometry. Only the owned span executes on that worker. An artifact contains 1,006 tensors, compared with 992 in the coordinator spine. The original 1,048-tensor target file is unnecessary during distributed execution. Export checks all files against the source and verifies their digests. Keep the Mistral license next to the files.

Each worker runs one dedicated native process per connected session. CPU is the reference path. The same protocol accepts explicit per-host Vulkan device IDs and the local harness supports mixed AMD and NVIDIA selection. A Vulkan device must fit the segment and working memory. GPU arithmetic and cross-vendor parity require their own measurements. `--budget-gib` checks assigned weight files per logical host, including the head on the coordinator. It does not constrain KV, temporary buffers, process overhead or physical memory.

### Protocol and rollback

The TLS deployment handshake distinguishes a segment (`MNS1`) from a single-block bank (`MNP1`). It binds a peer to a device, exact block set and GGUF digest. A segment request and response use a 16-byte little-endian header and an identical payload shape.

| Offset | Encoding | Meaning |
|---:|---|---|
| 0 | Four ASCII bytes | MSG1 |
| 4 | uint32 | Increasing global RPC sequence |
| 8 | uint32 | First routed block of this span |
| 12 | uint16 | Rows, from 1 to 64 |
| 14 | uint16 | Retained token position before this batch |
| 16 | FP32 | Three streams per embedding coordinate, 3,072 coordinates per row, stream index fastest |

A worker checks that the position plus batch size fits the 1,024-position context. A zero position starts a new prompt and clears memory. For continuing requests the worker may advance from its previous end or discard up to three speculative tail rows while retaining at least the pending input. It checks the resulting memory position before decoding. The response must echo the exact request header. Invalid frames, nonfinite values, unexpected positions and broken connections abort processing.

The same [responsive controller](responsive-mtp.md) drafts and the target verifies in both placements. After a rejection the coordinator trims its own state and updates the head using the accepted prefix and pending input. The next request header carries the new committed position to all four workers. Each worker trims its attention, indexer and recurrent state before consuming any new rows. This avoids a separate rollback RPC. The correction becomes the next pending input. At a terminal stop the next request begins with a clear. The independent probe forces acceptance lengths zero through three and tests the subsequent tokens and logits.

### What changes on the link

The header is paid per RPC in each direction. Numbers below exclude those headers, TLS and transport framing.

| Per evaluated row across a full pass | 28 RPCs | 4 RPCs |
|---|---:|---:|
| Upload bytes | 88,256 | 147,456 |
| Download bytes | 86,016 | 147,456 |
| Both directions | 174,272 | 294,912 |

For a uniform path with RTT R the propagation saving per pass is 24 × R. For each row the additional transfer time is 8 × (59,200 / upload rate + 61,440 / download rate), using bits per second. Header savings are small. Long prefill can be slower on constrained uploads even when decoding is faster. The controller prices the initial pass and each extra row using the actual frame sizes and the appropriate number of calls on each worker path. Its acceptance rule and timing updates are unchanged.

For `surge` the extra RTT per call is 20 ms on decode passes 7–14. The unannounced increment is 560 ms per pass on the bank layout and 80 ms on segments. The same responsive controller has a 120 ms minimum reset threshold, so the smaller change can be absorbed by the rolling estimator without a reset. The trial uses real worker computation and mutual TLS with simulated delays on loopback. It does not measure Internet packet loss, congestion or independent host performance.

### Privacy and availability

Use public data and trusted workers for this experiment. Transport encryption protects the links. A segment sees full hidden streams, local routing decisions, retained positions, timing and its portion of the session's attention and recurrent state. Although explicit top-k routes leave the wire, these workers receive more information than the stateless banks. State remains until a new request clears it or the session ends. The prototype makes no prompt-confidentiality guarantee against operators. Retain the original bank layout when offloading session state is unacceptable.

A worker failure invalidates the session. Restart from the prompt on a healthy set of workers. Transparent live migration would need a verified state checkpoint or deterministic replay of the committed prefix. This version performs neither automatically.

## Reproduction

Use the [Windows prerequisites, pinned Nano files and 28-block bank layout](learned-drafting.md#reproduce). Use fresh result paths. Export the new segments once into a new cache directory with approximately 41 GB free.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$banks = Join-Path $cache 'phase0\28'
$segments = Join-Path $cache 'phase0\segments4'
if (-not (Test-Path (Join-Path $segments 'manifest.json'))) {
    node runtime/wan/split.mjs --model $target --dir $segments --count 28 --workers 4 --segments
    if ($LASTEXITCODE -ne 0) { throw 'Segment export failed' }
}
$local = 'results/local/segments-local.json'
$bank = 'results/local/segments-bank.json'
$span = 'results/local/segments-wan.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/responsive-prompts.json', '--probe-recovery')
node runtime/wan/suite.mjs @trial --model $target --widths 0,responsive --out $local
if ($LASTEXITCODE -ne 0) { throw 'Local control failed' }
$wan = @('--devices', 'CPU', '--widths', 'responsive', '--control', $local, '--links', 'residential,cable,gig8,surge')
node runtime/wan/suite.mjs @trial @wan --dir $segments --out $span
if ($LASTEXITCODE -ne 0) { throw 'Segment verification failed' }
node runtime/wan/suite.mjs @trial @wan --dir $banks --out $bank
if ($LASTEXITCODE -ne 0) { throw 'Bank verification failed' }
node tools/spec-check.mjs $local $bank $span
node tools/segments.mjs $local $bank $span
node tools/segments.mjs $local $bank $span --links
~~~

For the separate two-batch prefill check, use fresh output names, substitute `tools/segments-prefill.json` and `--tokens 32` in the shared arguments and select only `--links surge`. Run the local and segment commands, then pass those two JSON files to `node tools/spec-check.mjs`. This check has no 28-call comparison.

For independent operators follow the [peer deployment instructions](speculation.md#run-on-independently-managed-hosts). Use the corresponding `segment-N.gguf` file, pass `--segment` and its exact seven routed IDs to each `peer.mjs` worker, and use the segment directory on the coordinator. Replace `--links` and its argument with `--peers PEERS.json --net-paths ESTIMATES.json`. Each worker needs its own credentials and operator agreement to hold session state. Physical paths receive no synthetic delay.

Run `npm run segments:check`, `npm run segments:summary`, `npm run segments:links` and `npm test` to validate the archived measurements without downloading weights. The optional link sweep is a fixed-batch estimate of propagation and serialization. The empirical measurements come from the two live WAN runs.
