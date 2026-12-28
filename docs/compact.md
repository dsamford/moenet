# Compact Nano segments with lossless FP32 transport

[Benchmark](../results/compact.md) · [Splitter](../runtime/wan/split.mjs) · [Native loader patch](../runtime/wan/compact-loader.mjs) · [Codec](../runtime/wan/residual.mjs) · [Audit](../tools/compact.mjs)

The [four-segment execution graph](segments.md) and [responsive MTP](responsive-mtp.md) keep their layer boundaries, speculative verification and rollback behavior. This experiment changes two independent settings. Version 3 of the placement manifest assigns each original weight tensor to one file. The optional `exp-zstd` codec reduces the size of residuals sent between the coordinator and segment workers. It works with version 2 or 3. Without the flag, the wire format stays raw.

## Owning the weights once

The pinned Nano 95B A7B Preview target has 1,048 tensors in the original GGUF. The old segmented layout put 992 non-expert tensors in the coordinator and copied them to every worker. The new splitter reads the global block ID on **every** tensor and assigns that complete block to its executor. This includes dense blocks, attention, routing, recurrent parameters, norms, shared experts, hyperconnections and the routed projections.

| File | Trunk blocks | Target tensors |
|---|---|---:|
| spine.gguf | 0–2, 11, 38–39 and global tensors | 118 |
| segment-0.gguf | 3–10 | 225 |
| segment-1.gguf | 12–19 | 225 |
| segment-2.gguf | 20–28 | 240 |
| segment-3.gguf | 29–37 | 240 |

The coordinator retains token embeddings, final readout, normalization and logits. Its separate MXFP4 prediction head stays local. The v3 exporter checks unique ownership, count and byte coverage, preserves tensor order and quantized payloads, validates the pinned source digest and re-reads every output for verification. Each independently loadable file has its own GGUF header, tensor table and shared model metadata, including the tokenizer. Those small metadata copies remain. No target tensor is duplicated.

The native loader skips unowned layers only for compact target contexts. A worker without block 0 would otherwise look like a draft-only checkpoint to the stock loader. It bypasses that inference, omits the unused global embeddings and readout and captures its final residuals before the output projection. The separate MTP file retains its normal loader path. Global block numbers, the 1,024-position context, hybrid memory topology and maximum three-row rollback window are unchanged. Weight reduction does not remove KV and recurrent caches or guarantee a particular peak memory footprint.

## Lossless residual transport

A native MSG1 frame still has a 16-byte header followed by 9,216 FP32 values per row. For each 32-bit word, one byte holds the eight exponent bits. Three other bytes hold the sign and all 23 fraction bits. These are integer bit operations on the little-endian source bytes. There is no arithmetic on the float values. The 24-bit part stays verbatim after repacking, and Zstandard level 1 compresses the exponent bytes independently for each message.

The peer handshake binds the segment's device, routed IDs, weight digest, placement version and codec choice before any tensors are exchanged. The compressed envelope is used on the actual peer stream in both directions. Native binaries continue to read and write raw MSG1.

| Offset | Size | Content |
|---|---:|---|
| 0 | 16 bytes | Unmodified MSG1 header with sequence, segment, position and row count |
| 16 | 4 bytes | Little-endian stored body length |
| 20 | 4 bytes | CRC32 of the original FP32 payload |
| 24 | Variable | Compressed exponent bytes followed by the three-byte lanes, or the original body when compression cannot shorten it |

For N FP32 values a compressed body has more than 3N and fewer than 4N bytes. Exactly 4N signals raw fallback. The eight extra header bytes still apply in fallback. A receiver checks the length against the original row count before reading it, bounds the decompression window and output, verifies the exact exponent count, restores the words and checks the CRC. The existing inference path also rejects nonfinite values. CRC is an accidental-corruption check. Mutual TLS protects transport, and local greedy verification checks model output in the lab.

This scheme can save at most about 25% of the residual payload because it only compresses the exponent lane. The design avoids a persistent dictionary, cross-request compression state and numerical conversion. Prompt privacy still requires trusted operators. Workers see full streams and retain session state. Compressed lengths can also depend on input data.

## Measurement and comparison

The controller starts with the raw fallback size and the selected header length. Subsequent prices use measured times. The simulator charges each actual upload after encoding and each actual download after the worker replies. The receiver verifies the decoded raw response before returning it to the graph. Every prefill and verification sweep still makes four dependent calls over all 28 routed layers.

The report stores both directional sizes for each compressed call in order. The offline checker recalculates service, serialization and propagation budgets, including different paths per worker, prefill batches, temporary RTT changes and post-rejection positions. Initial compute priors, timing windows and prompt processing are identical in all three runs. Different timings can change responsive draft depth and total row count.

- **Original** uses v2 with replicated spine weights and raw frames.
- **Compact** uses v3 and raw frames. Comparing it with original measures the effect of the layout change in a live run.
- **Compressed** uses v3 and `--codec exp-zstd`. Compare it with compact to isolate the transport choice as closely as these timed trials permit.
- **Same-row savings** recomputes the 16-byte raw frames for the exact row widths and path assignments taken by the compressed run. This isolates bytes and serialization even when speculative decisions differ between live runs.
- **Codec time** sums local encode and decode timers. The lab also measures peer encode and decode time within peer service. Neither timer includes the simulated link delays. A real remote peer does not expose its clock.

### Reproduce on Windows

Use the [pinned engine and model prerequisites](learned-drafting.md#reproduce) and Node with built-in Zstandard and CRC32 support. The benchmark used Node 22.23.2. Keep the original license alongside the target. Export the new compact layout once into a fresh cache directory with about 27 GB free. Reuse the previous version 2 layout if present. The timing suite refuses to overwrite existing reports.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$v2 = Join-Path $cache 'phase0\segments4'
$v3 = Join-Path $cache 'phase0\compact4'
if (-not (Test-Path (Join-Path $v2 'manifest.json'))) {
    node runtime/wan/split.mjs --model $target --dir $v2 --count 28 --workers 4 --segments
    if ($LASTEXITCODE -ne 0) { throw 'Original segment export failed' }
}
if (-not (Test-Path (Join-Path $v3 'manifest.json'))) {
    node runtime/wan/split.mjs --model $target --dir $v3 --count 28 --workers 4 --compact-segments
    if ($LASTEXITCODE -ne 0) { throw 'Compact export failed' }
}
$local = 'results/local/compact-local.json'
$base = 'results/local/compact-base.json'
$raw = 'results/local/compact-raw.json'
$wire = 'results/local/compact-wire.json'
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/responsive-prompts.json', '--probe-recovery')
node runtime/wan/suite.mjs @trial --model $target --widths 0,responsive --out $local
if ($LASTEXITCODE -ne 0) { throw 'Local control failed' }
$wan = @('--devices', 'CPU', '--widths', 'responsive', '--control', $local, '--links', 'residential,cable,gig8,surge')
node runtime/wan/suite.mjs @trial @wan --dir $v3 --codec exp-zstd --out $wire
if ($LASTEXITCODE -ne 0) { throw 'Compressed run failed' }
node runtime/wan/suite.mjs @trial @wan --dir $v2 --out $base
if ($LASTEXITCODE -ne 0) { throw 'Original segment control failed' }
node runtime/wan/suite.mjs @trial @wan --dir $v3 --codec raw --out $raw
if ($LASTEXITCODE -ne 0) { throw 'Compact control failed' }
node tools/spec-check.mjs $local $base $raw $wire
node tools/compact.mjs $local $base $raw $wire
node tools/compact.mjs $local $base $raw $wire --weights
node tools/compact.mjs $local $base $raw $wire --links
~~~

For real deployments follow the [peer setup](speculation.md#run-on-independently-managed-hosts). Start each v3 worker with its own compact file, the exact seven routed IDs, `--segment --compact` and optionally `--codec exp-zstd`. Use the same codec on every worker and the coordinator. Replace simulated links with `--peers PEERS.json --net-paths ESTIMATES.json` and select explicit peer-local devices. Keep the original v2 layout available for raw baseline comparisons. Mixed GPUs need separate parity tests.

Run `npm run compact:check`, `npm run compact:summary`, `npm run compact:weights`, `npm run compact:links` and `npm test` for offline validation without model files. The optional link calculation applies uniform rates to all recorded frames and subtracts the measured encode and decode times. It holds batch sizes fixed and excludes changes in host scheduling, TLS, packetization and model execution.
