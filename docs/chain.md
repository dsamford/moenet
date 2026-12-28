# Direct segment execution and adaptive residual compression

[Measurements and parity](../results/chain.md) · [Previous compact layout](compact.md) · [Responsive MTP](responsive-mtp.md)

The coordinator can now submit one full target batch to a chain of four workers. Each worker receives a residual, applies its own attention, recurrent and expert layers, then sends the next residual directly to its successor. Only the last worker sends activations back to the coordinator. The coordinator still embeds tokens, runs the prediction head, checks proposed tokens against the target and owns the generation decision.

## Placement

| Owner | Trunk blocks in v4 | Expert layers | Target tensors |
|---|---|---:|---:|
| Coordinator | 0–2, 38–39 and global weights | 0 | 103 |
| Worker 0 | 3–11 | 7 | 240 |
| Worker 1 | 12–19 | 7 | 225 |
| Worker 2 | 20–28 | 7 | 240 |
| Worker 3 | 29–37 | 7 | 240 |

The pinned GGUF uses 40 trunk block indices. Its 28 routed blocks are listed in [network.mjs](../runtime/wan/network.mjs). Block 11 is dense. Moving its 15 tensors from the coordinator to worker 0 gives the four workers an uninterrupted span from block 3 through 37. The last three shard hashes stay unchanged. Every one of the 1,048 target tensors still has exactly one owner. The separate prediction head stays local.

The [exporter](../runtime/wan/split.mjs) writes a v4 manifest and disjoint weight files. The [native bridge](../runtime/wan/segment-bridge.inc) enables the single span only in chain mode with compact loading. V1 expert banks, V2 replicated segments and V3 compact hub deployments remain available. V4 requires all four workers. The two extra flags are set by the runtime, independently of the user's environment.

| Protocol | Coordinator RPCs per sweep | Serial transfers | Worker executions | Expert sites |
|---|---:|---:|---:|---:|
| Compact hub, v3 | 4 | 8 | 4 | 28 |
| Direct, v4 | 1 | 5 | 4 | 28 |

A native MSG1 header carries the sequence number, first routed block, row count and retained prefix position. All four workers see the same sequence and prefix in v4. The destinations use block IDs 3, 12, 20, 29 and finally 3 for the reply. Each worker checks its own sequence and local cache position. Position zero starts a new prompt. At a rejection the next pass specifies the retained prefix, rolling back up to three rows on every worker. A disconnect or protocol error aborts the session. Starting again requires fresh state and prefill.

## Adaptive transport

Each directed link starts a fresh controller per request. A raw frame is 16 bytes plus 36,864 bytes per row, with 1–64 rows. The [sender](../runtime/wan/adaptive-wire.mjs) estimates how much serialization time it can save from the configured link rate and the observed byte reduction on that link. It compares that estimate with twice the observed encoding time per byte, which approximates both endpoints without a feedback round trip.

- Initial expected savings are 15% at a combined cost of 6 ns per input byte. At 1 Mbps, a byte takes 8,000 ns to serialize.
- After each attempt, the savings fraction and estimated codec cost update with an exponentially weighted moving average, giving the latest sample 25% weight. A bypass does no compression work. On paths of at most 300 Mbps the sender retries after 16 skips.
- A successful attempt uses MSZ1 with the [lossless exponent codec](compact.md), checked length and CRC32. If the complete encoding would be equally large or larger, the sender keeps the original MSG1 bytes and records the attempted cost. The receiver validates the bounded frame before passing the exact FP32 words to the native worker.
- The prediction-depth policy starts with raw transfer costs and observes actual target times. The codec does not change draft acceptance, the target model or the rejection rule. The measured decoder time is available in the trace even though it is unavailable to the sender at decision time.

Configured bandwidth is a prior. A change that affects only network throughput will need a new estimate if it does not also affect measured codec costs. The adaptive codec does not discover ISP capacity.

## WAN model and audit

The [lab](../runtime/wan/route-transport.mjs) connects distinct authenticated TLS 1.3 sockets and launches four native worker processes. The JavaScript endpoints share a process for timing. Receiver loops consume their own inbound socket and send their own output. The graph blocks while the frame traverses the route. The emulator adds a store-and-forward delay on each directed frame equal to its one-way propagation delay plus eight times its actual application bytes divided by the directed bit rate. This excludes packet overhead, congestion control, retransmissions and competing flows.

For a mixed residential profile the rate is the lower of sender upload and receiver download. Client paths use the configured RTT to each worker. In the absence of peer measurements, an adjacent worker pair uses the mean of those two client RTTs for its round trip. To override that assumption, supply `--paths` with the fields in [residential.json](../tools/residential.json) and an additional `interWorkerRttMs` array of three RTTs in route order. The three optional values affect only direct worker links. For uniform profiles, client upload and download match the existing suite, and peer links take the lower of the two rates. The surge adds 10 ms to each directed transfer during decode passes 7 through 14.

At a common 12 ms RTT the five directions cost 30 ms in propagation per sweep. The hub costs 48 ms. On the mixed profile, a worker with a limited uplink can still dominate serialization. Choosing nearby workers requires checking the actual peer paths as well as the coordinator links.

The [offline audit](../tools/route-check.mjs) reconstructs ordered ownership, batch sizes, committed positions, rollback, per-hop compression decisions, timing bounds and the exact transfer totals. Each `network.hops` entry contains wire bytes, encode nanoseconds and decode nanoseconds, ordered by pass and then by `network.edges`. A raw bypass has both durations zero. A failed compression attempt has a positive encode time and zero decode time. `upBytes` and `downBytes` refer to the coordinator. Add `peerBytes` to get all residual traffic.

The [comparison](../tools/chain.mjs) recomputes target parity against the local greedy reference and checks shared MTP proposal prefixes. Its time estimates hold the measured row schedule fixed. Routing savings compare raw hub costs with raw costs on the selected route. Serialization savings compare the raw and observed lengths on that route. Net savings subtract measured codec CPU time from their sum. An extra peer RTT budget divides twice the net savings by three times the number of passes. It measures how much slower all three peer RTTs could be before losing the modeled advantage over raw hub forwarding, assuming that prompts, rows and compute costs remain unchanged.

## Reproduction

Use the [pinned build and model prerequisites](learned-drafting.md#reproduce), Node with built-in Zstandard and CRC32, and OpenSSL 3. Build once after updating the graph. Allow about 27 GB for each new target layout. Existing reports are never overwritten.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$v3 = Join-Path $cache 'phase0\compact4'
$v4 = Join-Path $cache 'phase0\chain4'
if (-not (Test-Path (Join-Path $v3 'manifest.json'))) {
    node runtime/wan/split.mjs --model $target --dir $v3 --count 28 --workers 4 --compact-segments
    if ($LASTEXITCODE) { throw 'Compact export failed' }
}
if (-not (Test-Path (Join-Path $v4 'manifest.json'))) {
    node runtime/wan/split.mjs --model $target --dir $v4 --count 28 --workers 4 --chain
    if ($LASTEXITCODE) { throw 'Chain export failed' }
}
$prefix = 'results/local/chain-' + (Get-Date -Format yyyyMMdd-HHmmss)
$local = "$prefix-local.json"
$trial = @('--mtp', $head, '--threads', '8', '--tokens', '64', '--public-prompts', 'tools/responsive-prompts.json', '--probe-recovery')
node runtime/wan/suite.mjs @trial --model $target --widths 0,responsive --out $local
if ($LASTEXITCODE) { throw 'Local control failed' }
$wan = @('--devices','CPU','--widths','responsive','--links','residential,cable,gig8,surge','--control',$local)
foreach ($run in @(
    @{Name='both';     Dir=$v4; Codec='adaptive'}
    @{Name='base';     Dir=$v3; Codec='raw'}
    @{Name='direct';   Dir=$v4; Codec='raw'}
    @{Name='adaptive'; Dir=$v3; Codec='adaptive'}
    @{Name='fixed';    Dir=$v3; Codec='exp-zstd'}
)) {
    node runtime/wan/suite.mjs @trial @wan --dir $run.Dir --codec $run.Codec --out "$prefix-$($run.Name).json"
    if ($LASTEXITCODE) { throw "Trial failed $($run.Name)" }
}
$files = 'local','base','fixed','adaptive','direct','both' | ForEach-Object { "$prefix-$_.json" }
node tools/chain.mjs @files
node tools/chain.mjs @files --requests
node tools/chain.mjs @files --edges
~~~

The recorded runs use CPU workers with eight threads. `--devices auto` retains vendor-aware placement. `--devices mixed` requires both an available AMD and NVIDIA Vulkan device with enough memory. Explicit assignments such as `--devices Vulkan0,Vulkan1,Vulkan0,Vulkan1` use one entry per worker. GPU execution still needs independent parity verification. For external deployments the device ID is local to its own host.

To audit the archived measurements without a model download, run `npm run chain:check`, `npm run chain:summary`, `npm run chain:edges`, `npm run chain:operator-check` and `npm test`.

## Standalone worker path

The [worker entry point](../runtime/wan/chain-worker.mjs) accepts one statically provisioned session. Use trusted hosts and public prompts. The TLS endpoints see plaintext activations, positions, timing and local model state. Each worker can observe local routing. Telemetry comes from those workers and has no independent integrity proof. Distribution and TLS do not provide prompt confidentiality against a worker. The harness records inputs and output text.

For an unshaped, single-host test that launches all four worker CLIs, use the following command with the variables above. It binds only literal loopback addresses. It uses a combined 32 GiB file budget for the four colocated workers and the existing [109-token control](../results/segments-prefill-local.json). The residential file supplies only policy estimates.

~~~powershell
node tools/chain-loopback.mjs --dir $v4 --mtp $head --threads 8 --tokens 32 --public-prompts tools/segments-prefill.json --probe-recovery --widths responsive --control results/segments-prefill-local.json --codec adaptive --out "$prefix-loopback.json"
node tools/spec-check.mjs results/segments-prefill-local.json "$prefix-loopback.json"
~~~

### Private multi-host setup

1. Deploy the same patched engine and v4 manifest to each host. A worker needs only its own `segment-N.gguf` in the directory beside the manifest. The coordinator uses `spine.gguf` and the separate MTP file. Every worker checks the size and digest of its shard before accepting the session.
2. Use an operator-controlled CA with separate DNS SAN identities. Worker certificates used for both connecting and listening need both TLS roles. Keep private keys on their own machines. Each receiver checks the preceding peer's identity. Workers 0, 1 and 2 connect only to their configured successor. Worker 3 accepts a second authenticated connection from the coordinator for the reply.
3. Run `npm run chain:worker -- --config worker.json` once on each worker. Example settings for worker 0 follow. These are example private addresses. Use a reachable address on each worker and paths relative to its working directory or absolute paths.

~~~json
{
  "dir": "models/phase0/chain4", "index": 0, "device": "CPU", "threads": 8,
  "codec": "adaptive", "host": "10.0.0.10", "port": 7410,
  "clientName": "coordinator.example", "cert": "w0.crt", "key": "w0.key", "ca": "ca.crt",
  "next": {"host": "10.0.0.11", "port": 7410, "servername": "w1.example"}
}
~~~

For workers 1 and 2, update the index, bind address, local key pair, predecessor name and next endpoint. For worker 3, set `clientName` to `w2.example`, omit `next`, and supply `"returnPort": 7411` and `"returnClientName": "coordinator.example"`. Keep the two inbound identities distinct. Restrict listeners to the intended peers. This setup requires reachable worker addresses and has no automatic discovery or NAT traversal.

4. Supply the following host inventory on the coordinator. Only the two ends require coordinator credentials. The two middle hostnames identify placement for weight accounting. The operator configuration on each preceding worker determines the actual next hop.

~~~json
[
  {"host":"10.0.0.10","port":7410,"servername":"w0.example","cert":"coordinator.crt","key":"coordinator.key","ca":"ca.crt"},
  {"host":"10.0.0.11"},
  {"host":"10.0.0.12"},
  {"host":"10.0.0.13","returnPort":7411,"servername":"w3.example","cert":"coordinator.crt","key":"coordinator.key","ca":"ca.crt"}
]
~~~

5. Replace the example path estimates with measured rates and latencies. Run the same prompt set as the local control.

~~~powershell
node runtime/wan/suite.mjs @trial --dir $v4 --widths responsive --devices CPU --codec adaptive --control $local --peers peers.json --net-paths tools/residential.json --out "$prefix-private.json"
node tools/spec-check.mjs $local "$prefix-private.json"
~~~

The coordinator initiates both connections. Startup exchanges a 112-byte session header with fresh nonce, artifact identity, raw or adaptive mode, device assignments and five directed rates. Worker 3 matches the two headers byte for byte. External chains add no synthetic link delays. Each worker appends 16 bytes of timing and length diagnostics. The suffix grows from 16 to 64 bytes over the last four transfers, costing 160 bytes per pass across all links. Reports list this separately as `telemetryBytes`. Warmup, TLS setup, model checks and process launch are outside measured inference. A reported `placement` of `internet` denotes use of the operator transport. Check `layout.loopbackPeers` and the actual topology before treating any result as physical WAN evidence.
