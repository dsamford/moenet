# Running paired Nano trials on Windows and WSL2

For a correctness-only check use the [native verification guide](native.md). This page describes the earlier paired experiment. A new paired trial requires a fresh matching local control. The current CPU implementation and worker startup protocol differ from the archived build.

[Results and limitations](../results/paired.md) · [Direct graph and protocol](chain.md) · [Long public input](../tools/paired-long.json)

## What runs where

The coordinator, tokenizer, learned MTP head and verifier run on Windows. Four authenticated worker services each own seven expert layers. The links carry raw residuals so the comparison changes the placement and route without also changing the codec. The same responsive draft policy uses per-route costs from the link probes.

| Service | Network endpoint | V3 trunk | V4 trunk |
|---|---|---|---|
| W0 | Windows | 3–10 | 3–11 |
| W1 | Ubuntu on WSL2 | 12–19 | 12–19 |
| W2 | Windows | 20–28 | 20–28 |
| W3 | Ubuntu on WSL2 | 29–37 | 29–37 |

Compact V3 returns to the coordinator after each segment and executes dense block 11 there. Direct V4 passes residuals from W0 through W3 and returns only the final result. The operator protocol keeps the coordinator out of the intermediate data path. For W1 → W2 the Windows worker initiates the authenticated connection and receives the upstream residual on it. This lets every cross-OS socket originate on Windows without inbound Windows firewall changes. The return path uses a second listener on W3. A setup pipe carries endpoint configuration and teardown only.

The runner has two arithmetic configurations. In `native`, W1 and W3 launch the Linux CPU executable and use their WSL-resident shards. In `interop`, the two Linux services use WSL interoperability to launch the same Windows CPU executable as W0 and W2. They still terminate TLS, validate and forward the activations across the VM boundary. The Windows executable opens the matching Windows shard. Both copies are digest-checked. Interop adds process I/O and does not demonstrate Linux-native compute performance. The tests leave the AMD device disabled.

## Measuring and scheduling

[Link probes](../tools/wsl-links.mjs) exchange 200 timed 16-byte pings per direction after warmup. Each direction streams five 32 MiB payloads with receiver acknowledgement. There are seven measured links and a separate WSL-only control. RTT and application goodput include TLS, socket and event-loop costs. These are private test listeners with ephemeral credentials. No external hosts are involved.

[Per-edge estimates](../tools/paired-paths.mjs) use the observed medians, bounded to the policy's 1–8,000 Mbps range. A peer link can be faster than a separate loopback path to the coordinator. The measured rates enter the MTP cost model. No delay or rate cap is applied to the actual sockets. Reports retain the existing `internet` transport tag and separately identify the deployment as WSL2 NAT.

[The scheduler](../tools/paired-run.mjs) keeps both graphs loaded. First it primes each graph once with the entire prompt, then runs one request at a time. Odd pairs start with compact and even pairs start with direct. Each new prompt resets the worker state at position zero. The strict comparison ends with separate 14-token recovery challenges. The diagnostic native comparison omits the forced probe and preserves any parity failure, returning a nonzero status when tokens or logits differ. The [audit](../tools/paired-report.mjs) checks timestamps for overlap, model and placement, retained positions, transfer counts, MTP steps, fingerprints and per-prompt token equality. It reports native diagnostics separately.

## Context support

The pinned GGUF reports 1,048,576 context positions. The CLI accepts `--context` in powers of two from 4,096 to 1,048,576. The window includes the prompt, added special tokens and the reserved output. The public harness retains a 256-token generation cap. During paired execution the idle graph allows time for two whole requests by the alternate graph before its next frame header expires. Individual transfers and worker computations retain separate deadlines. It accepts a single-line UTF-8 prompt up to 16 MiB. The configured capacity is explicit at model initialization and on the peer handshake. Supply the same `--context` to external compact peers. In direct worker JSON set `context` to that value. Rebuild the worker and decoder together. The larger window remains opt-in because KV cache and workspace allocation can be substantial.

The 16-byte native frame keeps its sequence and block ID. The batch starts at position `p` and holds 1–64 rows.

| Start position | Native/raw | Adaptive compressed | Final 32-bit field |
|---|---|---|---|
| 0–65,535 | MSG1 | MSZ1 | `(p << 16) \| rows` |
| 65,536–1,048,575 | MSG2 | MSZ2 | `(p << 6) \| (rows - 1)` |

The starting position selects the format even for a straddling batch. Lower positions encoded as MSG2 are rejected. The worker checks the entire window and the retained prefix before updating state. Capability checks, tokenizer counts and protocol tests do not substitute for an end-to-end quality test at a full context.

## Reproduce

Follow the [Windows model and layout setup](chain.md#reproduction). The additional requirements are the [native CPU profile](native.md), WSL2 with Ubuntu-D in NAT mode, Linux Node 22.21.1 under NVM, CMake, Ninja, GCC, OpenMP and sufficient memory. Both graphs stay resident during a paired run. The two staged shards need about 11.66 GiB of temporary shared memory. Worker 1 and worker 3 have the same bytes in V3 and V4, so the two directories can share hard links. Use only trusted workers and public text. Model activations are visible inside the endpoints.

~~~powershell
& ./runtime/wan/build.ps1
wsl.exe -d Ubuntu-D --exec bash -lc 'NODE=$HOME/.nvm/versions/node/v22.21.1/bin/node bash runtime/wan/build-wsl.sh'
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$root = Join-Path $cache 'phase0'
$model = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = Join-Path $cache 'mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
$mounted = (wsl.exe -d Ubuntu-D --exec wslpath -u $root).Trim()
$stage = (wsl.exe -d Ubuntu-D --exec bash tools/wsl-stage.sh $mounted).Trim()
if ($LASTEXITCODE) { throw 'WSL staging failed' }
$run = 'results/local/paired-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path results/local -Force | Out-Null
node tools/wsl-links.mjs "$run-links.json" "$run-paths.json"
node tools/paired-paths.mjs "$run-links.json" "$run-observed.json"
node runtime/wan/suite.mjs --model $model --mtp $head --threads 8 --tokens 48 --public-prompts tools/paired-long.json --probe-recovery --widths 0,responsive --out "$run-local.json"
if ($LASTEXITCODE) { throw 'Check local parity' }
$trial = @('--root',$root,'--stage',$stage,'--mtp',$head,'--control',"$run-local.json",'--paths',"$run-observed.json")
node tools/paired-run.mjs @trial --prefix $run --engine interop --runs 4
node tools/paired-run.mjs @trial --prefix "$run-linux" --engine native --runs 2 --diagnostic
~~~

The second command intentionally reports a nonzero exit on a native token or logit discrepancy. It saves the measurements for diagnosis. Analyze fresh runs before removing the RAM stage.

~~~powershell
node tools/paired-report.mjs $run summary $run
node tools/paired-report.mjs $run pairs $run
node tools/paired-report.mjs "$run-linux" summary $run --diagnostic
# Optional same-shard check outside the timed schedule
node tools/wsl-arithmetic.mjs (Join-Path $root 'chain4') $stage "$run-arithmetic.json"
~~~

Use `npm run paired:links`, `npm run paired:summary`, `npm run paired:comparisons`, `npm run paired:linux` and `npm test` to recheck the archived results offline. To run a short placement check before the long schedule, add `--smoke` and use the [transit prompt](../tools/segments-prefill.json) with its [local control](../results/segments-prefill-local.json) and a separate report prefix.

### Capacity checks

- Run `& ./tools/token-window.ps1` after building Windows. It checks the vocabulary prefix of the pinned GGUF, loads only the tokenizer and tests the prompt budget at the 48-token output boundary.
- The offline tests exercise every batch width across the 16-bit boundary and the final context position. They also reconstruct all 16,384 prefill headers for a prompt leaving 48 output slots. They do not transfer the full payload.
- [The single-worker check](../tools/segment-window.mjs) requests the maximum window on one native Linux worker. It runs a 64-row synthetic prefix, discards three speculative rows and compares the next residual with a clean replay. It records Linux process memory counters. An isolated check does not validate all five contexts or a full attention history.

For this optional check run the following after the timed jobs exit and before releasing the WSL stage. The check requires at least 24 GiB of available guest memory. Check host memory separately. The shell limits virtual address space to 23 GiB per process and suppresses core dumps.

~~~powershell
wsl.exe -d Ubuntu-D --exec bash -lc 'ulimit -c 0 && ulimit -v 24117248 && ~/.nvm/versions/node/v22.21.1/bin/node tools/segment-window.mjs "$1/chain4" "$2-window.json"' moenet $stage $run
~~~

### Cleanup and other workloads

Release the temporary shared-memory copies after all desired tests, including on a failed run. The helper checks the directory and removes only known staged names.

~~~powershell
wsl.exe -d Ubuntu-D --exec bash tools/wsl-stage.sh --release $stage
~~~

To use another long document, put one named single-line string in a UTF-8 JSON file. Use a new name and pass the same file to the local command with `--public-prompts` and to each paired command with `--prompts`. Add the same `--context` value to the local and paired commands. Choose an even number of measured pairs. For strict validation the greedy answer must have at least 14 nonterminal tokens to run the forced recovery probe. Reports contain the text in full.
