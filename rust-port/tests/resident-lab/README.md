# Resident and linked Nano and Flash qualification

Run the native [pilot](../../pilot/README.md) on the coordinator. Use separate
services and private result directories for exact audits, timings and graded
answers. Keep the target shards, token IDs, attention mode and effective tile
fixed for each exact comparison. Change one experimental setting at a time.

## CUDA graph and matrix controls

This section and the single-card sweep below apply only to builds containing
the separate CUDA resident patch and its supervisor. Skip both for a pilot-only
integration on `flash-three`.

Use a build with `cuda,qualification` for the resident supervisor. The new
production paths are opt-in. The admission check includes separate mixer
scratch when overlap is requested. Ensure the estimate and the engine run
with the same environment. A graph and a fully resident segment are required
to evaluate the inner fork.

| Setting | Behavior |
| --- | --- |
| `MOENET_CUDA_GRAPH=graph` | Submit graphs with explicit dependencies. Required for nonzero overlap. |
| `MOENET_CUDA_OVERLAP=0` or unset | Serial graph. |
| `MOENET_CUDA_OVERLAP=1` | Run mixer and expert chains side by side where eligible. |
| `MOENET_CUDA_OVERLAP=2` | Additionally fork the router and latent projection on eligible resident layers. |
| `MOENET_CUDA_OVERLAP=adaptive` | Desktop RTX 5090 with SM120 only. Use level 2 for 1–4 rows and level 1 for 5–512. Other GPUs and widths stay serial. Scratch is still reserved. |
| `MOENET_CUDA_SHORT=1` | Try a specialized single-row Q8 product and 1–4-row MXFP4 products on SM80+. Keep this separate from wide prompt runs. |
| `MOENET_CUDA_LARGE=1` | Allow SM120 Q8 products with two warps and 32-row panels. Requires the wide dense path, for example `MOENET_CUDA_KERNELS=all`. |
| `MOENET_CUDA_REUSE=1` | With LARGE enabled, schedule four consecutive 32-row panels per column tile on eligible 128-row strips. |

Explicit level 2 falls back to the outer fork when a page lookup, a helper,
tracing, or the layout precludes the inner fork, and to serial execution
where even the outer fork is ineligible. Graph counts record submitted
branches. Check concurrent device execution with Nsight Systems node tracing
and compare unprofiled timings separately. A process-wide kernel marker
only confirms at least one launch. Record the effective path and never
credit an inactive optimization.

## Lab handoff

1. Record the tested commit and patch hash, executable hashes, checkpoint
   hashes in shard order, backend, card and memory, driver, compiler, power
   limit, clocks, competing GPU work and CPU load before each start. Schedule
   the run with the card owners. Keep the deployment and existing workers
   intact. Measure load from other programs separately from the test itself.
2. Use full targets for these tests. Give each device enough space for its
   layers, all its experts, the entire requested context, buffers and any
   draft or head. Check actual allocations and replacement counters. Label
   any run with paging or host offload separately. A resident segment cannot
   establish whole-model throughput.
3. Start with local greedy generation. Then try DFlash2 and MTP on Nano,
   and MTP on Flash. Repeat with one approved worker and with two when
   available. Record accepted and rejected guesses and force a rollback in
   an independent audit. Use a real LAN, a shaped 42 ms / 265 Mbit/s route
   and a real WAN as distinct conditions. Keep 16-row link frames and record
   the actual coordinator and worker batch widths.
4. Linked Flash requires a controller and engines with session version 2 and
   `flash_remote: 1` on **every** site. Record the integrated revision for all
   sites. Verify all three MXFP4 shards in order on each site.
   Try a border-only coordinator owning blocks 0–2 and 50–51, the head and
   draft. Assign the complete intervening range in order across workers.
5. Test FP32 first against the matching local control. Use the same attention
   on every stage. Give INT8 its own control with exact attention end to end,
   including INT8 draft features. Compare INT8 quality against FP32 separately.
   An INT8 repeat matching its own control establishes repeatability only.

### Three machines on `flash-three`

Use two required workers with `remoteCount` 2, regardless of how many
cards they own. Supply measured `layer_ms` values for Flash. Use staged
transfers within each worker. Select exact attention beside `serve`, leave
`serve.remote` out and omit stage `first` and `end`. A legal example gives
the coordinator [0,7) and [50,52), the R9700 worker [7,48) and the MI50
worker [48,50). Block 6 is dense and stays with the preceding routed block.
Only cuts on routed boundaries or the end of the routed span are admitted.
The planner chooses the order and cuts. Confirm the actual allocation and
worker identities in the controller report before labeling the run.

If the plan needs paging, specify per-layer `expert_slots` explicitly. Omit
`pass_rows` and `expert_pool_slots`. Flash MTP accepts tiles of 16, 64, 128
or 256. Check each worker's host memory allowance and negotiated tile.

## Prepare once

Run from the repository root. Use fresh private directories in `results/local`.
Set `MOENET_PILOT_VOCAB` to the trusted full vocabulary GGUF for the target
and `$text` to a long, representative UTF-8 input. Generate fixtures once.
Each includes BOS and a natural prefix. The tool refuses short inputs instead
of repeating them. Keep the fixtures, condition files and token IDs private.

```powershell
cargo +1.97.1 build --locked --release --manifest-path rust-port/pilot/Cargo.toml --bin moenet-pilot --target-dir .cache/resident-pilot
$pilot = '.cache/resident-pilot/release/moenet-pilot.exe'
$out = 'results/local/resident-pair-01'
New-Item -ItemType Directory -Path $out
foreach ($shape in '4k','16k','128k') {
    & $pilot workload $text $shape "$out/$shape.json"
    if ($LASTEXITCODE) { throw "Fixture failed for $shape" }
}
& $pilot init "$out/control"
& $pilot init "$out/candidate"
```

| Fixture | Prompt IDs | Generation cap | Tokens needed | Minimum linked capacity |
| --- | ---: | ---: | ---: | ---: |
| 4k | 4,096 | 256 | 4,352 | 8,192 |
| 16k | 16,384 | 1,024 | 17,408 | 32,768 |
| 128k | 131,072 | 1,024 | 132,096 | 262,144 |

Fill both generated `condition.json` files following the pilot guide. Keep
each generated run ID. Add a shared nonempty `replayProfile` string containing
the target checkpoint hash set, tile, attention and precision class. Use a
public label safe to share. This is a declared control, so verify it against
the actual plans and startup logs. Set `model`, `family` and `remoteCount`
to the advertised values for each service. The count is remote stages.
Linked plans require a power-of-two capacity on all sites.

## Single-card segment sweep

This optional test uses the `cuda,qualification` build on a desktop 3090,
4090 or 5090. First run the CPU checks with Node 22 or later. Confirm that
the card is free and that its CUDA ordinal matches the `nvidia-smi` ordinal.
Supply the resident matrix plan for one segment with 4,096 recorded rows,
the complete native FP32 output for the same plan, and its independently
recorded SHA-256. Record the full source commit and patch SHA-256. Pass
`clean` only for an unmodified build.

```powershell
node --test rust-port/tests/native/cuda-resident.test.mjs
node rust-port/tests/native/cuda-resident.mjs --run --worker $gpu --plan $plan --reference $nativeOutput --expected $knownSha --revision $commit --patch $patch --out $privateNewDirectory
```

The first request checks all 4,096 rows with rollback. The runner then
compares each profile against the corresponding native prefix, including
two batches with rollback. Widths 1–4 use 252 timed rows. Widths 16, 64,
128, 256 and 512 through the plan tile use the full recording. Select a
subset with `--widths 1,4,128`. All profiles use CUDA graphs. Levels 0, 1
and 2 select serial, mixer/expert overlap and additional router overlap.
Short products are measured separately. Wide products and strip reuse run
only on SM120. The worker reports graph and fork counts per request and
kernel discovery per process. These counts establish dispatch. Use Nsight
to measure actual execution overlap.

Speedup is the median of paired baseline / trial batch times. A pair
requires CPU usage of at most 20% with a spread of at most 10 points, GPU
usage at most 15% before and after, and free VRAM drift at most 512 MiB.
The runner rotates profile order and requires three quiet rounds per width
by default. Incomplete widths have null timings and ratios and cause exit
3. Errors stop the sweep. Repeat with fresh processes and report each
segment separately from full-model throughput.

## Exact checks before timing

Follow the [native round audit](../../NATIVE-ROUND.md). Put the fixture's
`prompt` array in the generation request's `prompt_ids` field, leave out
the text prompt, set `cap` from the table and use `return_completion: true`.
With `MOENET_PREFIX_CHECK` equal to the prompt count, compare every common
prefix checkpoint, `decode_logits_sha256`, `token_sha256`, IDs and stop reason
for the same target. Keep the checkpoint schedule identical. Record the first
different block and row if possible. Stop on any unexpected mismatch, device
error or wrong weights. Disable auditing and token diagnostics before timing.

## Measure first and warm requests

For a local run start `moenet-gpu serve CONFIG.json`. For a remote run use
the [controller](../../controller/README.md) with
`moenet-net session --state DIR --plan SESSION.json`. In either
[service](../../SERVICE.md) set `state_mib` and `chats_mib` to zero, omit
`max_output` and allocate capacity for the entire shape. Set
`MOENET_RUST_URL` to the advertised numeric loopback origin. Start a fresh
service for each pair. Set the URL again for the candidate service.

```powershell
$shape = '4k'
& $pilot replay "$out/control/condition.json" "$out/$shape.json" "$out/base-$shape"
if ($LASTEXITCODE) { throw 'Stop and inspect control' }
# After starting the candidate service and updating MOENET_RUST_URL
& $pilot replay "$out/candidate/condition.json" "$out/$shape.json" "$out/trial-$shape" "$out/base-$shape"
if ($LASTEXITCODE) { throw 'Stop and inspect candidate' }
```

Only successful pairs produce `summary.json`. A null `referenceSummarySha256`
means only an internal repeat was checked. The runner verifies the model,
family, session, stage count, consecutive replies, zero cached tokens, every
generated ID including EOS and the finish reason. `outputSha256` uses little
endian 32-bit IDs like `generate`. The service does not return logits. A stop
before the cap remains valid for comparison but has `fullLength: false`.
Report the actual length and exclude such pairs from full-length throughput.

Each linked response must include negotiated worker settings. Replay checks
both calls, then any reference pair, for equal ranges, worker and effective
tiles, frame windows, link formats, attention, residual mode and coordinator
batching. The reference must also match context size and remote count.
Only public fields enter `remotePrompt`. A changed route or older report
without this evidence needs a fresh reference. For deliberately different
routes, including local versus linked FP32, run independent pairs and
compare `outputSha256` and the separate native audit. A matching token
digest alone cannot establish logit parity.

The first request can follow other work. Only `firstInProcess: true` indicates
the first submitted response in that service process. Measure process startup
to service readiness and record file-cache conditions separately. Prompt rate
includes the first token. Decode rate excludes it. Wall time includes local
HTTP and reply parsing. Run at least three fresh pairs per shape, alternating
control and candidate service order after establishing a reference. Keep raw
times and medians, peak VRAM and RAM, transfer totals, errors and worker
participation. Review summaries for identifying labels before sharing them.

## Grade independently

Use a new service and fresh pilot directory per quality condition. Follow
the [edition 4 procedure](../../pilot/README.md) without any output cap.
Check and run development cases `570695c2a49491b9`, `cfd43cd94240821f`
and `72d953cadfc4dcaa` first. Complete development, freeze the policy and
grading rules, then run validation. Join controller reports for linked
requests. Separate unsupported cases, full contexts, failures, controls
and ungraded answers. Report paired results on the same eligible cases and
coverage of the full public set. Exclude replay and synthetic responses
from quality scores.
