# Joined prefill telemetry for Nano and Flash

The wire frame is the unit of ordering between sites. One local GPU can run
several consecutive prompt frames as a single native batch. A different GPU
can choose different groups. Report what each worker actually executed.
A configured pipeline depth or an outstanding frame count alone does not
establish that a GPU combined any frames.

## Choosing the window

Nano `run` and `execute` default to `--pipeline auto`. Automatic Flash
sessions use the same policy when `pipeline` is omitted from the trial JSON
or set to `"auto"`. The coordinator resolves the window once per session.
Omission and explicit auto both reuse that window on a resident session.
An explicit depth is a count of frames, capped at the negotiated capacity.
Flash requires at least two frames. Use a fixed depth such as 12 for a
matched comparison. Release a resident session before changing depth.

A capable decoder allows 128 outstanding frames. With 16 rows that is
2,048 outstanding prompt rows. Half can form one GPU batch of 1,024
while the next half arrives. Eight-row frames remain separate and can
queue up to 1,024 rows. A decoder with the earlier 1,024-row capability
retains a 64-frame ceiling at 16 rows. Worker
offers are measured in rows and rounded down to whole frames. The
coordinator checks the decoder binary before scheduling and its ready
message at startup. If any site lacks the new capability, the old limits
apply. Direct Nano uses 16 frames. Registered sites without extended
prefill support allow up to 16 frames, or eight for older Nano workers.
A smaller memory offer can lower the limit further. For a mixed-version
direct Nano pair, specify the same supported depth on both ends.
Existing manually approved Flash routes keep their recorded settings.

Each host budgets at most 1/16 of available host memory and by default at
most 2,048 MiB for queued activations. `MOENET_PREFILL_QUEUE_MIB` sets that
ceiling per process (integer 1 to 4096). The estimate uses full-precision
frames, including on a compressed link, and accounts for local stages and
relay copies. Only the bounded row offer is exchanged. Leave room for
other applications and concurrent sessions. This estimate is not a
process memory limit.

### Native worker support

The launcher follows the lab's `large-batches` preview at `ea086f2`.
It estimates available VRAM **after placement** from the fresh local
budget less the model, cache, scratch and split reserves. The estimated
cost of joining is 256 MiB plus 28 times the float32 transfer bytes per
row times the target row count. This is a provisional estimate. A native
worker can still reduce the limit at allocation based on device support
and actual memory. Caps are powers of two. Decrease the cap until both
the VRAM estimate and half of the in-flight window fit.

| Network frames in flight | Rows per frame | Largest eligible GPU batch |
|---:|---:|---:|
| 12 | 16 | 64 |
| 16 | 16 | 128 |
| 64 | 16 | 512 |
| 128 | 16 | 1,024 |
| 128 | 8 | 8 |

`MOENET_GPU_JOIN_ROWS` is a local ceiling. Set it to `16` to disable
joining for a control run. Values above 1,024 never raise the negotiated
cap. HIP, CUDA and SYCL workers are eligible. Split stages and stages
without sufficient spare memory keep their original frame width.
The launcher sends its local cap to the child. Only a native worker that
confirms `MOENET_GPU_JOIN_ROWS N` with N above 16 gets full prompt
frames ahead of its replies. This lets the worker take already waiting
frames without introducing a gather delay. Writes and replies stay
ordered. No grouping across requests, generation, rollback or warm-up
boundaries. Older binaries continue to process individual frames.

This change supplies the coordinator and launcher integration. Use a
worker built with the lab's joining kernels to observe joined GPU runs.
The `local-direct` preview at `847c0bb` defines the execution timings.
Its single-host mode is independent of pipeline capacity.

The planner matches GPU widths before estimating final-block and fixed
dispatch overhead. It counts each GPU launch once and amortizes that
cost over the wire frames served. A window change invalidates prompt
history for that scope. Generation costs stay separate. Unknown or
inconsistent group timings must never be treated as measured speedups.

## Worker timing contract

A native worker with joining enabled writes one line per execution on
stderr before the corresponding `MOENET_GPU_SEGMENT` lines. It also writes
the marker when only one frame was ready.

```text
MOENET_GPU_BATCH ID FRAMES ROWS MS DECODE_MS WAIT_MS QUEUED_MS
MOENET_GPU_BATCH 17 2 32 5.9 5.4 0.7 3.0
```

In this example the GPU ran frames 17 and 18 as one 32-row batch.
Flash rebases the sequence numbers of both marker types when a resident
worker starts another request. Use the actual row count, including any short
last prompt frame. A native execution can cover up to 1,024 prompt rows.
Keep request, generation, rollback and warm-up boundaries separate.

| Field | Meaning in the example |
| --- | --- |
| `MS` | The worker spent 5.9 ms servicing the batch, including decode, checks and any final blocks. |
| `DECODE_MS` | The backend decode call took 5.4 ms within that interval. |
| `WAIT_MS` | Work started 0.7 ms after the first frame and the worker were both ready. |
| `QUEUED_MS` | The first frame spent 3.0 ms waiting to start, including those 0.7 ms. |

These times use the host clock. Neither wait enters the service price.
The difference between service and decode can include final blocks.
The ordinary segment timings divide `MS` across the constituent frames.
The report keeps those frame columns for diagnostics. The GPU and pipe
distributions include only single-frame executions. The report omits busy
percentage when overlapping service intervals make it unreliable. Read
the execution table for full GPU batch costs, including collection time.

A JavaScript worker can provide the equivalent `joined` object on every
member of the group in its frame’s `workers` array.

```json
{"joined":{"seq":17,"rows":32,"ms":5.4,"serviceMs":5.9,"waitMs":0.7,"queuedMs":3.0}}
```

## Report and compatibility

Enable `joinedBatches` on the recorder only after negotiation among all report
participants. Without it the recorder ignores join metadata and writes the
original frame columns. A timing marker by itself never enables joining.

For timing slot 0 on one site, `join0Seq`, `join0Rows`, `join0Ms`,
`join0ServiceMs`, `join0WaitMs` and `join0QueuedMs` repeat the execution
values on every member frame. Other slots use their own local column
number. Count an execution once, at `seq === join0Seq`. The report groups
prompt executions by actual width, including single-frame runs. A Flash
worker without the prompt length retains only full 16-row singletons to
avoid mistaking verification for prefill.

Older `MOENET_GPU_JOIN` lines remain readable without queue times. The
reader also accepts the lab’s `execution0`, `frames0`, `computeRows0`
and first-frame timing columns. If a group is incomplete or malformed,
`join0Invalid` flags the slot for exclusion from prefill calibration.
Ordinary frame timings remain available for diagnostics.
