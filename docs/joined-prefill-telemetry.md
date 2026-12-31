# Joined prefill telemetry for Nano and Flash

The wire frame is the unit of ordering between sites. One local GPU can run
several consecutive prompt frames as a single native batch. A different GPU
can choose different groups. Report what each worker actually executed.
A configured pipeline depth or an outstanding frame count alone does not
establish that a GPU combined any frames.

## Choosing the window

For registered Nano use `--pipeline auto`. For automatic Flash set
`"pipeline": "auto"` in the trial. Omitting the setting enables automatic
capacity when the decoder and all participants support this version.
An explicit depth is a count of frames, capped at the negotiated capacity.
Flash requires at least two frames. Use a fixed depth such as 12 for a
matched comparison. Release a resident session before changing depth.

A capable decoder allows 1,024 outstanding prompt rows. The 16-row frame
has a limit of 64 in flight and the eight-row frame allows 128. Worker
offers are measured in rows and rounded down to whole frames. The
coordinator checks the decoder binary before scheduling and its ready
message at startup. If any site lacks the new capability, the old limits
apply, typically five frames by default and 16 with explicit auto, or
eight for older Nano registrations. Existing manual configurations
continue to use the original limits.

Each host budgets at most 1/16 of available host memory and by default at
most 256 MiB for queued activations. `MOENET_PREFILL_QUEUE_MIB` sets that
ceiling per process (integer 1 to 4096). The estimate uses full-precision
frames, including on a compressed link, and accounts for local stages and
relay copies. Only the bounded row offer is exchanged. Leave room for
other applications and concurrent sessions. This estimate is not a
process memory limit.

For native workers, `MOENET_PREFILL_WINDOW_ROWS` bounds a group and
`MOENET_PREFILL_SPARE_BYTES` supplies the available per-card workspace
after model, cache, scratch and split reserves. A worker implementing
joining must also check actual scratch requirements for its context and
backend, including any helper GPU. Reduce the group until it fits, down
to ordinary single-frame operation. Never wait to fill a group or join
across a request, generation, rollback or warm-up boundary. Existing
worker binaries ignore these variables and compute individual frames.

The planner matches GPU widths before estimating final-block and fixed
dispatch overhead. It counts each GPU launch once and amortizes that
cost over the wire frames served. A window change invalidates prompt
history for that scope. Generation costs stay separate. Unknown or
inconsistent group timings must never be treated as measured speedups.

## Worker timing contract

Keep the existing `MOENET_GPU_SEGMENT` lines and the per-frame timing fields.
When a GPU actually combines frames, write **one** additional line on that
worker’s stderr before its last segment timing for the group.

```text
MOENET_GPU_JOIN <firstSeq> <frameCount> <rows> <nativeMs> <serviceMs> <waitMs>
```

For example, when the GPU combines frames 17 and 18 of 16 rows each, it might
report this line.

```text
MOENET_GPU_JOIN 17 2 32 5.4 5.9 0.7
```

- Use the same sequence numbers as the worker’s segment lines. Flash rebases
  both kinds of lines when a resident worker starts another request.
- Use 2 to 128 consecutive frames within the negotiated pipeline, up to
  1,024 rows in total. Count the actual rows of a short last prompt frame.
  Never join across a request boundary, rollback, or generation step.
- Use decimal milliseconds for the complete group. Here the native work
  took 5.4 ms, service including local handoff took 5.9 ms, and the worker
  waited 0.7 ms for more frames. Service includes native work. Both times
  exclude the wait for frames. Use zero wait for immediately available frames.
- A JavaScript worker can instead attach `joined` to its entry in each
  constituent frame’s `workers` array. Repeat the complete record on every
  member. If service or wait is unknown in this form, leave it null.

```json
{"joined":{"seq":17,"rows":32,"ms":5.4,"serviceMs":5.9,"waitMs":0.7}}
```

## Report and compatibility

Enable `joinedBatches` on the recorder only after negotiation among all report
participants. Without it the recorder ignores join metadata and writes the
original frame columns. A timing marker by itself never enables joining.

For timing slot 0 on one site, `join0Seq`, `join0Rows`, `join0Ms`,
`join0ServiceMs` and `join0WaitMs` repeat the group values at every member
frame. Other slots use their own local column number. Unjoined frames carry
nulls. Slots without usable joins omit all five columns. The parser discards
incomplete groups, including groups truncated by long-prompt sampling.

Count each group only at the frame where `seq === join0Seq`. The report
shows the count and timing distribution by actual joined width. The original
per-frame table remains available separately. Adding all repeated values
would multiply execution time by the number of frames in the group.
