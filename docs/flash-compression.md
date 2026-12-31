# Flash activation compression on slower links

Run the comparison offline with Node 22 or newer from the source tree. It opens no sockets, needs no model or GPU and changes no route or format.

```powershell
node tools/flash-compression.mjs
node tools/flash-compression.mjs results/local/run-direct.json results/local/run-relay.json
node tools/flash-compression.mjs --samples 51 --json results/local/run-direct.json
node --test test/flash-compression.test.mjs
```

The optional paths are [shared run reports](gpu-telemetry.md#flash-requests), one file per request. Keep the coordinator's private output separate. The tool uses `loadReport` and requires a successful Flash request with all four sites present. Reports appear in argument order. Keep raw results under `results/local/` and review them before sharing.

## What a frame costs

The tool packs and unpacks synthetic activations through `flashCodec`. It measures the actual frame length, including the 16-byte header. A residual has three streams of width 5,632. The normalized return from the last worker has one. The benchmark always uses eight rows for prefill and four for decode, even if the supplied run used different batches.

| Frame | Rows | FP32 bytes | BF16 bytes | INT8 bytes |
|---|---:|---:|---:|---:|
| Residual | 8 | 540,688 | 270,352 | 152,080 |
| Residual | 4 | 270,352 | 135,184 | 76,048 |
| Tail | 8 | 180,240 | 90,128 | 50,704 |
| Tail | 4 | 90,128 | 45,072 | 25,360 |

At 35 Mbps the eight-row residual takes about 123.59 ms to serialize as FP32, 61.79 ms as BF16 and 34.76 ms as INT8 on one link. INT8 saves 88.82 ms of wire time before accounting for CPU work. At 8,000 Mbps the same saving is only 0.39 ms. Compare that with the extra cost of encoding and decoding on representative hosts.

* CPU times are local wall-clock medians for each operation after five warmups. The default is 21 samples. Use an odd count from 1 through 501. FP32 packing returns the input and unpacking copies it. Timings vary with hardware, load, memory allocation and JIT compilation.
* The same seeded input with occasional larger values goes through every codec. Relative L2 is the norm of the reconstruction error divided by the input norm. Maximum absolute error shows the worst individual change. BF16 rounds to 16 bits. INT8 adds a float32 scale per 32 values in each stream. These synthetic errors cannot establish model quality.
* Serialization time in milliseconds is `bytes × 8 / (1000 × Mbps)`. The wire ceiling is `1000 × rows / serialization_ms`. It measures rows per second. Decode rows include uncommitted guesses. End-to-end speed also depends on acceptance, computation, overlap, network latency, transport overhead and contention.

## Reading a four-site comparison

Site 0 sends the first residual to 1. Boundaries 1→2 and 2→3 can each use a direct link or two physical transfers through 0. Site 3 returns the tail to 0. The byte total sums actual sender counts once per transfer, checked against the opposite receiver. A relay marker adds no bytes. Standby and control-only connections supply no bandwidth evidence.

Each leg shows the recorded format and approximate startup/end Mbps in the activation direction. A return to 0 uses the coordinator's download estimate. The two endpoints of a direct link report the same probe in opposite orientations. Missing or zero rates stay unknown. Short probes depend on frame size, application overhead and congestion. They do not establish sustained capacity.

The **trial** column picks the smallest sum of serialization and measured local pack/unpack times. Net time saved is relative to FP32, including its CPU cost. For each physical leg the tool uses the lower of the positive startup and end rates available. A missing leg leaves that boundary's advice unknown. The JSON output also gives separate startup and end scenarios, RTT medians, probe sizes, wire-only savings and net savings for each codec.

For a relay the estimate adds both serialization times and uses the slower leg for the pipelined wire ceiling. Each trial assumes the same format on both legs, so the coordinator forwards the packed frame unchanged. Different formats in a real run require another decode and encode at the coordinator. The comparison estimates alternatives independently for each boundary and phase. A route can constrain several links to a single approved format.

Treat a winning codec as a candidate for a controlled trial. Repeat under comparable load. Check generated tokens, rejection recovery and task accuracy against FP32 before adopting lossy formats. Follow the [Flash activation format instructions](mistral-5-flash.md#check-the-activation-format) for explicit choices and fingerprint approval.
