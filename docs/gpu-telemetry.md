# Two-site GPU timing

Both sites keep telemetry on their own machine. The inference connection carries no additional bytes. The Linux operator can supply a filtered log after the run. Only share it with a trusted operator. Sequence numbers, positions and batch sizes reveal request lengths and draft activity.

## Record a session

Start the Windows registration server with its default timing enabled and capture stderr. The server process writes the timing lines. The separate `run` command only submits a request. Save the lines for one measured request in `request.log`, including its `MOENET_GPU_TIMING_ID` line. For an existing trial use its per-request `stderr-4096.txt`. Keep the inference JSON from the same request.

On Linux, add `MOENET_GPU_REMOTE_TIMING=1` to the usual resident worker command. Keep any existing state, model directory and GPU options.

~~~sh
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker \
  --profile mxfp4 --cache-only --allow-inference --resident 2>worker.log
grep -E '^(MOENET_GPU_(TIMING_ID|REMOTE) |W[12] MOENET_GPU_SEGMENT )' \
  worker.log > linux-timing.log
~~~

Keep one Linux route per log. A resident primer may precede the measured request. If placement changes and workers reload, split the log at the new timing ID. The worker records queue and service durations on its monotonic clock. Host clocks need no synchronization. Set `MOENET_GPU_TIMING=0` to disable timings.

## Combine the logs

Run this from the repository root on Windows after receiving the filtered Linux file.

~~~powershell
node tools/gpu-telemetry.mjs --report trial.json --windows request.log --linux linux-timing.log
~~~

Add `--frames` to include per-exchange data. In a prebuilt Windows package use `.\bin\node.exe` in place of `node`. The command prints JSON. It checks sequence, worker index, position, row count and byte counts against the inference report. When both logs carry timing IDs, it also checks the ID derived from the shared route handshake. Alpha.10 logs lack this ID. Verify the operator supplied the right session if `sessionIdMatched` is false.

## Read the measurements

* `wanAndRemoteMs` is the window between completion of the Windows worker and receipt of the complete reply. It includes socket scheduling and both directions of transfer.
* Each worker's `nativeMs` covers native segment computation, including host validation and synchronization. It measures elapsed time in the worker. Isolating GPU kernels requires a device profiler.
* With detailed Linux timing enabled, `queueMs` per worker measures waiting after its input becomes available. `serviceMs` measures supervisor dispatch through the worker reply, including IPC. The aggregate `queueMs` also includes the ordered reply queue. `ipcAndHostMs` is total service time minus native time.
* `remoteMs` covers the complete frame on Linux through readiness to send the response. The transport residual is `wanAndRemoteMs - remoteMs`. This includes WAN transit, TLS, buffering and endpoint scheduling outside the measured Linux interval. A pure network RTT requires a separate measurement.
* Alpha.10 and workers without detailed timing provide only `transportQueueAndHostMs`, the combined interval left after subtracting Linux native execution. Use the separate `transportResidualMs` field only when `detailed` is true.
* The summary reports means, medians and 95th percentiles in milliseconds per frame. `byProposals` groups decode frames by proposed tokens. `marginalCosts` reports adjacent differences of medians in microseconds where the inference report includes step timing. Check sample sizes and compare matched prefixes. Group differences can reflect changing load or draft quality. Prefill frames overlap, so adding their durations overstates wall time.

When return mode changes on a resident connection, Linux starts a fresh timing ID and resets the frame sequence. You can supply the complete Linux log across those changes and one measured Windows request. The join requires exactly one matching Linux timing ID. Head returns report request and reply bytes separately.
