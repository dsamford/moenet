# Run reports and GPU timing

After each request both registered sites save the same report: speed, a breakdown of a round, each GPU worker's times, the link, the cards and errors. Nobody has to copy a log. The separate log analysis [below](#join-two-logs) remains for direct sites and older releases.

## The run report

Reports are on by default when both sites run a version that supports them. They are written to `reports` in the private state directory, `%LOCALAPPDATA%\Moenet\trial\reports` on Windows and `~/.local/share/moenet/trial/reports` on Linux, or below `--state`. The file name holds the start time in UTC and a random id, and is the same on every site.

~~~sh
./moenet report                       # print the newest report
./moenet report FILE
./moenet report --compare             # compare the last two
./moenet report --compare FILE_A FILE_B
./moenet report --json FILE           # the summary as data
~~~

Use `moenet.cmd` on Windows. Add `--state DIR` for another identity. From a source checkout, `node tools/gpu-report.mjs FILE` does the same. The file itself is JSON: `summary` first, then `links` and `sites`, where each site has its cards, settings and a table with one row per batch. The coordinator adds one row per round. An agent can answer new questions from these tables without another run.

A comparison starts with a warning when the model, backend, kernel path, expert format or kernel library differs. Such runs do different arithmetic. Their speeds can be compared, their output hashes cannot. A different build of the decoder is listed with the settings. One run each proves little, so repeat both before trusting a small difference.

### What is sent

The exchange uses the existing mutually authenticated connection. It happens after the last reply of a request and before the next request, never during a round. The coordinator asks for the other site's part, adds its own and returns all parts. Before the first request it also measures the link with 10 small round trips and 3 transfers in batch size each way.

A report omits prompt and output text, token ids, output hashes, host and user names, addresses (also in the reason for a link's class), paths, GPU serial numbers and enrollment codes. A failure includes only a known phase, a reason from a fixed list, the number of the GPU worker behind it and a recognized error code when available. The reasons are `worker-exited`, `decoder-exited`, `device-lost`, `out-of-memory`, `connection-lost`, `timeout`, `protocol-error`, `wrong-file`, `assertion`, `stopped`, `other-site` and `other`. The original exception text stays on its own machine, where the console shows it. Reports do show request length, batch sizes, draft acceptance, card models, versions and load. Keep them in the private state directory and review them before publishing.

Each site treats the other's part as untrusted data. It accepts only known fields within limits of 4 MiB compressed per site, 12,288 batches and 8,192 rounds. A longer prompt keeps its start and its most recent batches. Omitted batches still count toward prompt completion when a resident worker starts its next request.

A worker checks its own measurements when the coordinator returns the combined report. It ignores unknown fields and accepts an older coordinator that omits the failure reason, worker number or dropped-table notices. The size limit can also cause the coordinator to omit both timing tables together. If a known measurement otherwise disappears or changes, the worker keeps its local report and marks the exchange incomplete.

Start a site with `--no-report` to turn reports off. It then writes none and sends none. The other site still writes its own part and lists the missing one as `not-offered`. The same happens with an older release on the other side.

### Failed and stopped runs

Each site writes its own part as soon as a request ends, for whatever reason, and then tries the exchange for a few seconds. When one site fails and the connection still works, both sites get both parts. When the connection is lost, each site keeps its own part, `complete` is `false` and `missing` gives the reason. A process that is killed writes nothing. When a value in a site's batch or round table is impossible, the report leaves out that table and names it with the column. Everything else stays.

### Read the numbers

* No clock of one machine is ever compared with another's. `links` in a round is the coordinator's wait for a batch minus the time the other site reports having held it. It covers both directions, TLS and the operating systems' buffers.
* **One round.** The parts are means and add up to the mean round. `coordinator GPU worker` and `worker W1` are native segment times. `its pipe and queue` is what the supervisor adds around them. `first blocks`, `last blocks and head`, `decoder pipe`, `MTP sync`, `rollback` and `output hashes` need a decoder that reports them, otherwise they appear in combined lines. `output hashes` is the time a round spends handing the scores behind each output token to a side thread, which computes their SHA-256 for the parity checks. The line under `Speed` shows what one hash costs there. Rounds that sent a draft ahead of the previous reply overlap, so the breakdown leaves them out and counts them separately.
* **Row counts.** Times are given for each number of rows, split into batches with the same number of rows as the batch before and batches where it changed. A gap between the two is time spent on switching.
* **Pauses.** Every time of 1 s or more in which no batch came back to the coordinator is listed with its start, its length and what everyone waited for: a GPU worker, its queue or pipe, the links, or a step of the decoder. The name is the largest part of that time, and other large parts follow. `the first of this size` marks the first batch with that number of rows, which can include one-time preparation. A step of the decoder is taken from the round before and the round after the pause. A report without the coordinator's part can only name its own cards, or say that nothing came in. After a failure the time since the last batch is listed too.
* **Idle before** is the time a GPU worker waited since its previous batch. Long gaps let a card lower its clock.
* **Cards** are read about once a second, on Windows through `nvidia-smi` every two seconds. Memory is the whole card's, including other programs. A dash means the source was not readable.
* **Processor busy** covers the whole machine. On Linux the part used by moenet is listed beside it.
* **Links** give application round trips at the start and end. With `ss` installed, each Linux site reports its outbound TCP retransmits and segments, inbound out-of-order packets and TCP round trips. Counts are per request and include the three end probes. The first reading runs beside the first batch, and that batch's reply waits for it. Missing readings show a dash. Windows provides the application measurements only. The bandwidth figure is the best of three short transfers on a new connection, so the link can be faster. Below the table each site states whether the link counts as local network or internet and why, the [format](gpu-quickstart.md#local-networks-and-link-formats) of the values, the bytes of all model frames in the request, and the time spent on packing and unpacking. In a round's breakdown, packing on the coordinator belongs to `links`, unpacking there to `checking replies`, and both on the other site to `pipes and queues`.
* **Late shaders** are counted only with `MOENET_GPU_SHADERS=1`. See [late shaders](late-shaders.md).
* `MOENET_GPU_TIMING=0` also removes the native GPU times from the report.

The format is not limited to two sites. `sites` lists them in chain order and `links` has one entry per measured connection with `from` and `to`.

### Batches computed together

A native worker may compute several waiting prompt frames as one larger batch. The width on the network and the width on the GPU then differ, and the report keeps both. For worker slot `k` the batch columns have these extra entries:

| Column | Meaning |
| --- | --- |
| `execution`k | Which run of the GPU the frame belonged to, named after its first frame |
| `frames`k | Number of frames in that run |
| `computeRows`k | Rows computed at once. `rows` is the width of the frame |
| `execution`k`Ms` | Time of the whole run in the worker, with its checks |
| `decode`k`Ms` | The backend's decode call alone, with copies to and from the card |
| `gather`k`Ms` | Wait for more frames while the card was free |
| `backlog`k`Ms` | Wait of the first frame while the card was busy |

* The four times are only in the row of the first frame, so that each run counts once. They are read on the host's clock and aren't GPU timestamps.
* A frame computed on its own has none of these entries, and neither has a report from an older release. Its GPU width is its frame width.
* `moenet report` lists these runs in a table of their own. They're left out of the GPU and pipe times per batch.
* The placement observations list them under `executions` with both widths. They never count as observations of the frame width.

### Flash requests

A Flash request over the [registration port](flash-packages.md#automatic-placement) leaves the same report in the same folder on every reporting site. Read it with `moenet report` or `moenet report --compare`. These details apply to Flash.

* A site can have more than eight GPUs, and all of them have their times. Nano uses eight timing slots per site with older readers. A matched chain can report more when all readers advertise wider tables.
* The worker never learns the length of the prompt during a request. The combined report gets it from the coordinator. A worker's lone report shows prompt and output together.
* When experts of a layer sit on another card, a line says which card keeps them and how much memory they take. Their computing time is part of the card that owns the layer. The native worker doesn't time them separately.
* `Allocated by the native workers` lists weights, state and scratch memory of each card, also for cards without sensor readings. The decoder with its draft model is listed beside the coordinator's card.
* `Hand-over from the card before` says which cards get their batches through [shared memory](mistral-5-flash.md#hand-over-between-local-cards) and which through the site process. With shared memory a card's time begins when the site process learns that the card before it has finished.
* With matching builds and reports enabled, each active Flash link measures startup bandwidth **on the inference socket before the first activation**. Five small round trips establish latency, then two transfers in each direction estimate application throughput. Probe size follows the configured prefill frame, capped by the report echo limit on coordinator connections. Adjacent peer hops take turns, and Windows measures its active links in sequence. A link with only control traffic retains its setup latency. Older peers keep the earlier setup behavior.
* Set `MOENET_FLASH_REQUIRE_PROBES=1` on the registration server to require this capability for enrolled Flash trials. Old workers are refused before automatic placement. The server checks report negotiation again on each inference socket. A failed direct probe switches to the relay before inference. If a required coordinator probe fails, the request stops before sending activations.
* The report stores directional opening rates in `startup.upMbps` and `startup.downMbps`, the test size in `startup.batchBytes`, and latency under `rttMs.start`. After the last model frame is acknowledged the coordinator measures its links in parallel and asks the workers for their closing samples. The closing estimates use the existing `upMbps` and `downMbps` fields. All rates include application overhead. Neither phase contributes model bytes. Setup and reporting add elapsed time outside generation. See the [compression comparison](flash-compression.md) for how to interpret these rates.
* Both sites can keep their loaded models between requests. `request` counts the requests of one load, and `reused` marks those that found everything loaded.
* When the request fails before the handshake, only the coordinator writes a report. The workers had no part in it and keep waiting.
* `links` lists each direction by site index, with the coordinator at 0. Active direct hops and coordinator links report RTT distributions, bandwidth estimates, link class and reason, format, model bytes, packing and unpacking times, and TCP counters where available. Missing readings stay unknown. A control-only coordinator connection measures RTT without a bandwidth probe. A prepared peer marked `standby` carries zero model bytes and reports only setup latency. Heartbeats, control and probes are excluded from model bytes.
* `through the coordinator` identifies a relayed boundary. Its traffic is counted on the two physical links. Each round's `links` time includes transit and coordinator repacking across the whole path. A link's RTT is a separate round-trip measurement. Clocks on different machines are never subtracted to estimate one-way delays.
* When one worker of a relay fails or is lost, the others still get each other's parts, and `missing` names the lost one. A worker without reports is listed there too.
* Manual private chains outside enrollment do not exchange run reports. Enrolled direct peers do. For Flash use `moenet report`. The older `tools/gpu-telemetry.mjs --run` command accepts Nano reports only.

The coordinator and the worker must both offer the report. With an older version on the other side the request runs as before, and each new site writes its own part. A worker started with `--no-report` neither writes nor sends one.

## Join two logs

Direct sites do not exchange reports. Their timing lines stay on each machine, and the Linux operator can supply a filtered log after the run. Only share it with a trusted operator. Sequence numbers, positions and batch sizes reveal request lengths and draft activity.

### Record a session

Start the Windows registration server with its default timing enabled and capture stderr. The server process writes the timing lines. The separate `run` command only submits a request. Save the lines for one measured request in `request.log`, including its `MOENET_GPU_TIMING_ID` line. For an existing trial use its per-request `stderr-4096.txt`. Keep the inference JSON from the same request.

On Linux, add `MOENET_GPU_REMOTE_TIMING=1` to the usual resident worker command. Keep any existing state, model directory and GPU options.

~~~sh
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker \
  --profile mxfp4 --cache-only --allow-inference --resident 2>worker.log
grep -E '^(MOENET_GPU_(TIMING_ID|REMOTE) |W[12] MOENET_GPU_SEGMENT )' \
  worker.log > linux-timing.log
~~~

Keep one Linux route per log. A resident primer may precede the measured request. If placement changes and workers reload, split the log at the new timing ID. The worker records queue and service durations on its monotonic clock. Host clocks need no synchronization. Set `MOENET_GPU_TIMING=0` to disable timings.

### Combine the logs

Run this from the repository root on Windows after receiving the filtered Linux file.

~~~powershell
node tools/gpu-telemetry.mjs --report trial.json --windows request.log --linux linux-timing.log
~~~

With a complete run report of two sites, `--run REPORT` replaces both logs: `node tools/gpu-telemetry.mjs --report trial.json --run REPORT`.

Add `--frames` to include per-exchange data. In a prebuilt Windows package use `.\bin\node.exe` in place of `node`. The command prints JSON. It checks sequence, worker index, position, row count and byte counts against the inference report. When both logs carry timing IDs, it also checks the ID derived from the shared route handshake. Alpha.10 logs lack this ID. Verify the operator supplied the right session if `sessionIdMatched` is false.

### Read the joined logs

* `wanAndRemoteMs` is the window between completion of the Windows worker and receipt of the complete reply. It includes socket scheduling and both directions of transfer.
* Each worker's `nativeMs` covers native segment computation, including host validation and synchronization. It measures elapsed time in the worker. Isolating GPU kernels requires a device profiler.
* With detailed Linux timing enabled, `queueMs` per worker measures waiting after its input becomes available. `serviceMs` measures supervisor dispatch through the worker reply, including IPC. The aggregate `queueMs` also includes the ordered reply queue. `ipcAndHostMs` is total service time minus native time.
* `remoteMs` covers the complete frame on Linux through readiness to send the response. The transport residual is `wanAndRemoteMs - remoteMs`. This includes WAN transit, TLS, buffering and endpoint scheduling outside the measured Linux interval. A pure network RTT requires a separate measurement.
* Alpha.10 and workers without detailed timing provide only `transportQueueAndHostMs`, the combined interval left after subtracting Linux native execution. Use the separate `transportResidualMs` field only when `detailed` is true.
* The summary reports means, medians and 95th percentiles in milliseconds per frame. `byProposals` groups decode frames by proposed tokens. `marginalCosts` reports adjacent differences of medians in microseconds where the inference report includes step timing. Check sample sizes and compare matched prefixes. Group differences can reflect changing load or draft quality. Prefill frames overlap, so adding their durations overstates wall time.

When return mode changes on a resident connection, Linux starts a fresh timing ID and resets the frame sequence. You can supply the complete Linux log across those changes and one measured Windows request. The join requires exactly one matching Linux timing ID. Head returns report request and reply bytes separately.
