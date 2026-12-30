# Comparing return size and history drafting

## Prepare the enrolled Linux host

Use the two matching alpha.12 archives, the existing enrollment, and the same model directory and VRAM limits as earlier runs. Keep the existing options for any nondefault paths. If upgrading from alpha.10 or earlier, the additional file is `nano-tail-mxfp4.gguf` (311,211,040 bytes). The server derives it from the pinned MXFP4 spine. Both sides check its digest. The normal four V4 shards and manifest stay unchanged. The separate sync can resume and reuses an identical cached file.

~~~sh
./moenet verify && ./moenet inventory || exit 1
# Only if the tail is missing
./moenet --worker --profile mxfp4 --sync-only --tail || exit 1
MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident --tail 2>"alpha12-$(date +%s).log"
~~~

`--tail` during resident startup permits both return modes. It never fetches missing files. Keep the process open across the entire series. To continue using full returns only, omit the tail sync and the worker flag. The Linux host needs free memory for the extra tensors and recurrent state on the last card. The planner charges that GPU for the tail file, both recurrent layers and scratch. Windows conservatively budgets the whole spine.

## Run from Windows

Use the registration server with the same state, port and MXFP4 profile. Check `list` for the expected enrollment, both devices, `ready`, `tail: true` and zero bytes of transfer in the inference session. Substitute the enrolled code. Each run queues one job. Wait for `resident` and check the report path before submitting another.

~~~powershell
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --rows 16 --pipeline 12 --draft marginal --return full --out primer.json
# After the primer completes
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --rows 16 --pipeline 12 --draft marginal --return full --out control.json
~~~

Start with `full` and run marginal and history, then switch to `head` for history and marginal. Finish with a second `full` marginal control. Each return change drains and reloads both GPU pools over the same authenticated connection. Run a fresh 256-token primer after every change. Discard all primers. Changing only `--draft marginal` to `--draft history` reuses the loaded models. An omitted return option keeps the current session mode or starts with full replies. Use `release CODE` after the series.

Both paths send three FP32 residual streams through the routed layers. In head mode the last worker also runs dense layers 38 and 39, the hyperconnection read and final normalization. It returns a single 3,072-value FP32 vector per row. Vocabulary projection, MTP and greedy verification stay on Windows. There is no wire quantization. Computing these layers on a different GPU can change rounding and later tokens. All workers remain trusted with activations. TLS protects traffic in transit.

## Compare measurements

Use this tool for the marginal, history, reduced and combined policies in the table below. The [fixed-three and adaptive trial](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-quickstart.md#compare-fixed-three-with-adaptive) uses a separate procedure. The comparison rejects changes to the model and MTP head hashes, the per-GPU placement and the reported worker list. Native report identities include the backend, kernel path, expert format, architecture, driver and hashes of both binaries. Every run must provide the same level of worker information. A series of legacy reports with no worker list remains usable, but its worker identity cannot be verified.

Use the Northport extended handover, MXFP4 weights, 16,384 prompt tokens, 4,096 generated tokens, 16 prompt rows and pipeline depth 12. Keep the same Windows GPU, both Linux GPUs, placement and WAN route. Prime each new resident session before timing. Capture Windows stderr with `MOENET_GPU_TIMING=1`. Include the timing ID and all exchanges for each measured request in a separate log.

| Label | Draft policy | Return mode | Reply payload per row |
|---|---|---|---:|
| marginal | marginal | full | 36 KiB |
| history | history | full | 36 KiB |
| reduced | marginal | head | 12 KiB |
| combined | history | head | 12 KiB |

Save `gpu-16384-4096.json` and `stderr-4096.txt` in each measurement directory. Pass directories in acquisition order. For example, this sequence brackets the variants with two marginal controls.

~~~powershell
node tools/gpu-return-comparison.mjs marginal=control-1 history=history-only combined=both reduced=head-only marginal=control-2 > comparison.json
~~~

Repeat in reverse order to check drift. A single marginal directory also works for inspecting a historical control. The tool checks identities, layer coverage, warm reuse, token counts, recorded frame sizes and speculative commits. A replay, incomplete decode, duplicate trial or changed placement invalidates the comparison. Each history proposal must be reproducible using only previously committed output. Inspect `bySource` for accepted proposals and target corrections.

Each `versusMarginal` entry compares one run with a nearby control. Positive savings favor that run. Check both controls separately and compare their own results before attributing a gain. Throughput counts the 4,095 tokens following prefill. Payload totals include the 16-byte frame headers and exclude TLS and TCP overhead.

Review `byRequestRows` and `fourRowQuarters` for latency variation at equal request widths. Before-reply time includes transmission, Linux work and waiting for the first reply chunk. Return tail measures the remaining receive time. Both can vary with host load and link conditions. The four quarters group sweeps by the starting token of each 1,024-token interval. Matching these settings cannot establish identical WAN conditions.

The tool rescans text and tokens using the [Northport quality checks](gpu-depth-experiments.md#quality-checks). Check absolute `gates.failed`, recovery, readbacks and fully correct dispatches even when `newGateFailures` is empty. A successful comparison can include failing answers.
