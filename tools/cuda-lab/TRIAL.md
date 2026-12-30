# Native CUDA draft trial

Use the existing two-card enrollment and a source-built Windows coordinator. Keep the same native INT8 worker binaries and model files as the two saved alpha.12 fixed-4 controls. The historical reports are private local files at `results/local/alpha12/fixed34-abba/four-a.json` and `four-b.json`.

## Check without a live session

```powershell
node --test tools/cuda-lab/trial.test.mjs
node tools/cuda-lab/trial.mjs
```

The first command uses simulated session data. The second validates the historical reports and prints their pooled rates. Neither submits work.

## Run with the two-site chain

Build and verify the coordinator using [the CUDA guide](../../docs/cuda-coordinator.md). Start the verified Windows server with native draft kernels and overlapped prefill enabled. Keep GPU placement automatic. Use the enrolled Linux worker's existing verified MXFP4 cache and tail. On Linux, in the worker package directory, run

```bash
./moenet --worker --profile mxfp4 --backend native --experts int8 \
  --allow-inference --cache-only --resident --tail 2>linux-timing.log
```

On Windows use the 16-character code for the enrolled two-card worker. Wait for the worker state to reach `ready`. The check reads local status and GPU availability. The run command repeats those checks before submitting.

```powershell
node tools/gpu-cli.mjs list
node tools/cuda-lab/trial.mjs --check CODE
node tools/cuda-lab/trial.mjs --run CODE
```

The script leaves server settings and GPU budgets alone. It requests 16,384 input tokens, 16 rows, pipeline depth 12, fixed-4 speculation with a seven-position rollback window, warm-up, head return and the extended handover fixture. A 256-output-token primer loads the model. Two warm runs then request 4,096 output tokens each. The planner chooses the split and reviews memory between requests. A reload is recorded separately and the script allows one replacement, for a maximum of four submissions. A timeout ends monitoring after 20 minutes per request. Inspect the server before retrying because a request can still be running.

## Read the results

Each attempt writes to its own `results/local/cuda-native/trial-*` directory. The private request files include generated text. Keep the reports, source snapshot and logs private until reviewed.

* `comparison.json` groups throughput by actual layer split. A speed difference between unlike splits cannot isolate the effect of the kernels. Even with the same split the controls came from a different session, so compare load and link conditions.
* `*.summary.json` records the split, rebalance decision, system CPU percentage during the request, kernel counters and available GPU readings. `*.timing.json` contains the corresponding validated timing report when available. Alpha.12 Linux workers lack the newer shared reports. Use their separate timing log to distinguish remote compute from network time.
* Exit code 2 indicates a quality regression. Check absolute instruction, copying, contradiction and repetition gates even when unchanged. The historical controls already missed some instructions. Exit code 1 indicates a failed run or invalid evidence.

The harness never stops the server, releases a worker or changes enrollment. A resident worker times out after five idle minutes unless its operator releases it earlier.
