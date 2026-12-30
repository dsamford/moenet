# Paired WAN quality checks

Use these short probes alongside the long handover. They test whether varying the activation format changes the answer on different tasks. They measure greedy completions of the Nano model on synthetic records, with no user data or CPU reference.

## Run on the Windows coordinator

Use Node 22 or later in the project or package root. The local server needs the quality suite update. Its status includes `qualitySuite: 1`. Connect an approved resident Linux worker with cached MXFP4 shards, head returns and permission for inference. Each selected format must be in its advertised capabilities. The worker must be ready on an internet link. The coordinator chooses the layer placement from the live budgets.

```powershell
node tools/gpu-quality-suite.mjs --list
node tools/gpu-quality-suite.mjs --worker WORKER_CODE --formats float32,bf16,int8,int8:bf16 --out results/local/quality-01
node tools/gpu-quality-suite.mjs --score results/local/quality-01
```

Replace `WORKER_CODE` with the 16-character enrollment code. Use a new output directory for each run. The last command only reads local evidence and recomputes the scores. The initial command that performs inference writes `plan.json`, one private report per case and format, `summary.md` and `summary.json`. A complete live run releases the resident worker after the final request. Use `--keep` to leave it available for another prompt. Use `--reuse` to start from an idle, compatible resident session. Only one client should enqueue requests during the comparison. If the suite is interrupted, inspect worker status and retained files before retrying. The runner refuses to release an unrelated or busy session.

### Options

| Option | Behavior |
|---|---|
| `--formats` | Comma-separated activation formats. Defaults to `float32,bf16,int8`. The first item is the quality reference. `int8:bf16` uses INT8 for prefill and BF16 for verification. |
| `--tokens` | 4096 by default. Also accepts 16384 for a longer variant or an existing 16K session. |
| `--output-tokens` | Up to 32 tokens by default. Choose a cap between 16 and 256. The answer record may finish earlier. |
| `--draft` | Defaults to `fixed-4`. Use a separate directory for another controller, for example `--draft cost`. |
| `--cases` | Optional comma-separated subset, for example `ledger,python,unknown,spanish`. |

The full four-format schedule has 48 requests, each at 16 prompt rows and pipeline depth 12. The runner cycles the starting format once per case and sends only the case ID to the local coordinator. The three notes span the beginning, middle and end of the prompt. Numbered depot entries fill the gaps. The normal native decoder checks the true token count. Keep the prompt cap, model, return mode, draft policy and hardware consistent when comparing formats. The first cold run includes worker startup. Use the separate throughput trial for performance comparisons.

## What the suite measures

| ID | Task |
|---|---|
| ledger | Update inventory using signed changes. |
| revision | Apply approved corrections without accepting a rejected one. |
| python | Trace a filtered list comprehension and slicing. |
| catalog | Return typed fields and the latest state as JSON. |
| unknown | Abstain when facts for another project are the only numbers. |
| meeting | Find the earliest feasible common time. |
| route | Retrieve three keys in a requested permutation. |
| order | Deduce a complete ranking from pairwise constraints. |
| spanish | Answer a question about Spanish records in English. |
| threshold | Classify values at inclusive and exclusive boundaries. |
| table | Filter rows, rank and apply the requested tie break. |
| units | Convert dimensions and calculate an area. |

Each question asks for an answer followed by `[END]`. The decoder still uses its ordinary end-of-generation token or the output cap. Keep the complete generated text for review.

- **Value match** checks the entire record before the first marker, or the entire completion if the marker is missing. Text ignores outer whitespace and case for this metric. JSON answers must have the correct types and contents. Object key order and spaces are immaterial. Duplicate keys fail.
- **Record pass** also requires the marker, exact capitalization, no ten-word prompt copy and no repeated six-word phrase within the record. Any additional explanation or contradictory value inside the record fails the exact-answer check.
- **Raw pass** also requires no generated text after the marker other than whitespace. Inspect continuations separately, especially for a client that does not stop at the marker.
- **Paired changes** are per-case wins and losses compared with the first format. A change to the displayed answer field is distinct from a change to later generated tokens. The summary reports the number of prompt checkpoints with the same greedy choice on the shared prefixes. It also identifies placement changes.
- **Scope** is 12 fixed synthetic tasks with one expected answer each. Report per-case failures and inspect any changed hardware or draft policy before attributing a difference to compression. Output equality on these probes cannot establish general model equivalence or replace the long-form instruction, contradiction and repetition checks.

## Offline checks

```powershell
node --test test/gpu-quality-suite.test.mjs
node --test --test-name-pattern "resident session changes public quality" test/run-report.test.mjs
```

The first test pins the combined hash of the 24 prompts, covering both supported lengths. If changing a note or the instruction text, use the pinned Nano vocabulary and the `tools/token-window.cpp` helper with `--lines` to count each prompt including the native BOS policy. Adjust the base token count in `tools/quality-cases.mjs`, then verify all lengths and update the test hash. The second test exercises resident case changes and shared-report isolation with stand-in GPU workers over mutual TLS.
