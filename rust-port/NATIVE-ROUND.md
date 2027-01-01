# Native target rounds and multi-card qualification

Use the Rust device worker. Do not load an external inference library, a replacement runtime, or a C adapter. An independently built fork or Radiance executable is a separate comparison. Device drivers are still required. [DFlash2 and MTP](DFLASH2.md) describes the model pins, features and two request formats. [The R9700 guide](R9700-HANDOFF.md) covers HIP kernels. [The Rust transport](transport/README.md) covers mutual TLS.

## Split the target over two GPUs

The first device in a stage owns the residual, attention history and recurrent state. On the second device, set `tensor_parallel` on one helper. This partitions **every target block**, including recurrent-only blocks. Each device receives half the output channels for each applicable mixer output, dense FFN up/down, shared FFN up/down and latent-up projection. Each half retains its entire K dimension. Both devices issue work before the join. Their FP32 results are interleaved by raw bits, with no extra reduction or re-quantization. Input QKV, attention scoring, recurrent updates, routing and final combination still run on the owner. The path splits work in each layer without claiming that every operation or parameter is split evenly. The opt-in setting also works in a standalone MTP plan. The DFlash2 graph fits on a single draft device.

For an initial two-card test, insert the following array as `plan.stages[0].helpers` in the existing single-stage request. Replace the sample product, address and budget with the probe result and the intended per-device budget. The owner also needs an explicit PCI address. Keep the owner and helper on different cards. The helper shares its scratch with expert execution, with distinct live ranges for outstanding expert products. A second tensor helper for the same stage is rejected.

```json
[{"device":{"backend":"hip","index":1,"product":"REPLACE","pci":"0000:02:00.0","path":"matrix","budget_mib":16384},
  "transfer":"staged","tensor_parallel":true,"blocks":{}}]
```

* Start with `blocks: {}` and paged experts on the owner. Next, add existing ordered expert assignments by block for expert and tensor work together. Expert-assigned blocks have static owner/helper shares, except for the existing border-owner paging mode. Check budgets before adding assignments.
* Keep HIP sessions staged. Omitted transfer and `"auto"` skip direct probes and DMA when either endpoint uses HIP. Require zero peer bytes in those cases. Only `"transfer":"peer"` requests strict HIP DMA for an isolated [qualification run](HIP-SAFETY.md). Helpers require both directions. On other backends `"auto"` may stage an unavailable link. Require positive peer bytes and zero staged bytes for every `column_parallel` entry on a peer run. Check `expert_exchange` independently when expert IDs are assigned.
* Keep the CPU/GPU load logs. One hardware run is insufficient to promote this layout. Its extra transfers can outweigh the arithmetic savings on a slow link.

## Verify the complete round

One `moenet-gpu generate REQUEST.json RESULT.json` invocation runs prompt processing, draft commits, proposals, target verification, correction, rewind and further generation through EOG or the cap. Build with `qualification` and the device feature. Generation uses up to seven guesses because the target rollback history is seven. A standalone DFlash2 proposal can use all fifteen masks. The per-layer compute, batched vocabulary projection, argmax and stochastic selector run on the GPU. The coordinator still owns control flow, tokenization, target embedding lookup and the established FP64 final readout. The qualification path stages readouts between the target and drafter. It is not a single captured GPU command. Outside audit mode, the target decision transfers four bytes per evaluated row instead of 262,144 logits.

For [distributed Nano DFlash2](DISTRIBUTED-DFLASH2.md), use the same request and add pinned remote intervals at the top level. Use one fresh listener per interval. The round audit checks the remote row and rollback counters as well as the local layout.

Greedy decoding is the default. To use temperature, top-k and nucleus sampling, add this top-level entry to the **same** control and candidate requests.

```json
"sampling":{"temperature":0.7,"top_k":32,"top_p":0.95,"seed":1234}
```

Use a positive normal `f32` temperature up to 100, top-k 1 through 32, top-p in (0,1] and a u64 seed. Use an integer seed below 2^53 for JSON tools. Sampling normalizes within the top-k shortlist before top-p truncation. A draw is keyed to the absolute target position. The target samples as it would with no drafter, retains a matching prefix, then supplies its own correction or bonus. A rejected guess never consumes a future draw. No proposal distribution is used as the target distribution.

Mistral recommends temperature 1 with min-p 0.005 for this model. `min_p` keeps every token that is at least this share as likely as the best one, and replaces `top_k` and `top_p`:

```json
"sampling":{"temperature":1,"min_p":0.005,"seed":1234}
```

The number of kept tokens has no limit, so the worker reads the complete scores of each verified row (1 MiB) and draws on the CPU.

To grade answers, add `"return_completion":true` to the top-level generation request. The private result file then includes `completion.ids` (all emitted target IDs, including EOG if emitted), `completion.text` (decoded without control tokens), and `completion.valid_utf8`. A cap can cut a UTF-8 sequence. In that case the displayed string has replacement characters and the IDs retain the original bytes. The default report and stdout omit completions. Store answer files privately. The audit checks the ID stream against the reported SHA-256. Grade with a separate fixed rubric, including correctness and truncation.

For a strict audit, remove the entire `draft` object for the control, run unmodified input and set `MOENET_PREFIX_CHECK` to the exact tokenized prompt length including BOS. Run first with a short prompt and then 16,384 + 1,024, including a nonrepetitive prompt that forces rejections. Use distinct new files and a private directory.

```sh
export MOENET_PREFIX_CHECK=16384
MOENET_GFX1201=off "$worker" generate control.json control.out > control.log 2>&1
MOENET_GFX1201=all "$worker" generate candidate.json candidate.out > candidate.log 2>&1
node rust-port/tests/native/round-audit.mjs control.json control.out control.log candidate.json candidate.out candidate.log
unset MOENET_PREFIX_CHECK
```

Check the target first in isolation, then MTP, then DFlash2, then two GPUs. Repeat for greedy, top-k 1 and fixed-seed sampling. Hold target shards, prompt, sampler, cap and tokenization constant within each comparison. Checkpoints and the retained decode logit stream must match byte for byte. For general text include a run with a nonzero rewind count. In timing runs disable the audit. Prompt rate is prompt tokens / prefill seconds, output rate is (generated − 1) / decode seconds. Report startup separately. `device_bytes` contains per-stage target owner estimates. `speculation.draft_device_bytes_upper_bound` separately counts the draft, including its head and embedding. Read helper allocations and actual free memory separately.

## R9700 regression matrix

Use the previous seven layers and the identical input sequence. Treat the lab's 4, 16, 128, 512 and 1024-row numbers as historical. Preserve the separate nine-block test. After the single-card qualification in [R9700-HANDOFF.md](R9700-HANDOFF.md), run the following with a fresh output path and a matrix-plan file whose inputs cover all widths.

```sh
node rust-port/tests/native/r9700-ab.mjs --worker "$worker" --plan "$PLAN" \
  --out "$PWD/results/local/rdna4-seven" --widths 4,16,128,512,1024 \
  --profiles off:matrix:experts:dense,reuse:attention,index:recurrent:router:all --starts 3 --wait 120
node rust-port/tests/native/r9700-gap.mjs results/local/rdna4-seven/summary.json
```

This tool measures native Rust against its own off profile. Compare to a separate HIP executable only after matching the layers, weights, activation type, input rows, transfer policy, clocks, power cap and timing boundary on the same cards. Never count a noisy start as evidence of a win. Check the emitted profile, GPU target, replay and output hashes. Do not extrapolate from kernel timing to chat throughput.
