# Mistral 5 Flash compatibility plan

Flash is an offline target. The planner, tensor partitioner and activation codec are available for development. Every Flash plan has `executionEnabled: false`. The registered decoder still accepts its existing Nano profiles. No changes to the hardware allowlist, trust policy, default model, device drivers or Nano wire version are needed to use the offline tools.

## Start with the actual pool

Use Node 22 or later from the repository root. These commands read snapshots without contacting workers or allocating GPUs. An exit code of 2 means the layout does not fit. Invalid inputs return 1.

~~~powershell
node tools/flash-plan.mjs examples/flash-capacity.json
node tools/flash-plan.mjs examples/flash-workers.json --context 32768
node tools/flash-plan.mjs examples/flash-workers.json --context 1048576
node tools/flash-plan.mjs examples/flash-workers.json --context 1048576 --no-mtp
node tools/flash-plan.mjs --run saved-private-run.json --context 1048576
~~~

The first file models a Windows coordinator with 23 GiB available and one Linux host with four R9700s, an RTX 4090, a B70 and a B50 in the enrolled order. The second adds **three independent workers**, each with a 24 GiB card. Their GPU models are unspecified. Each host has its own device namespace. [Intel's adapter guide](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/intel-arc-pro-b-series-graphics-quick-reference-guide-v1-0.pdf) lists the B70 and B50 memory sizes.

| Inventory | Total budget | Context including output | MTP | Whole-layer result |
|---|---:|---:|---|---|
| Original eight GPUs | 223 GiB | 32,768 | on | 18.60 GiB of device overages |
| Original eight GPUs | 223 GiB | 1,048,576 | on | 33.31 GiB of device overages |
| Three additional workers | 295 GiB | 32,768 | on | Fits |
| Three additional workers | 295 GiB | 1,048,576 | off | Fits with all 11 GPUs |
| Three additional workers | 295 GiB | 1,048,576 | on | First R9700 exceeds budget by 0.725 GiB |

These estimates assume all remote VRAM is available. Replace `freeBytes` with pre-load probe values. `vramLimitBytes` always caps that reading. `--run` imports only the participating devices, budgets and backend identifiers in a saved `placement`. Costs measured on Nano would bias a Flash layout. Only supply `layerMs` measured for the matching Flash profile, row count, context and backend. Keep private reports outside Git.

With MTP at 1M, 261.56 GiB is spread over 295 GiB but a single 32 GiB GPU needs 32.725 GiB. The proposed ranges are one routed group on Windows, 26 at the lab and three per new worker. With no MTP, Windows can take two, the lab takes 25 and the new workers still take three each. If each remote GPU has 1 GiB in use, the no-MTP case still fits and the MTP deficit grows to 1.725 GiB. The coordinator with MTP uses 22.83 GiB. If only 23 GiB is physically free that leaves less than the preferred 512 MiB cushion. A 32 GiB card in place of one new 24 GiB card also fits the 1M MTP estimate with 1 GiB in use per remote GPU. All results need a fresh probe before actual admission.

The existing `chooseLayers` solver assigns contiguous whole groups. `rankGpuSubsets` ranks candidate rosters, tries a 512 MiB physical reserve and reprices an eligible previous layout. `sites` keeps the supplied host order, groups its GPUs for IPC and applies the eight-card limit independently per worker. It bounds the offline subset search to 12 remote GPUs. A route with `devices` alone is the original two-site case. `closest.shortageBytes` sums positive per-device deficits. `extraCard` estimates one new GPU in the original Linux host with permission to reorder its cards for planning. `siteRanges` describes contiguous host ownership in a multi-site snapshot. Plans have no network timing assumptions and cannot authorize transfers.

For the crowded R9700, `closest.expertMove` suggests a future local alternative. The two MXFP4 matrices per expert occupy 11,698,176 bytes. Moving 128 pairs from a single group to the second R9700 would free 1.395 GiB and leave approximately 0.67 and 2.81 GiB on the two cards under ideal conditions. The diagnostic requires a compatible backend on the same host. It reserves 512 MiB on each partner, rounds to groups of 32 experts and excludes IPC buffers and execution costs. It never marks a failed layout feasible. A future worker can send the projected latent vector and selected indices through local IPC, then combine weighted outputs in stable top-k order. Keep all routing, KV, rollback state and shared experts on the owner. Verify local device transfer support, peer access, temporary memory and arithmetic before admission.

## Model and engine

[Mistral 5 Flash](https://docs.mistral.ai/models/mistral-5-flash) has about 422B parameters, with 24B active per token. The [published checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) supports text and images. The first Moenet target is text only. The [model parameters](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/params.json) specify the following differences.

| Component | Flash requirement |
|---|---|
| Positions | Up to 1,048,576 including generated tokens. Reserve space for verification and rollback. |
| Residual | Three streams of width 5,632. A float32 input row occupies 67,584 bytes before framing. |
| Trunk | 92 operations map to 52 GGUF blocks, with 40 recurrent GDP blocks, 12 sparse attention blocks, 36 routed FFNs and four dense FFNs. |
| Attention | 32 query heads, one 256-dimensional KV head, 8 indexer heads of width 128 and top 2,048 positions. |
| GDP | 40 heads of 128 by 64, convolution width 28,160 and kernel length four. Check decay floor, gate and state precision. |
| Experts | 512 routed, 10 selected, one shared. Latent width 1,536, expert width 7,168, squared ReLU with clamp scale 16. |
| Routing | Apply correction bias in logit space for selection. Renormalize the original sigmoid weights and scale by 3.16. The existing Nano ABI uses score-space correction. |
| Output | 262,144 vocabulary entries, independent output matrix, FP32 logits, one MTP block with configured depth three. |

The [reference vLLM implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview) targets SM90 or SM100/103, with different expert, attention and GDP kernels on Hopper and datacenter Blackwell. Its roughly 241 GiB source checkpoint and tensor-parallel deployment guide describe a different artifact and hardware topology. Use its outputs and pinned llama.cpp b13735 NemoChonk as references. Keep the existing Windows and Linux worker architecture for SM120, HIP, SYCL and Vulkan. Every backend needs its own capability and correctness check.

## Files and memory accounting

Use the [pinned GGML revision](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF/tree/0ae3ff0111b4c61970dbc979d863cb626a465179). The exact filenames, source SHA-256, header lengths and header digests are in [flash-model.mjs](../runtime/wan/flash-model.mjs). The three text parts plus the MTP file total 242,782,041,504 bytes, about 226.11 GiB on disk. The planner charges aligned tensor payloads, including MTP's separate embeddings. It excludes metadata and vision weights. Retain the [model license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md) with the model. Moenet's MIT license covers the code.

~~~powershell
node tools/flash-split.mjs --from SOURCE_DIRECTORY --plan
node tools/flash-split.mjs --from SOURCE_DIRECTORY --out NEW_DIRECTORY
~~~

The first command verifies file lengths and header hashes only. The second requires all source files and `LICENSE.md` or `MISTRAL-LICENSE.md`. Allow another 227 GiB plus filesystem overhead beside the source. It streams a private staging tree, checks all source digests, verifies each output by reading it back, then renames the tree. The manifest is `flash-layout.json`. Block 24 crosses source shards. The spine owns blocks 0 through 2, token embeddings and output projection. Each of the 36 routed groups owns its block and intervening blocks before the next group. The tail owns blocks 50 and 51, final read and normalization. The draft file stays byte-identical. Only header planning and small synthetic writes have been checked so far.

Budget 1,280 bytes per token per sparse layer for FP16 K, V and index keys, including a thirteenth layer with MTP. Budget FP32 recurrent matrices and convolution history for each rollback snapshot. Defaults are seven rollback slots plus the current state, 1 GiB of scratch per device and the existing backend reserve (512 MiB for known Intel cards and 768 MiB otherwise). The official settings permit lower precision for some cache components. Keep FP16 estimates until the exact representation, scale metadata, peak workspace and long-context quality are verified.

## Delivery and validation gates

1. **Offline adapter.** Keep separate model identity, partition hashes and activation geometry. Reproduce the header-derived ledger, placement and codec tests. Validate the full streaming split on local storage before distributing any shards.
2. **Target-only reference.** Pin the tokenizer, chat template, end tokens, normalization and source revision. Capture teacher-forced routed IDs, weights, recurrent state and logits from short inputs. Port the logit-space router and Flash shapes behind a versioned backend capability. Keep the original Nano ABI and fixtures. Reject unsupported profiles before loading.
3. **Local execution.** Port the spine, tail, sparse indexer and cache, GDP rollback and expert shapes across the supported kernels. Start with float32 links and no draft. Check through the sparse attention threshold, chunk boundaries and repeated requests. Validate per-GPU runtime peaks. Add same-host expert splitting only after checking the whole-layer path.
4. **Multiple registered sites.** The current registered GPU session selects a single remote host. Bind a model digest, roster epoch, exact layer ranges, codec, return mode, row bounds and capacity to an authenticated plan. Require every participating worker to verify its files, GPU identities and free memory before activation. Establish mutually authenticated adjacent links with scoped session credentials. Use IPC within a site. Retain the return path to the coordinator for sampling. Account for every hop's measured latency, serialization and queueing when ranking routes. Replan between requests after joins or departures. Fail a lost in-flight request and discard incompatible KV state. Activations and routing metadata remain sensitive to participating operators.
5. **Speculation.** Validate the Flash-specific MTP input and head, depth three, rejected draft recovery, exact rollback and verification masks. Compare recorded-prefix hashes for identical target execution and batch shapes. Evaluate cross-backend KL, top-token agreement, task accuracy, instruction compliance, copying, contradictions and repetition separately. Retain a no-draft reference.
6. **Scale and release.** After hardware testing is authorized, progress from short prompts to 16K, 32K, 128K, 256K, 512K and 1M total positions. Require dedicated residency, no CPU fallback, memory headroom and validated outputs at every step. Repeat Nano regression tests on the same builds. Release both binaries from one revision only after checking pinned artifacts and the packaging guide.
