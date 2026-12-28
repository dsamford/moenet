# Base experiment · Mistral 5 Nano across AMD and NVIDIA

[Decision record](../README.md) / Required experiment and acceptance contract

**Use both vendors by default.** Automatically discover all eligible HIP and CUDA devices, place work by capability and verify that at least one supported AMD and NVIDIA pair can execute the *same* Nano request in either order. A load balancer that sends entire requests to different brands satisfies only the replica control. Release the mixed path only with measured execution evidence. This document sets the requirement. No local GPU result is claimed.

## A · Freeze the model and rights

| Item | Baseline |
|---|---|
| Model | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), Mistral 5 Nano Preview. Pin [001e8a39c5a0559a4da5683056bcc5547f0a2a18](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/commit/001e8a39c5a0559a4da5683056bcc5547f0a2a18) and verify all files against operator-approved digests. Never silently follow a moving branch or API alias. |
| Source of truth | [Mistral model card](https://docs.mistral.ai/models/model-cards/mistral-5-nano), [checkpoint configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json), [reference runtime](https://github.com/mistral/Mistral5-NemoChonk-Preview) and its [layer parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/common/layer_pattern.py). Record backend commit, device, compiler and driver for each run. |
| Task | Text first, n4-v6 tokenizer and pinned template, low reasoning effort explicitly selected, deterministic greedy control, then seeded sampling. No tools or external retrieval. 512 input, 128 generated tokens, cap at 8,192 total positions for the first trial. Track internal reasoning separately from text delivered. High and max effort, vision and 1M context require separate runs. |
| Artifact | 95.2B total, 6.7B active per model card. Native MXFP4 routed experts, MXFP8 trunk, reference FP8 cache. Baseline runs with multi-token prediction (MTP) off, then native three-token MTP on. A requantized GGUF or an HE-compatible integer version gets its own ID and quality test. |
| Limits | Begin with temporary internal testing, organization-controlled machines and public prompts. External volunteer use and hosted access require a rights decision. The calculator makes no network requests. |

The [Mistral 5 Ecosystem Open-Weight License, §§1–3](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) requires notices on copies and substantial portions. Retain them with each shard and derivative. It requires a separate license when the licensee or an affiliate operates a Model-as-a-Service business or aggregate affiliate revenue exceeds US$1 billion in any consecutive 12 months, subject to specified exceptions. One exception covers temporary internal testing, evaluation or benchmarking without making the model or derivatives available to third parties. A general API giving third parties meaningful input control raises the service issue. Evaluate each participant's role with counsel and Mistral before external deployment. Do not assume a relay exception covers running inference or that using public prompts makes the trial internal.

## B · Rebuild the expert boundary for Nano

The configuration's 72 sublayer symbols include 32 Gated DeltaProduct (GDP) mixers, eight sparse multi-query attention mixers, 28 routed expert sites and four dense feed-forwards. That gives 40 mixer blocks. The extra MTP path is separate. Counting all 72 as serial remote MoE layers would overstate the bank latency. [Configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) · [Model implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py)

1. Keep all three 3,072-wide residual streams, normalizations, router, shared path, GDP and sparse attention state with their owner. The routed shortcut reads the normalized pre-mixer state. Start independent work early and join before the block commits. Benchmark actual overlap with the mixer.
2. Preserve top-10 of 512 routed experts, selection bias, normalized sigmoid weighting, scale 3.16 and the shared expert. Keep the projection into width 768 and the final latent normalization and projection in the spine. Do not rotate routes to save bandwidth. [Reference routing](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)
3. Each routed expert expands **768 → 4,096**, applies the reference tanh-clamped squared ReLU with clamp scale 16 and contracts **4,096 → 768**. Preserve the reference cast and accumulation order. There is no separate SwiGLU gate projection here. The proposed protected path still has two dependent linear calls if the nonlinearity runs at the spine.
4. Keep MTP local to the trusted engine when measuring the bank. It contains its own MoE work. Charge its state, communication if remote and full draft cost. On rejection restore GDP recurrence and convolution history, sparse KV, index entries, position, draft and sampler state together. Compare resumed generation to a fresh run over the same committed prefix. [MTP implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py)
5. MXFP4 has block scales and floating-point semantics. Reinterpreting packed nibbles as signed INT4 changes the model. Implement a portable decode/reference operator first. Only claim deterministic encrypted operation for a separately reviewed compatible profile. Evaluate any conversion against native Nano on rare routes and end-to-end tasks.

**Two mixed execution designs.** On one authorized machine, let one vendor run the spine and some experts while the other runs complete routed experts. Across hosts, use one contiguous cut after a complete block. Test a cross-host expert variant only on a measured fast network. Sending the full hidden activation to an ordinary volunteer would disclose sensitive derivatives. Both mixed-machine designs require both participating devices to be authorized.

## C · What must fit

An inspection of tensor payload offsets in the [four published safetensors shards](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) gives the following inventory. These are tensor bytes, excluding headers, allocator overhead, kernels and backend repacking. Reproduce against a provisioned local directory with [weight-inventory.mjs](../tools/weight-inventory.mjs). Verify artifact provenance independently.

| Group | Bytes | GiB | Placement |
|---|---:|---:|---|
| Routed trunk experts | 47,915,728,896 | 44.625 | 14,336 individually addressable layer-experts |
| Other text weights | 10,150,420,926 | 9.453 | Include shared experts, routers, dense blocks, embeddings and output head |
| MTP | 1,878,470,656 | 1.749 | Prefer co-location with its required inputs and shared weights |
| Vision and bridge | 3,339,231,232 | 3.110 | Omit only for a validated text-only loader |
| All tensor payloads | 63,283,851,710 | 58.938 | Full artifact |

The thick spine with MTP needs about **11.20 GiB for weights alone** if it can omit routed trunk and vision tensors without extra copies. On a 16 GB decimal memory limit (14.90 GiB), only about 3.70 GiB remains for the OS, caches, staging, workspace and any precomputation. Do not assume the historical 23 GB hint applies to Nano. Measure a Nano-specific provider's full memory and I/O. Two 24 GiB cards cannot hold even the native text trunk in VRAM alone. Start with sufficient memory or explicitly model host offload.

- **Expert storage.** Each expert has two 768 × 4,096 matrices. Four-bit values plus one scale byte per 32 values give 3.1875 MiB per routed expert. Sixteen occupy only 51 MiB. One full routed set needs 896 workers at that limit, three replicas need 2,688. With 100 hosts, one copy instead averages 143.36 experts or about 457 MiB per host before runtime overhead. [Packed layout](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py)
- **State.** Under the cited FP8 reference layout, a 528-byte K/V row and a 132-byte index row at eight sites imply 5,280 bytes per position, 41.25 MiB at 8K, 165 MiB at 32K or 5.156 GiB at 1,048,576. A single FP32 GDP state copy across 32 × 24 × 64 × 128 elements adds 24 MiB. One BF16 convolution history with 32 × 16,896 × 3 values adds 3.094 MiB before speculation. Verify actual block padding, index sharing, checkpoints, MTP, allocator and per-backend layout. [FP8 cache](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py) · [Indexer](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/indexer.py) · [GDP state](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp.py)
- **Local offload.** A completely cold ordinary decode row selects 280 routed experts, up to 892.5 MiB of packed expert reads. At 7 GiB/s effective throughput that is 124.5 ms before compute with no hits. Replay real 10-way read groups across 28 stages and measure queue depth, layout, prefetch, PCIe and CPU execution. Nano's smaller experts make this a much stronger competitor than Mixtral's cold-weight estimate.

## D · What crosses the link

| Candidate boundary | One ordinary row, no framing | Interpretation |
|---|---:|---|
| Regional whole replica | Request and response stream only | No token-by-token round trip required |
| One block cut carrying three live streams | 36 KiB FP32 or 18 KiB BF16 | Preserve reference precision first. Add positions, masks, token feedback and any extra live tensors. At 512 input rows this is 18 or 9 MiB forward. |
| Complete routed experts at distinct destinations | 840 KiB BF16 | 28 × 10 × 2 directions × 768 elements × 2 bytes. One dispatch/return per routed site, no deduplication. |
| Split projection bank, **plain shape proxy only** | 5.195 MiB BF16 | 28 × 10 × 2 × (768 + 4,096) × 2 bytes. The expanded vector crosses twice. Measure encrypted representation independently. |
| Route hiding via all-expert execution | 51.2× nominal routed calls | 512/10 per position. Wire bytes and timing require their own experiment. |

For the proposed split with all routed sites remote and MTP fully local, 56 serial round trips per verification sweep remain even with shortcut overlap. One required request per expert per stage implies 560 calls per ordinary row before grouping. Independent 99.9% call success gives approximately 57.1% first-pass success, so co-location and retry cost matter.

| RTT | Propagation floor | Ordinary ceiling | K=3 ceiling, a=0.8 | Remaining at 5 tokens/s |
|---:|---:|---:|---:|---:|
| 0.5 ms | 28 ms | 35.71 | 105.43 | 562.4 ms |
| 2 ms | 112 ms | 8.93 | 26.36 | 478.4 ms |
| 5 ms | 280 ms | 3.57 | 10.54 | 310.4 ms |
| 12 ms | 672 ms | 1.49 | 4.39 | −81.6 ms |
| 30 ms | 1,680 ms | 0.60 | 1.76 | −1,089.6 ms |
| 60 ms | 3,360 ms | 0.30 | 0.88 | −2,769.6 ms |

The analytical K=3 chain with 80% independent conditional acceptance commits 2.952 tokens on average, including a bonus or correction. Neither the acceptance nor the speed is measured. The 5-token/s budget needs **under 10.54 ms RTT** before any other cost. A 500 ms burst-gap target needs under 8.93 ms even with perfect acceptance. Full coverage, slow uploads, unfilled slots and remote drafting make this harder. [Planning code](../tools/nano.mjs) · [General equations](02-feasibility.md)

As an economic comparison, Mistral's [preview launch prices](https://mistral.ai/news/mistral-5/) imply $0.00009216 for 512 uncached input and 128 billable output tokens, excluding extras. Use updated actual pricing and billed reasoning in procurement. A self-hosted fixed cost of $1.50/hour would require about 4.52 such completions/s to match that price before any traffic, failures or operating costs. A hosted API has a different trust boundary. The case for Moenet may be local control, access or resilience even if it cannot win on price.

## E · Hardware-agnostic implementation

**Current evidence.** Mistral's [reference engine](https://github.com/mistral/Mistral5-NemoChonk-Preview#known-limitations) documents Hopper and Blackwell with tensor parallelism. Native expert parallelism is unvalidated there. [Upstream NVIDIA support](https://github.com/vllm-project/vllm/pull/75326) merged. The inspected [MI300X](https://github.com/vllm-project/vllm/pull/75856) and [MI355X](https://github.com/vllm-project/vllm/pull/75400) ROCm changes were open at review. The latter rejects pipeline parallelism. Treat these as test candidates. A common runtime name does not imply a mixed collective works.

[Project Maya v1.2.34](https://github.com/mw00/project-maya/releases/tag/v1.2.34) and [its implementation report](https://github.com/mw00/project-maya/pull/1868) describe a Linux CUDA/HIP two-process expert helper in both directions using shared memory. This is a useful same-machine comparator with different quantization and host memory. It provides no WAN or native-profile parity evidence. Evaluate [llama.cpp Nano support](https://github.com/ggml-org/llama.cpp/pull/35028) and [MTP](https://github.com/ggml-org/llama.cpp/pull/35052) as local controls, checking feature coverage. Review engine and weight terms separately.

**Default backend contract**

1. Start a vendor-neutral coordinator. Enumerate isolated HIP and CUDA processes and a CPU oracle. Probe device architecture, driver, supported operations, dtypes, native or emulated MXFP4/FP8, memory, available bandwidth, latency, maximum rows, context, MTP rollback and confidentiality evidence. Never require a CUDA installation on AMD-only hosts. Enable both GPU families without feature flags.
2. Expose a versioned adapter interface for probe, load and verify shard, reserve, run block range, run grouped experts, snapshot, restore, cancel, release and health. Each runtime owns local packing, streams and allocator. Use portable unpacking and a high-precision accumulator reference to validate both implementations. Enable optimized kernels only after parity tests.
3. Keep tensor-parallel collective groups homogeneous and local. Connect AMD and NVIDIA processes using bounded host buffers and synchronized completion events on one host, or authenticated point-to-point framing on a private LAN. Never require CUDA pointers, vendor IPC handles, peer-to-peer DMA, shared driver ABI or a mixed NCCL/RCCL communicator across this boundary. Avoid shared host memory outside an authorized trust domain.
4. Encode a mixed stage handoff in canonical little-endian, contiguous [rows, 3072, 3] residual order with dtype, row positions, mask descriptor, last completed block, profile, epoch and sequence metadata. Validate all live tensors against an unsplit trace. Keep recurrent and KV data stage-local. Send sampled token IDs back to the first stage. Begin with native precision and K=0. For K=3, account for any duplicated embedding/head, draft feedback and rollback protocol.
5. For co-resident mixed expert execution, send [rows, 768] latent inputs with assignment indices, preserve router decisions at the spine and return one contribution per assignment in canonical order. Partition actual selected experts across devices. A grouped dispatch may reuse an input locally. Float profiles use agreed tolerances, exact integer profiles require byte equality. A heterogeneous step should never recompute a route differently on the helper.
6. Rank all compatible devices by measured service cost, capacity, queue and path. Use both by default when a split is required and the combination qualifies. Do not force a second hop when a whole replica best meets policy. In mandatory mixed tests refuse to pass on silent single-vendor or CPU fallback. In service return a declared replan or an explicit unavailable status.

## F · Release matrix

| Run | Configuration | Required evidence |
|---|---|---|
| N, A | Native NVIDIA and native AMD separately on sufficient memory | Same approved checkpoint, pinned template and prompts, real kernels, backend-specific cache use and numerical deltas. Record a gap if native support is missing. |
| AN, NA | One complete-block cut AMD → NVIDIA and reversed | Count work from both devices on one request and step. Record actual device times, consumed tensors and cross-link bytes. Compare each cut with unsplit logits and task quality. |
| E-AN, E-NA | One trusted host, each vendor leads in turn, both execute selected experts in a common block | Verify identical assignments, gathered contributions and absence of silent CPU fallback. Compare with local host offload. |
| Failure and privacy | Stop either backend, reject wrong revision, exhaust memory, interrupt draft verification, expire evidence | Correct cancellation, restoration, no duplicate output, no policy downgrade. An unverified device cannot enter a confidential route. |
| Cross-host | Same matrix on isolated 10/25 GbE, then shaped asymmetric links and actual authorized residential sites | Verified useful throughput, p95 pauses, prefill, resource and privacy budgets by direction. Do not expose development RPCs on the public internet. |

Require both vendors in the same CI release cycle. Include at least one datacenter and one consumer pair over time. Linux first is a planning choice based on demonstrated mixed runtime support. Add Windows, Vulkan and Metal through the same capability and qualification contract. Hardware agnosticism means portable semantics and scheduling across qualified devices. It cannot guarantee that every GPU fits every workload or that ordinary AMD or NVIDIA cards satisfy confidential execution.

[Experiment settings](../tools/nano-profile.json) · [Trace bookkeeping check](../tools/nano.mjs) · [Release plan](05-delivery.md)
