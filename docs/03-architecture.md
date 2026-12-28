# 3 · Architecture and protocols

[Decision record](../README.md) / [Feasibility](02-feasibility.md)

## 3.1 One network, separate permissions

[Mistral 5 Nano on AMD and NVIDIA](00-nano.md) is the required initial deployment profile. Detect both ROCm/HIP and CUDA by default, with per-device executors and a common tensor contract. Require a mixed run within a single request for qualification. Keep GPU brands out of privacy policy and compare hardware capabilities, placement cost and evidence.

Retain the proposal's three physical tiers. Give **every request** an execution policy independent of tier, location, stake and reputation. A fast workstation can participate in several pools, but its ordinary process cannot be substituted for a verified confidential process. The regional executor is a complete serving unit, either a single device or a tightly connected group under one approved trust boundary.

```mermaid
flowchart TB
  P[Signed model and runtime releases] --> A[Mirrors and artifact peers]
  A --> L
  A --> E
  A --> V
  subgraph T0["Tier 0 · User device"]
    C[Application and policy enforcer] --> L[Offline local engine]
    C --> S[Session manager and verifier]
    X[Experimental thick spine]
  end
  subgraph T1["Tier 1 · Regional services"]
    D[Directory and admission]
    R[Opaque relay]
    E[Whole replica or approved local GPU pool]
    G[Experimental CPU TEE spine]
    M[Metering and disputes]
  end
  subgraph T2["Tier 2 · Opt-in volunteers"]
    V[Public batch replicas or public stage workers]
    B[Experimental projection workers]
  end
  S -. inventory and reservation .-> D
  S -->|sealed session| R
  R -->|confidential or named pool| E
  R -->|public jobs only| V
  S -->|research only| X
  S -->|research only| G
  X -->|encrypted work units| B
  G -->|encrypted work units| B
  V -. usage .-> M
  E -. usage .-> M
```

Solid lines show permitted data paths by mode. Artifact downloads precede private execution. The directory issues offers and capacity reservations. It never needs prompts, activations, generated tokens, expert traces, prefix hashes or tool results. The relay transports a session protected to its selected endpoint. Public and experimental queues have separate credentials, quotas, deployment flags and storage. The two research spines are alternatives. Neither is a fallback from an interactive confidential session.

| Tier | Minimum useful role | Stateful material | Exit behavior |
|---|---|---|---|
| 0 · thick or thin device | Verify releases, enforce local policy, authorize admission, stream and cancel. Thick devices may run local inference or an experimental spine. | Local request, approved endpoint, last committed output and optional KV/draft state. | Cancel, erase working data, or explicitly resume inside the same policy. |
| 1 · regional backbone | Directory, admission, warm complete replicas, relay, release cache, accounting and optional verifier. Reserve independent capacity for recovery. | Durable public releases and coarse capacity. Ephemeral request data only at the authorized executor. | Drain before updating. Stop new work if policy, capacity or evidence expires. |
| 2 · desktop contributors | Distribute signed artifacts, process independent public jobs, optionally host public stages or experimental projections. | Immutable weights, runtime profile, bounded in-flight buffers and short-lived duplicate suppression. No session KV on projection workers. | Stop accepting on user activity, cap power and bandwidth, cancel or finish to deadline, release memory. |

A public stage worker **does** retain its layer KV. A whole replica retains a session's state. Only the projection worker is stateless across jobs with respect to model execution.

## 3.2 Execution paths

**Local.** Acquire and verify the complete bundle, tokenizer, chat template and runtime in advance. Disable discovery and telemetry during offline inference. Reserve context, output and optional draft memory. Perform all sampling, retrieval and tools locally. If it cannot fit, report the missing memory and offer a user-authorized smaller profile.

**Named or confidential replica.** Client obtains signed bulk inventory, filters locally, makes a short-lived reservation and verifies endpoint identity. Confidential mode additionally validates fresh platform and software evidence before releasing content. Send the prompt once over the inner session. The executor tokenizes, batches within policy, runs continuous decode, samples and streams monotonically numbered committed chunks. It can continue without one ACK per token. The client controls cancellation, tool execution and billing caps. No remote call to a public expert, draft provider, moderation endpoint or telemetry processor is implicit.

**Public volunteer batch.** Client explicitly authorizes public content, including output and context, and assigns independent items with bounded input and output. Prefer a complete replica. A regional queue leases each item with an expiry and a logical ID. Accept at most one terminal result. Mark unverified content as untrusted and forbid automatic tool actions. Redistribute independent items on failure. Batch by model, numerical profile and authorization domain. Never mix unrelated users' secrets to fill a batch.

**Contiguous pipeline.** Start with one cut and two stages only where an entire replica cannot fit and both stages are authorized. Choose cut by measured prefill, decode, memory and link costs. Keep embeddings at stage one and final norm, head and sampler at stage two, duplicating tied weights when required. Transfer all live boundary tensors including Nano's wide residuals, positions, mask metadata and sequence handles on a persistent channel. Return a sampled token ID to stage one and stream the committed output to the client. Pipeline independent sequences and chunk prefill, respecting causal order. Do not sell a distributed confidential pipeline until every stage, channel and cache is independently within policy.

**Expert parallelism inside a pool.** Route on the original checkpoint, group token assignments by device and expert, send each input once per destination where supported, run grouped expert GEMMs, return weighted contributions and combine in the model's specified order. Replicate hot experts using reference copies with identical digest. Keep shared experts, normalization, residual and router local when appropriate. No dropping, rerouting to a similar expert, capacity clipping or precision change to meet a deadline. Benchmark existing [vLLM EP](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) and [DeepEP](https://github.com/deepseek-ai/DeepEP) on the intended fabric against tensor, pipeline, local CPU and replica baselines.

**Experimental bank.** The trusted thick device or separately approved CPU gateway owns private inputs, attention, KV, routing, nonlinearities, sampling, draft and verification. Workers receive provider-defined encrypted linear-operation jobs only. For each Nano routed block reserve all required destinations, run the latent expansion, evaluate the clamped squared ReLU within the trusted spine, then run the contraction and combine. Only SwiGLU controls use paired gate/up projections. Require both stages to pass the configured checks before dependent work is committed. Keep deterministic reference implementations outside the hot path except when the integrity policy requires synchronous validation. Incomplete or unreviewed profiles admit public synthetic data only.

## 3.3 Scheduling and data placement

**Slow loop, initially every five minutes and after a topology change**

1. Build eligible inventories by region, operator, independent failure domain, trust capability, model revision, numerical profile, runtime, capacity, supported context and egress constraints. Use measured rates for representative tensor shapes. Treat self-reported TOPS and queue depth as hints.
2. Reserve a complete warm route before optimizing hot replicas. For production pools require enough independent capacity to survive loss of one declared domain at the admitted load. For experimental banks count coverage per layer, expert and operation, including the largest legal batch and independent reserve. Refuse partial model coverage.
3. Use a greedy initial placement that meets minimum coverage, then add the replica with greatest estimated reduction in queue delay and cross-device traffic per resident byte. Use co-activation statistics from public calibration or approved coarse aggregates. Limit movement per period, require hysteresis, warm and validate a replacement before retiring its predecessor. Never publish a user-specific expert histogram.
4. Pin placement epochs for in-flight work. Express rebalancing as a new epoch with a bounded drain window. Keep fallback within the exact model and privacy contract.

**Fast loop, once per session or public item**

```text
eligible = inventory intersect client policy intersect supported model profiles
reject expired offers, incompatible evidence, memory deficits and incomplete chains
for each eligible route
    estimate queue, prefill, verified chunk gaps, completion, cost and failure risk
    use measured joint workload distributions for p95 estimates
    discard routes exceeding the user's caps or service budget
rank interactive routes by probability of meeting TTFT and gap targets, then cost
rank batch routes by expected cost per completed item before deadline
reserve capacity with a short expiry, verify endpoint, then transmit content
on failure reapply the same constraints or return an explicit unavailable status
```

Reserve KV for prompt plus maximum output, workspace, verifier scratch, branch rollback and safety margin. Bound outstanding prefill tokens, per-tenant tokens, egress and concurrent sessions. Use chunked prefill with a decode budget and fair queues to prevent one long job from stalling existing streams. Reject excess demand with retry-after advice before upload. Never sum component p95s and call that an end-to-end p95.

**Speculation.** Begin with K=0. Qualify Nano's native three-step MTP with recurrent state rollback first. Compare K in {1, 2, 3, 4, 8, 16} where supported and a small bounded tree on public validation traffic. For greedy decoding compare to reference greedy tokens. For sampling use the accepted target-preserving algorithm with the actual post-filter target and draft distributions. Keep speculative KV separate, commit the validated prefix plus correction or bonus, roll back rejected positions, synchronize the draft, respect EOS and remaining budget. Choose K from measured committed tokens divided by total cycle time subject to byte, pause and memory caps. Prefer a fixed schedule where adaptation would reveal sensitive information. Reject approximate verifier pruning from the exact profile. [Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html)

## 3.4 Transport, discovery and versioned contracts

Use Rust and Tokio for the agent, a small stable binary protocol and a separate process per inference backend. Start with outbound authenticated connections to a known regional service. Use QUIC streams for multiplexing and flow control, TLS over TCP when UDP is unavailable. Reserve capacity for control and cancellation. Isolate bulk artifact transfers from latency-sensitive sessions. QUIC streams still share congestion and bandwidth. Disable early data for sessions, prompts, jobs, reservations, receipts and cancellation because of replay concerns. [QUIC](https://www.rfc-editor.org/rfc/rfc9000.html) · [TLS 1.3 §8](https://www.rfc-editor.org/rfc/rfc8446.html#section-8)

Add rust-libp2p for optional public artifact discovery and direct public worker paths after a measured benefit. NAT traversal is best effort. Use relay reservations, direct upgrade where exposure of peer IPs is allowed, and a measured relay fallback. Never bypass a required privacy relay with direct upgrade. [DCUtR specification](https://github.com/libp2p/specs/blob/master/relay/DCUtR.md)

Start with a signed regional directory and monotonically increasing 60-second leases refreshed every 20 seconds with jitter. Validate liveness on reservation. Use a short independent in-session progress deadline. Do not wait for lease expiry to detect a failed job. A future DHT indexes public bundles or regional directories by model and coarse region. Fetch complete plans in advance. Per-token lookups by expert would create both latency and a disclosure channel.

Use deterministic [CBOR](https://www.rfc-editor.org/rfc/rfc8949.html#section-4.2) and [COSE](https://www.rfc-editor.org/rfc/rfc9052.html) for signed control objects. Adopt SHA-256 for content IDs over defined canonical bytes. If BLAKE3 is used for an internal cache, keep it outside protocol identity. Use length-delimited binary bodies, negotiated bounds and a fixed schema. Reject duplicate keys, unknown critical fields, stale epochs and oversized shapes before allocating. No untrusted object deserialization, remote plugins or executable model code.

| Object | Required fields and behavior |
|---|---|
| Release manifest | Version, issuer, expiry, model and tokenizer identifiers, chat template, architecture dimensions, tensor names, layer/expert ranges, quantization and scale layout, runtime/ABI, numerical profile, optional reviewed provider profile, byte lengths, chunk digests, artifact root, license and test-vector digest. Bind all fields by signature. |
| Capacity offer | Ephemeral peer ID, issuer, sequence, epoch, expiry, coarse region, role, bundle IDs, context and shape caps, service buckets, connection modes, failure domain and evidence reference. No precise address in public inventory. |
| Reservation | Random handle, endpoint key, policy and release digest, epoch, resource limits, permitted retries, expiry, cost limit, single-use authorization. Revalidate upon redemption. |
| Private session | Inside protected channel only. Request handle, exact profile, sampling parameters, output limit, prompt and optional authorized context. Responses carry chunk sequence, committed token range, terminal status and coarse usage. |
| Stage or projection job | Pool-scoped opaque work ID, attempt ID, epoch, operation, shard and profile digests, allowed shape bucket, provider framing, deadline, maximum result bytes. Body is sensitive. Only a research worker gets the projection envelope. |
| Result and control | Echo work/attempt ID, epoch, status, output length, profile and integrity binding. Cancel, drain and release are idempotent. Use opaque error codes. Late results never advance a committed stream. |
| Accounting record | Private random charge handle, work class, authorized units, accepted amount, evidence class, issuer and expiry. Keep tensor and route digests out of public records. Separate disputes from usage analytics. |

**Suggested application API.** Local SDK exposes list profiles, estimate, reserve, start, cancel and resume. Map the public directory to GET /v1/offers and reservations to POST /v1/reservations. Put POST /v1/sessions, GET /v1/sessions/{opaque-id}/events and cancellation inside the authenticated execution channel. Return explicit codes such as POLICY_UNAVAILABLE, NO_CAPACITY, PROFILE_MISMATCH, EVIDENCE_EXPIRED, DEADLINE_EXCEEDED or RESULT_CONFLICT. A compatible chat façade is optional and must preserve policy enforcement. Never terminate a confidential prompt at an ordinary compatibility proxy.

## 3.5 Recovery and operations

- **Projection loss.** Keep logical work IDs at the coordinator. Use one budgeted retry at an eligible warm replica. Reissue only as permitted by the selected provider. Freshly randomized ciphertexts can differ in bytes, so never compare their raw digests as identical jobs. Explicitly price any linkability of exact duplicates. Discard late attempts and charge once.
- **Stragglers.** Hedge only when predicted completion will miss the remaining deadline, capacity is available and privacy permits another recipient. Cap extra attempts by pool and client. Stop hedging under overload. Compare to no hedges under identical traces.
- **Stateful loss.** Pause, fence the old epoch and reserve a same-policy replacement. The client holds committed token IDs, authorized context, sampler settings and continuation state transiently. Re-prefill from the committed prefix or use an authorized compatible checkpoint. Do not resend tool side effects. If deterministic replay cannot be guaranteed, disclose continuation or restart and require opt-in. For unavailable evidence, fail closed.
- **Desktop owner priority.** Explicit schedules, pause button, GPU memory reserve, power and network caps, thermal and battery limits, drain on interactive use. Avoid recording keystrokes or screens. Support immediate stop. Account for gaming-related correlation in regional capacity.
- **Operations.** Split deployment rings by runtime and device. Canary on public fixtures, drain old epochs, roll back to a still-authorized signed release. Track utilization, service times, verified goodput, queue depth, retries, cancellations, relay fraction, policy rejects, error class and energy with bounded labels. Keep production dashboards free of user traces. Escalate policy violations to stop and isolate the affected pool.

## 3.6 Proposed implementation layout

| Module | Responsibility | First implementation |
|---|---|---|
| sdk / policy | Local runtime, selection, evidence, stream, cancel and replay | Rust library and CLI, embedding API later |
| directory / scheduler | Signed inventory, admission, quotas and placements | Stateless regional service plus transactional database, in-memory expiring leases |
| agent / transport | Resource governor, artifact cache, secure channels and job lifecycle | Rust, Tokio, maintained QUIC/TLS, optional libp2p adapter |
| runtimes | Whole-model baselines, stage adapter, expert adapter, CPU oracle | Pinned Nano CUDA and ROCm adapters in separate processes, scalar/portable oracle and compatible local offload controls |
| confidential | Workload image, verifier, evidence policy and attested session | One supported CPU+GPU configuration, vendor verification libraries |
| experiments / bank | Offline fixtures, encrypted-provider interface and vendor kernels | Reference CPU plus CUDA and ROCm together. Vulkan, Metal and WebGPU require separate conformance. |
| metering / audit | Idempotent usage reconciliation, disputes and aggregate metrics | Private append-only events, no transferable credits |
| bench | Replay, scenario manifests, trace analysis and release tests | Start from the [analytical calculator](../tools/feasibility.mjs), add measured HTTP/QUIC and engine adapters |

These are future module boundaries. The delivered executable is a planning tool only.

[Next · Privacy and correctness](04-assurance.md)
