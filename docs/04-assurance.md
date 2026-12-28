# 4 · Privacy, correctness and participation

[Decision record](../README.md) / [Architecture](03-architecture.md)

## 4.1 Define the promise before choosing hardware

The protected request includes the user's words, system and developer instructions, retrieval context, uploaded material, conversation history, draft candidates, output, tool arguments and results. Treat token IDs, activations, embeddings, attention KV, logits, routes, prompt hashes and ordered timing as sensitive derivatives. Workload anonymity, content confidentiality, result integrity, availability and weight secrecy are separate properties. Assume an uncompromised client. Verify permitted weight use for each pool, with the [Nano license gate](00-nano.md) before any outside deployment.

| Client choice | Where plaintext may exist | Unavoidable trust or visibility | Production posture |
|---|---|---|---|
| Local only | User's device | Local OS, runtime, dependencies and any enabled local tools. A prior download may disclose interest in a model. | Default when privacy is requested and no additional trust is authorized. Offline after prefetch. |
| Named private pool | Client and explicitly named pool | Pool operators can inspect data. Transport protects the channel. | Allowed by express operator policy. Label operator access clearly. |
| Confidential replica | Client and approved measured CPU/GPU workload | CPU and GPU vendors, firmware, attestation roots, verifier policy, image and application. Host can observe some timing, traffic and resource use. | Disabled until the attestation, isolation and review gates pass. Client must opt into this trust model. |
| Public contribution | Authorized community machines | Workers may read, retain or alter content. | Explicitly public jobs only. Separate public credentials. Never inferred from automatic sensitivity detection. |
| Experimental encrypted spine | Thick client, or client plus approved CPU TEE for the bridge | Provider assumptions, metadata and access patterns remain. CPU bridge sees sensitive data internally. Worker honesty for results is unresolved. | Public fixtures only. No private fallback from any other choice. |
| No remote trust accepted and local cannot fit | Nowhere further | No qualifying provider | Return an explanation and stop. Offer a smaller local model only by explicit choice. |

The permission set is a lattice of explicit capabilities. A user who accepts a CPU TEE with untrusted accelerators may refuse a CPU+GPU TEE. A user accepting a named operator may reject a different one even if it is closer. A short deadline cannot alter either choice.

## 4.2 Observer and control matrix

| Observer | Potential exposure or failure | Design response and residual risk |
|---|---|---|
| Directory, bootstrap service, model mirrors | IP or account, selected release, coarse region and capacity needs, targeted inventory | Fetch signed regional catalogs and bundles ahead of inference. Keep authorization separate from routing. No prompts in control plane. A biased directory may deny service. |
| Network and relay | Timing, sizes, first-hop IP, destination and stream duration | Inner session terminates only at approved executor. Optional independent relay, bounded padding and coarse timing classes. Correlated observers can still link traffic. |
| Individual or colluding workers | Shard identity, counts, stage, timing, retries and partial or complete route. Plain workers may see text or recoverable hidden states. | Keep private routing in an approved boundary. Treat physical worker diversity as unproven. Geographic scatter and randomized peer rotation do not contain collusion. |
| Operator, co-tenant, host or device administrator | Plaintext outside protected boundary, residual memory and resource side channels | Isolate workloads and verify approved execution. Disable sharing, swap, debug, snapshots and content logs. Confidential computing leaves implementation and side-channel risk. |
| Malfunctioning or dishonest worker | Wrong arithmetic, skipped jobs, stale output, omission and false claims | Deadline and profile checks, reference fixtures, duplicate suppression and independent adjudication. Sampling cannot prove each answer. |
| Compromised publisher or update path | Wrong weights, runtime or policy | Threshold-controlled releases, separately pinned policy roots, expiration, rollback protection, measured workload and model verification. Compromise of every accepted authority remains outside the guarantee. |
| Billing service and tools | Account linkage, prompt-derived receipts or external actions | Separate coarse usage from request handles. Require new authorization for tools. Never execute unverified community output automatically. |

The network threat model includes colluding relays and workers when evaluating content. Identity separation assumes at least one independent hop and no end-to-end correlation. The client should display a separate identity-protection flag, never an unconditional anonymity claim. [RFC 9458 §6.2.3](https://www.rfc-editor.org/rfc/rfc9458.html#section-6.2.3) discusses traffic analysis. A bidirectional stream needs its own reviewed transport design.

## 4.3 Confidential session handshake

Validate one measured stack at a time under a common policy. Qualify AMD and NVIDIA execution together, but keep confidential eligibility separate for every device and channel. Use [IETF RATS](https://www.rfc-editor.org/rfc/rfc9334.html#section-10) roles for evidence, appraisal and relying-party policy, with [combined CPU and GPU attestation](https://docs.nvidia.com/reference-architectures/deploying-proprietary-models-confidential-compute-self-hosted-vms/attestation-and-key-release-flow). The following steps are a proposed application protocol.

1. The client loads signed, unexpired local policy containing minimum platform versions, trust roots, allowed operators and jurisdictions, approved runtime and model digests, evidence freshness and permitted egress. The directory cannot rewrite that policy.
2. The selected production-mode workload creates an ephemeral session endpoint internally. A fresh client challenge must bind the endpoint public key, intended policy, workload identity and session context through supported evidence and measured application logic. Authenticate the client separately as required. Ordinary client TLS does not amount to client hardware attestation.
3. Independently verify evidence authenticity, freshness, device identity, revocation and trusted computing base versions, debug state, CPU confidential VM measurements, GPU confidential mode and their association with this workload. Verify protected CPU–GPU transport and absence of unapproved accelerators or plaintext paths. A CPU quote alone is insufficient for a plaintext GPU backend.
4. The measured loader verifies signed weights, tokenizer, execution profile and permitted adapters from immutable storage before accepting input. Bind that validated release to the session. Hardware evidence by itself need not describe dynamic weights. Use a signed release chain with expiry and rollback controls, drawing on [TUF](https://theupdateframework.github.io/specification/latest/).
5. Only after successful verification establish the inner channel to the bound key and release content. Disable prompt-visible gateways and model egress. Use session-scoped keys, destroy state at termination, set bounded session duration and revalidate on renewal. Reject stale, mismatched, revoked or unavailable evidence. Never retry outside the authorized set.
6. On evidence revocation stop admissions, invalidate affected reservations, terminate affected sessions according to policy, clear state, notify affected clients without prompt content and roll back only to an approved build. Maintain tested key rotation and a signed kill switch.

For the **CPU-only bridge**, the confidential guest owns all plaintext buffers, encrypted provider calls and secrets. An ordinary GPU receives only approved encrypted bodies. If a runtime would stage plaintext into an ordinary driver, fail admission. This mode requires independent review and profiling. Moving the spine removes the user's bulk uplink but retains region-to-worker latency and metadata.

## 4.4 Data handling and routing privacy

**Proposed pilot retention.** Keep request material in volatile memory only, including retries. Erase on completion, cancellation and disconnect timeout, with a 60-second orphan upper target and a hard session cap. Clear CPU/GPU buffers before reuse and verify runtime allocator behavior on process failure. If reset or eviction cannot be confirmed, take the worker out of rotation. Disable core dumps, prompt tracing, request-body logging, shared prefix caches and unsolicited external calls. The client decides its own history policy. None of these operator promises apply to public peers.

Allow only pool-level counters and latency histograms at first. For a pilot retain aggregates for 14 days and private pseudonymous dispute records for up to seven days, subject to operator obligations and a separately approved billing policy. No public transaction should encode session time plus worker identity plus expert. Keep raw diagnostics off in production. Public fixture traces use a separate environment and expiry.

**Retire the names “Standard private” and “Hardened private.”** In the research harness label observables concretely.

| Profile | What changes | What can still be observed |
|---|---|---|
| A · encrypted payload, visible route | No special cover traffic. Same approved provider. | Identity or network association, expert selection, lengths, positions where encoded, timings, retries and cross-layer linkage. |
| B · bucketed counts and relay | Fixed size classes, independent relay, tested dummy or grouped jobs | Which groups are contacted, class transitions, timing, cancellations, correlation across hops and repeated queries. |
| C · full route coverage experiment | Every expert receives a position-independent scheduled envelope within a declared fixed workload class. Equal treatment must include failures and replies. | Workload class, overall activity, implementation side channels and any deviation in timing. High cost. |
| D · routing inside an approved endpoint | No expert-level network messages to outsiders | Endpoint sees the route internally. External timing or shared resource leakage can remain. |

Layermax can obscure counts within a window while leaving a maximum visible. Hiding contacted experts requires sending cover work to unselected destinations too. Full per-position coverage multiplies nominal routed calls by 512/10 = 51.2 for Nano, 8/2 = 4 for Mixtral or 128/8 = 16 for Qwen3. These are **work ratios**, not universal traffic or privacy multipliers. Verify schedules for prefill, decode and errors. Assess disclosure under single-worker, joint-worker, relay and combined views using independent evaluation on consented public fixtures. For a restricted claim require an explicit observable contract and stated statistical confidence against the best prior. A low score on a finite test can reject a bad design, but cannot certify secrecy. [MoEcho](https://arxiv.org/abs/2508.15036) · [Route privacy study](https://arxiv.org/abs/2612.10721)

## 4.5 Encrypted engine acceptance contract

The supplied public-seed, reusable-hint and fixed parameter proposal is **a candidate profile only**. No inference here about parameter security or the hardness of its underlying assumptions. Use a maintained, independently reviewed provider or keep the bank disabled. Record the provider version, supported operations, exact statement of confidentiality, allowed leakage, key lifecycle, allowable composition, failure semantics and evidence of numerical correctness. Validate that the complete deployed protocol falls within those conditions. Do not build production secret handling by translating a paper's arithmetic into a new kernel.

The provider must own fresh randomness, key separation, hint generation and validation, serialization, encryption, decryption, decryption-error handling and compatible weight preparation. Keep key material inside the authorized spine. The coordinator receives opaque jobs and bounded public descriptors. Bind the public model, profile and operation to the session. No automatic changes to rounding, modulus, compression or secret reuse in response to load. Do not expose detailed decryption outcomes. For the first benchmark use byte-accurate public fixtures where available, mark placeholders as such and never represent a transport replay as a functioning private service.

**Four separate checks.**

1. A numerical oracle checks the exact public operator on declared input bytes.
2. A provider conformance suite checks complete encoding, execution, reconstruction and error behavior against reviewed vectors.
3. A model suite compares the quantized model to its source, then the protected implementation to that quantized model.
4. An independent review assesses whether the deployed process and metadata satisfy the intended confidentiality and integrity statement.

Passing any one check does not imply the other three. The historical manuscript describes passive servers and leaves active integrity open. [CipherGenome v1 §§3.1 and 5](https://arxiv.org/html/2609.35883v1)

## 4.6 Deterministic computation

Exact integer arithmetic can enable reproducible worker outputs for **identical canonical input and profile**. Merely requesting INT8 GEMM does not specify the operator. A multi-byte ciphertext product and its reconstruction may require several distinct pieces of arithmetic. A final shift is lossy and cannot generally be moved into partial sums. Float64 FFT execution also needs its own error and conformance tests. [cuBLAS reproducibility limits](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)

- Freeze shape, stride, order, signedness, byte order, nibble packing, padding, alignment, scales, reduction behavior, widening, overflow handling, rounding of negative values and ties, shift order and output bytes. Require explicit build and device compatibility. Disallow silent floating-point or saturating fallback.
- For an ordinary signed INT8 dot product, 16,384 is a conservative absolute term bound. A length of 14,336 has bound 234,881,024 before any extra accumulation. This checks only the ordinary dot product. Independently specify all other intermediate widths for the supported provider. Keep a scalar wide-integer oracle.
- Certify AMD and NVIDIA in the same release matrix using fixed public fixtures, edge shapes, extreme values, mixed signs, partial tiles, unaligned tails, randomized shapes, concurrency and device/driver upgrades. Require zero byte mismatches for admitted deterministic profiles. Use separate tolerance and quality tests for floating-point inference.
- A digest of a canonical result attributes bytes to an attempt. Different fresh encryptions need not yield identical output bytes. Compare identical jobs only when permitted, or validate within the trusted boundary. Never assume exact worker bytes imply identical final text across tokenizer, sampler or floating-point backends.

## 4.7 Verification, credits and abuse

**Canaries provide monitoring.** One canary per batch adds at least 1/T extra rows for T useful rows if appended, or displaces capacity if using a fixed slot. At T=8 this is 12.5% before padding. Spare slots may change the marginal cost. A known answer must cover the actual operation and packing. It cannot attest untouched positions. Measure monitoring overhead separately from required synchronous verification.

**Shadowing is probabilistic.** At 2% independent sampling and a perfect independent checker, the chance of detecting at least one of m erroneous jobs is 1 − 0.98^m. It is 2% for a single error and about 95% only after 149 errors. Two extra copies on 2% of work consume 4% extra worker work at equal size, before canaries. If two total copies are intended, the increment is 2%. Tail overhead and resource overhead differ. Correlated workers weaken these assumptions.

**Commit policy.** Public community outputs are unverified unless independently checked. High-integrity requests require an authorized trusted execution route, independent synchronous verification appropriate to the task or local execution. An asynchronous disagreement can trigger an incident but cannot undo a delivered result. A signed receipt proves who made a statement. It cannot prove computation. Never grant the experimental worker automatic authority to trigger tools or access private context.

**Disputes and incentives.** On mismatch preserve bounded non-content evidence, suspend the suspect profile, check provider version and re-evaluate a public fixture on an independent reference. Two conflicting outputs do not identify the dishonest party. Quarantine confirmed faulty *configurations*, allow repair and appeal, and avoid automatic confiscation. Start with invitation, rate limits, probation, contribution caps, independent operator quotas and no real-money bonds. Limit public worker runtimes to signed code and safe tensor inputs. Keep new clients usable without accumulated credits. Restrict duplicate rewards by logical work ID, prevent a requester from self-certifying rewards and settle only adjudicated units. Require separate economic, privacy and governance review before transferable credits.

[Next · Build and validation](05-delivery.md)
