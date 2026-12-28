# 5 · Build and validation plan

[Decision record](../README.md) / [Privacy and correctness](04-assurance.md)

**Authorize four weeks of measurement first.** The original ten-month sequence is plausible as a research envelope. Dates below assume staffing and access to the listed hardware. They are planning estimates, not delivery commitments. A failed encrypted-path gate must not prevent shipping a useful local, public or approved regional service.

## 5.1 Targets and boundaries

These are proposed thresholds for a pilot. Fix the workload, comparison set, exclusion rules and budgets before collecting results. Report per cohort without averaging a failed residential group into a successful datacenter group.

| Workload | Primary success test | Secondary or blocking checks |
|---|---|---|
| Interactive, warm | On 512 input and 128 generated tokens at declared load, p95 time to first committed token ≤2 s, at least 5 useful tokens/s on ≥95% of sessions and p95 of each session's longest verified chunk gap ≤500 ms. | ≥99% completion within a declared 45 s deadline over admitted work. Report offered load and rejects. Count every hidden reasoning token in cost. Benchmark 2K and 8K separately. |
| Interactive, cold | Report first-install, cold-model, fresh attestation and reconnect times independently. | Warm SLO cannot be advertised for a cold route. Show download size and expected delay before proceeding. |
| Asynchronous scoring | Compare throughput of completed 1,024- and 8,192-token public scoring jobs at equal quality. | Require ≥20% lower full cost per on-time job at a predeclared deadline or a documented capability unavailable locally. No chat claim. |
| Encrypted bank | For each proposed performance cohort retain the original **2×** requirement against the fastest valid same-model local baseline, measured on matched end-to-end tasks. | Separately pass absolute interactive targets to claim chat. If local cannot fit, record an access win only, compare a smaller quality-matched model, then compare to a regional executor. |
| Confidential serving | Same performance goals within its own authorized hardware cohort. | Every negative policy and evidence case must withhold the prompt. Independent review and operating runbook required before private pilot. |
| Public volunteer batch | Compare to the regional-only cost and deadline at a fixed completion rate. | Include donor cost, fraud reserve, audits and all relays. Separate affordability, availability and decentralization value. |

**Quality contract.** Pin model, tokenizer, chat template, task set, input length, context, stop rules, reasoning mode, precision and sampler. Keep test data out of quantizer calibration. Evaluate the original model, each quantized variant, then protected execution of that same variant. For an illustrative non-inferiority budget use a paired 95% lower confidence bound of at least −1 percentage point on the primary accuracy metric and −2 points per critical slice. If confidence intervals are too wide, collect more data or mark inconclusive. Report teacher-forced negative log likelihood, top-k overlap, expert coverage and logit drift as diagnostics. Also measure free-running accuracy, code tests in isolation, structured output validity, multilingual and long-context retrieval. For exact workers, zero byte mismatches is a separate requirement.

## 5.2 Phase 0 · Weeks 1–4

| Time | Owner and experiment | Deliverable and exit |
|---|---|---|
| Days 1–3 | Systems lead + ML engineer. Freeze the [Nano release, license scope and mixed AMD/NVIDIA matrix](00-nano.md). Add top-2 Mixtral and top-8 Qwen controls where useful. Pin public tasks, machine inventory and baseline flags. Request an appropriately licensed reviewed provider and fixtures. | Versioned experiment plan. Document whether actual encrypted execution is available. Missing provider means cost bounds and public replay only. |
| Days 4–7 | Performance engineer. Run the calculator and local baselines, measure directional goodput, jitter, direct and relayed paths, available RAM and warm/cold storage. Capture public routing summaries. | Stop any topology whose best case misses its target. Record first point of failure. Confirm whether the 16 GB machine can fit the full spine and working set without swap. |
| Week 2 | Networking + runtime. Build a two-host persistent transport harness with public size traces, sequence IDs, deadlines and cancellation. Build the CPU oracle, HIP and CUDA adapters together. Use public numerical fixtures while waiting for provider fixtures. | Separate transport-only, kernel-only, client-only and integrated results. Validate accurate byte counters against interface totals. Do not label random payload replay as encrypted inference. |
| Week 3 | ML + runtime. Test Nano on each vendor and split the same request AMD → NVIDIA and NVIDIA → AMD through the real sampler. Measure real speculative acceptance, union of experts, KV rollback, packing, codec, precompute and failed work. Compare local, remote replica, two-stage and bank modes. | A complete measured path for any performance claim. Repeat on NVIDIA and AMD for each proposed identical numerical profile. Unsupported backends remain disabled. |
| Week 4 | Performance + privacy lead. Repeat promising points on actual asymmetric broadband and symmetric fiber, same metro and a distant control. Include no-padding, policy-required traffic and one failed worker. | Decision report with uncertainty, directional byte ledger, memory peaks, quality, cost and claim matrix. Missing end-to-end evidence means no production bank approval. |

**Equipment.** One CPU-only machine with 16 GB system RAM and NVMe, one 16 GB system RAM machine with a separately budgeted discrete GPU, one 16 GB VRAM machine with ample host RAM and a larger-memory control. Record exact OS-visible bytes, unified memory and CPU instructions. Use independently controlled NVIDIA and AMD hosts within the license scope, with at least one memory-qualified device or group per vendor, a regional reference GPU with adequate memory, an optional confidential CPU+GPU host and at least two separate residential networks. Rent regional capacity initially. No fleet purchase depends on simulated speedups.

**Minimum baseline order.**

1. Reference the released Nano MXFP4/MXFP8 profile on each vendor, plus high-precision operator fixtures. Use a BF16 reference on controls when available. Compare both latency and task quality.
2. Local optimized CPU/GPU inference, memory-mapped NVMe cold and warm, DRAM cache, CPU cold-expert compute, pinned hot experts, asynchronous prefetch and draft on/off. Enforce a real memory limit including page cache. Report OOM, swap and resource caps explicitly.
3. Smaller local model that meets the predefined quality requirement, plus the best named regional whole replica and separately the approved confidential alternative. Compare identical policies where possible. Flag alternatives that require changed trust or quality.
4. One contiguous cut, local expert parallelism and a public-only remote FFN control. Compare two-stage encrypted transport replay and, if qualified, the actual bank. At least one worker must be remote over the real internet. A single remote host cannot establish multi-peer tail or privacy behavior.

## 5.3 Test matrix and measurement contract

Run a fractional sweep first. Vary one factor at a time near crossover, then combine winning configurations and remeasure. Avoid an unbounded Cartesian product.

| Factor | Levels and controls |
|---|---|
| Model and workload | Mistral 5 Nano Preview first. Mixtral 8×7B Instruct v0.1 and Qwen3-30B-A3B are optional controls. Public chat, code, extraction, long document and independent scoring. 128, 512, 1,024, 2,048 and 8,192 input tokens, 32/128/512 outputs where applicable. |
| Placement | Single device, CPU+GPU, single-site replica, two contiguous stages, local expert pool, bank with one worker then 2/4/8 destinations. Include a worker with slow egress. |
| Network | RTT 0.5/2/5/12/30/60/100 ms. Up/down 25/250, 50/500, 100/100, 1,000/1,000 and 10,000/10,000 Mbps where available. Inject 0/0.1/1% loss, jitter, upload contention and relay fallback. Label emulation. |
| Batching | Batch 1, 4, 16, 32. Separate independent requests from multiple branches. K=0 and native K=3 first. K=1, 2, 4, 8, 16 only when supported by the chosen draft path. Record measured conditional acceptance by depth and task. |
| Representation | Nano's released weights and FP8 KV first. Then supported BF16, Q8, Q4 weights, per-profile KV, raw/lossless/INT8 activations in trusted paths, reviewed provider encodings in the bank. Use a fixed model line per comparison. |
| Privacy and integrity | Offline, named, attested, public, research A/B/C. No monitoring vs canaries, one duplicate or two additional replicas. Measure bytes, useful slots and synchronous latency separately. |
| Reliability | Warm vs cold, idle desktop reclaim, stale offers, slow node, cancellation, duplicate reply, backend restart, lost relay, coordinator failover and correlated regional loss. |
| Load | Single user, open-loop increasing arrivals through saturation, burst after idle, sustained mixed prefill and decode. Match offered load across systems. |

**Counters.** Record a client monotonic timeline from submit, inventory, reservation, connect, attestation, upload, prefill, first verified token, each committed chunk, final token and close. Instrument processing spans for draft, attention, provider, serialization, queue, copies, kernel, verification, rollback and retry. Avoid adding overlapping spans. Measure client and worker TX/RX independently at application and interface level. Record setup bytes separately from in-service headers, retries, padding, relay and cancellations. Capture host peak RSS, pinned bytes, GPU high-water mark, page faults, actual disk reads, power and thermals. Distinguish user-visible tokens, internal reasoning, speculative proposals and verified commits.

**Trace format.** For controlled public fixtures store scenario ID, immutable build/release, hardware, time block, trust profile, path, offered load, run outcome and phase measurements. For the [calculator](../tools/feasibility.mjs), project each single-stream decode trace to an ordered JSON array of objects with committed, elapsedMs, upBytes and downBytes. Include failed intervals. Parallel attempts contribute bytes to one client interval. An all-failure trace has zero useful throughput and undefined bytes per delivered token. Never record private messages, ordered routes, response content, token identifiers, keys or real user identifiers in performance telemetry.

**Statistics.** Randomize paired order within device and network time block, separate cold runs from warmed ones and repeat on at least three days. Begin with 30 paired screens per selected cohort. Use at least 1,000 offered sessions per release-critical cohort for tail estimates and extend when confidence is inadequate. Bootstrap by independent prompt, host and time block rather than treating correlated tokens as independent. Publish median, p95, p99 with uncertainty, failure and rejection fractions, SLO-compliant output per wall second, energy and bytes per committed token. Report p99 as exploratory when samples are thin. For the 2× gate require the paired 95% lower bound on the chosen local-time / candidate-time ratio to reach 2, with failure and quality gates also met. Timeouts count against completion. Show deadline-capped times and sensitivity to censoring.

## 5.4 Implementation sequence after Phase 0

| Phase | Deliverable | Exit and fallback |
|---|---|---|
| Weeks 5–8 · serving foundation | SDK, signed catalog and manifests, local runtime, one named whole-model endpoint, stream/cancel, dashboard and public workload queue. | Release verification, memory admission, policy, timeout, idempotency and recovery tests pass. Stay local or invite-only on failure. |
| Weeks 9–12 · regional pilot | Two independent regional hosts, scheduler, worker enrollment, resource governor, metering, real relay, optional single contiguous cut. Confidential image and verifier prototype in parallel. | Compare with regional-only baseline. A stage split must unlock an otherwise unavailable model or provide measurable benefit. Disable direct links when relay policy requires it. |
| Months 4–6 · scale and assurance | Use only license-cleared profiles outside the internal trial. Run 10 → 50 → 100 real opt-in peers, then a 500-peer mixed test. Include emulator runs at 10K and 100K separately. Commission independent policy, implementation and privacy review. | Advance only if coverage, goodput, cost and failure tests pass. Publish physical vs simulated counts. Add decentralized inventory only for a demonstrated need. |
| Months 7–10 · conditional release | Attested whole-replica pilot after review, limited public batch network, independent operators, signed rollback and incident drills. Only qualifying bank experiments add metro redundancy and a CPU bridge. Both GPU backends are required from Phase 0. | Require explicit production approval for each privacy profile. If the bank misses performance, retain only viable asynchronous experiments. If privacy fails, keep it public-only. No financial escrow at launch. |

**Resourcing assumption.** For Phase 0 allocate one systems/network engineer, one inference engineer, one performance engineer, and a part-time security lead with independent reviewer access. Four weeks at 3.5 full-time equivalents is about 14 person-weeks plus hardware and external review. After the gate, plan 5–7 engineers across runtime, networking, client, infrastructure, privacy and test. Procurement should separately price GPU-hours including idle reserve, residential reimbursements, network traffic, telemetry, maintenance and external review. Do not book volunteer capacity as guaranteed or free.

## 5.5 Acceptance tests and stop rules

| Proposed promise | Acceptance test | Decision on failure |
|---|---|---|
| Mixed-vendor availability | Require both single-vendor controls plus AMD → NVIDIA and NVIDIA → AMD processing actual stages of the same Nano request. Include one same-block heterogeneous expert run for the expert lane. Require kernel execution evidence and the [parity suite](00-nano.md). | No mixed release if either direction silently uses CPU, excludes one vendor, changes the model or fails quality. |
| Bit-identical vendor outputs | CPU oracle plus NVIDIA and AMD compare canonical public vectors over every supported layout and installed driver set. Zero exact mismatches. Full pipeline separately meets quality tolerances. | Disable the affected profile, narrow vendor support or correct the implementation. |
| Under 2% verification overhead | Separately measure incremental p95 wall latency, total GPU work and bytes against identical no-check runs. Monitoring can move off-path, required checks cannot. | Publish true costs. Two extra copies at 2% sampling already exceed a 2% work budget. |
| Sub-50 ms failover | Measure from loss injection through detection to first valid replacement result, including retries. Evaluate p95 only on prewarmed eligible metro projection replicas. Test stateful replay separately. | If transport and work exceed the budget, remove the promise. Show recovery time by route. |
| 500 nodes at 30% hourly churn | Run 24 h at 60% of measured sustainable offered load. Replace 30% of starting participants per hour in expectation. Repeat with a whole provider offline, a stale directory and a reconnect surge. | Require ≥99% admitted completion by deadline for the stated workload, ≤5% eligible demand rejected at test load, zero off-policy admissions and zero duplicate charges. Scale down or reserve more backbone. |
| Privacy and attestation | Public fixture tests for expired evidence, wrong key binding, debug images, unapproved model, missing GPU evidence, cancellation, cache reuse, disallowed egress and interrupted upgrades. Independent review of claims and retention. | Zero prompt releases before verification or to an unauthorized endpoint. Revoke the route on failure. No blanket “MoEcho-proof” label. |
| Cost and scalability | Compare 1×, 2× and 4× worker counts at fixed per-node offered demand, then fixed demand. Include relay share, hot replicas, controller utilization, standby and failure costs. | If adding peers worsens goodput per dollar or reliability, constrain placement and stop expansion. Report measured elasticity by region. |

## 5.6 Decision at the end of the pilot

- **Interactive bank passes** only when a real integrated cohort clears quality, private execution review, the local crossover, absolute pause and TTFT budgets and the economic gate. Advertise only the measured hardware and geography.
- **Only scoring passes.** Offer queued, deadline-bounded scoring for the approved privacy class. Do not infer that iterative agents, private documents or long prefill are automatically suitable.
- **Only replicas pass.** Ship local and policy-selected regional execution. Keep volunteers useful through opt-in public jobs and signed model distribution.
- **No remote route passes the user's privacy policy.** Return local-only or unavailable. Preserve the trust promise even when the requested model cannot be served.

The first deliverable for engineering is a reproducible comparison with a credible local baseline. The long-term advantage, if measured, will come from matching work to available trusted capacity while keeping frequent dependencies close together.

[Return to the decision record](../README.md)
