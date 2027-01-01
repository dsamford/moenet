# Moenet | Mistral 5 Nano and Flash

[Experimental native expert profiling and concurrency](docs/expert-execution.md) for Nano and Flash are local opt-ins. Existing workers retain their normal execution policy.
See the [expert routing plan and counter interface](docs/expert-routing-plan.md) for how to extend the experiment.

**The Rust version in [`rust-port`](rust-port/README.md) is the primary build.** New work goes there. It runs Nano on one computer or on several, and needs no Node to run. There is no release download yet. The downloads and commands further down are the older version.

1. Build the programs for Linux and Windows with [`rust-port/package/build.sh`](rust-port/package/build.sh). It needs Docker, no card. On another system or for Intel cards, see [the device guide](rust-port/DEVICE.md).
2. One computer: write a configuration and start `moenet-gpu serve CONFIG.json`, as in [local service](rust-port/SERVICE.md). It answers the usual chat requests over HTTP.
3. Several computers: one runs `moenet-net serve`, the others join it with `moenet-net join` and `moenet-net work`, as in [the controller's guide](rust-port/controller/README.md#use). The short steps are in [Start on Linux](rust-port/package/linux-x64.md) and [Start on Windows](rust-port/package/windows-x64.md).

It has run on Radeon AI PRO R9700, Arc B50, B60 and B70, RTX 4090 and RTX 5090 cards. Sessions between computers have only been tested on R9700s in one computer, with a simulated internet delay, and never on a real Windows.

Moenet is a Phase 0 research runtime for splitting mixture-of-experts inference across trusted operators. The project is [MIT licensed](LICENSE). Model files and drivers are provided separately. See [third-party notices](THIRD_PARTY_NOTICES.md).

**Mistral 5 Flash experiment** · [Outbound relay and automatic placement](docs/mistral-5-flash.md#outbound-only-flash-relay) · [Flash packages](docs/flash-packages.md) · [MI50 qualification](docs/mi50.md) · [RTX A6000 kernel checks](docs/flash-packages.md#offline-cuda-checks-on-an-rtx-a6000). Use matching Flash builds on every site.

**Prebuilt Nano GPU trial** · [Windows and Linux downloads](https://github.com/dsamford/moenet/releases/tag/v0.1.0-alpha.12) · [Registration and layer transfer](docs/gpu-quickstart.md) · [Full-window plan](docs/gpu-sites.md#target-and-acceptance)

Matching CUDA and HIP source builds support [private expert counts for Nano and Flash](docs/expert-stats-format.md). Recording is off by default.

Alpha.12 adds native CUDA workers on Windows and HIP workers on Linux. Vulkan stays the default. With a public MXFP4 cache, [run native int8 on the RTX 5090 and both R9700s](docs/gpu-quickstart.md#start-a-native-session) and [compare fixed three against adaptive drafting](docs/gpu-quickstart.md#compare-fixed-three-with-adaptive) in one warm session. The NVIDIA worker also supports optional NVFP4 expert inputs on compatible RTX 50 GPUs.

GPU trials use the free VRAM on each card. Nano defaults to `--pipeline auto`, and automatic Flash sessions also select the largest supported prompt window. See [capacity and compatibility](docs/joined-prefill-telemetry.md). See [reduced replies and verified history drafting](docs/gpu-return-comparison.md). The default route uses 16 rows per prompt batch when supported and [fixed-4 speculative decoding](docs/gpu-quickstart.md#adaptive-speculative-decoding) with up to four proposals per verification round. The released alpha.12 binary still requires an explicit `--draft fixed-4`. See [per-device limits and overrides](docs/gpu-quickstart.md#gpu-memory-and-prompt-settings), [native HIP and CUDA workers](docs/gpu-quickstart.md#native-gpu-workers), the [offline planner](docs/gpu-placement.md), [expert storage](docs/expert-layers.md), and the [mixed-GPU placement design](docs/mixed-gpu-placement.md).

The examples below use the default IQ2 profile. For a **cache-aware MXFP4** deployment, follow the [two-Radeon instructions](docs/gpu-quickstart.md#native-mxfp4-experts) and use `--profile mxfp4` on both sites.

Use **one inbound TCP port on the server**, normally Windows port **18442**. Start a registration server, have the Linux worker join with its certificate pin, then approve the matching hostname and code from a second terminal. Both packages include the server, worker setup and Node.js. The Windows bundle includes OpenSSL. Neither includes credentials or model weights.

~~~powershell
.\moenet.cmd --server --bind 0.0.0.0 --port 18442
~~~

~~~sh
./moenet --join gpu.example.net --port 18442 --pin SERVER_PIN --hostname r9700-lab --sync-only
~~~

~~~powershell
.\moenet.cmd watch
# After comparing the full worker code directly with the other operator
.\moenet.cmd approve CODE
~~~

Approval issues a certificate and authorizes delivery of the manifest, model notice and segments 2 and 3. The Linux worker can sync all 12.11 GB while its GPUs are busy. It reconnects with `./moenet --worker --allow-inference` when ready. Private keys stay on their own hosts. Use `--linux-devices Vulkan0,Vulkan1` at enrollment for a second R9700. Local workers use pipes.

Resident mode keeps the decoder and workers resident when the current split still fits and reviews placement between independent prompts. See [resident inference](docs/gpu-quickstart.md#resident-inference) for a 256-token run and a 4,096-token follow-up. Long runs score the completion against the handover facts. With enough VRAM, automatic MXFP4 placement balances the 28 routed layers as **9/9/10** across the Windows RTX 5090 and both Linux R9700s. A smaller Windows budget moves the boundary back toward 7/10/11. An optional [one-time Linux cache upgrade](docs/gpu-quickstart.md#expand-the-linux-cache) opens 90 more splits, including 5/11/12 for a busy Windows desktop. One R9700 uses 14/14. For the original manually configured Linux listener and offline certificate setup, see the [manual runbook](docs/gpu-sites.md). The connection direction differs between the two deployment modes.

From a source checkout with Node 22.21.1 or a newer compatible 22.x, run `node tools/gpu-cli.mjs --help`. These checks need no weights or GPU.

~~~sh
node tools/gpu-sites.mjs --describe --config examples/gpu-windows.json --tokens 16384
npm run gpu:plan -- 1048560 2
npm run native:stage:check
~~~

Strict mode requires GPU segment workers. Hosts handle transport, orchestration and token decisions. The native tail worker also performs the final residual readout and normalization on the host. Both operators see plaintext residuals. Use only trusted sites and public test prompts.

**Two-site GPU result** · A Windows RTX 5090 and one Linux R9700 split all 28 routed layers and completed a 16,384-token prompt. All 256 checkpoint choices and 16 generated tokens matched the CPU reference. The FP32 logit hashes differed, so `localParity` remained `false`. Million-token GPU inference remains unverified.

The 16,384-token alpha.4 MXFP4 trial on the 5090 and two R9700s also matched all 256 checkpoint choices and 16 generated tokens against its own MXFP4 CPU reference. Logit hashes differed. See [GPU memory and timing controls](docs/gpu-sites.md#windows-gpu-defaults).

**Native CPU context checks** · [Results through 16,384 tokens](results/native-stages.md) · [Reproduce](docs/native.md#progressive-context-checks) · [Vocabulary checks](results/native-stage-vocab.json)

On a 16,384-token prompt, two Windows workers and two native Linux workers in WSL2 split all 28 routed layers. The distributed target matched local greedy predictions and full FP32 logit fingerprints at all 256 prefill checkpoints and all 16 generated tokens, including after one draft rejection. Larger prompts through 1,048,560 tokens have passed vocabulary checks only.

**Long-context CPU parity** · [Results](results/native-long.md) · [Saved evidence](results/native-long.json) · [Reproduce](docs/native.md#long-context-regression)

The direct MTP chain split all 28 routed layers across two Windows and two native Linux workers in WSL2. On the 2,174-token handover, every generated token and full FP32 target logit fingerprint matched the fresh local greedy reference (48/48), including after seven draft rollbacks. This crossed the 2,048-key indexer threshold on one host. Run `npm run native:long:check` to recheck the saved evidence offline.

**Native CPU parity and sharded KV state** · [Correctness results](results/native.md) · [Build and verify](docs/native.md)

Compact and direct execution now keep target KV, indexer and recurrent tensors only on the process that owns each layer. The combined target-state allocation matched the local model at 116,924,416 bytes for a 4,096-position window. Native Windows and Linux workers reproduced all 32 checked token IDs and full FP32 logit fingerprints across two short prompts and a forced rollback check. The short checks exercised all 28 routed layers.

Rebuild both targets and regenerate local controls for the new CPU arithmetic profile. Use `npm run native:parity` for a four-token correctness check or `npm run native:parity -- --probe-recovery` for the forced rejection path. The performance results below describe earlier builds.

**Windows and WSL2 paired trials** · [Results and parity](results/paired.md) · [Run the experiment](docs/paired.md) · [Paired times](results/paired-comparisons.csv)

Four worker services split all 28 expert layers on one physical machine. On a 2,174-token prompt, compact segmented MTP averaged 158.30 s and direct MTP averaged 168.21 s across four pairs. Both matched Windows local inference at all 384 generated positions using the Windows CPU build through WSL interop. Direct reduced coordinator traffic by 75%. Both routes still crossed the VM boundary four times per pass. The original native Linux trial changed two of 48 tokens on both routes. The direct regression above now matches at those positions. The measurements cover real TLS connections over WSL2 NAT. Geographic WAN latency remains untested.

Use `--context` to choose a power of two from 4,096 to 1,048,576 positions, including the completion. One native Linux worker allocated the full window and passed a short rollback check. End-to-end generation at that length remains unverified. Run `npm run paired:summary` for the strict comparison and `npm run paired:linux` for the separate native diagnostic.

**Direct worker execution and adaptive lossless compression** · [WAN benchmark and parity](results/chain.md) · [Run the lab or independent workers](docs/chain.md)

The v4 layout sends each residual directly through four workers covering all 28 routed layers. Five directed transfers replace eight. Direct adaptive execution reduced total residual traffic by 40.3% and coordinator traffic by 75.5% versus compact raw MTP. Direct raw had the lowest observed distributed mean at 23.34 s. Local responsive MTP averaged 18.19 s. All 4,400 generated positions matched local greedy tokens and target logit fingerprints on the simulated CPU WAN.

Use `--chain --workers 4 --count 28` when splitting and `--codec adaptive` for per-link decisions. Run `npm run chain:summary` for all five configurations and `npm run chain:edges` for per-link costs. Standalone workers require trusted operators. TLS protects links while workers see plaintext residuals.

**Disjoint segment weights and lossless residuals** · [Benchmark and parity](results/compact.md) · [Format, deployment and reproduction](docs/compact.md)

The compact layout reduced assigned files from 41.09 to 28.28 GiB including the head. Compression reduced same-batch traffic by 15.14%. At 25 Mbps the transfer savings exceeded codec costs. At steady 8 Gbps compact raw was fastest. All 2,640 distributed output positions matched local greedy tokens and target logit fingerprints in the simulated WAN experiment.

Use `--compact-segments --workers 4 --count 28` with the splitter to store each target tensor once. Add `--codec exp-zstd` to the segment suite to compress FP32 exponent bytes in both directions. Run `npm run compact:summary` for the three-way comparison and `npm run compact:weights` for file sizes. Raw transport remains the default.

**Four round trips per target pass** · [Benchmark and parity](results/segments.md) · [Placement, protocol and reproduction](docs/segments.md)

Four segments cut mean request time from 31.79 to 21.91 seconds across 16 paired CPU runs on simulated residential links. Total application traffic increased 63.3%, and the first token took longer on every profile. All 1,760 output positions across the two distributed layouts matched local greedy tokens and target logits.

The optional `--segments` split gives each of four workers seven routed layers and the intervening trunk computation. It reduces the 28 sequential expert calls to four segment calls per pass while keeping the same responsive MTP controller. The tradeoffs are larger residual transfers, replicated spine weights and per-request state on workers. Use trusted operators and public prompts. Run `npm run segments:summary` for the paired measurements.

**Responsive speculative depth** · [Five-mode comparison and parity](results/responsive-mtp.md) · [Decision rule and reproduction](docs/responsive-mtp.md)

All 3,300 distributed output positions matched local greedy tokens and target logit fingerprints in the CPU simulation. The new controller detected both RTT changes after two passes. It recorded the lowest mean time on both 8 Gbps profiles. Fixed depth 3 led on the mixed residential paths. Each prompt and condition ran once.

Use `--widths 3,auto,net,online,responsive` with the Nano MTP head and add `0` for local greedy. The new mode estimates how much time an extra accepted proposal could save and reacts to sustained changes in pass time. The `surge` link raises RTT from 12 to 32 ms for eight decode passes, then restores it. Run `npm run responsive:summary` for measured results, `npm run responsive:depth` for decision changes and `npm run responsive:response` for a paired replay of the latency shift.

**Online calibration** · [Benchmark and parity results](results/online-mtp.md) · [Estimator and reproduction](docs/online-mtp.md)

Use `--widths 3,auto,net,online` for the four distributed controllers. Add `0` to the local run for a greedy reference. The online controller estimates the cost of the next verification batch from the most recent 12 completed steps within that request. It uses the same trained Nano head and recovery logic as the other MTP modes. Run `npm run online:summary` for the paired measurements and `npm run online:calibration` for prediction errors on the actual chosen depths.

**Network-aware draft depth** · [Benchmark results](results/network-mtp.md) · [Decision rule and reproduction](docs/network-mtp.md)

Add `net` to the MTP widths to weigh another proposal against the RTT and directional bandwidth of every assigned expert block. The three-way study uses `--widths 3,auto,net` across all 28 routed blocks and `--widths 0,3,auto,net` locally. Use `npm run network:summary` to verify the saved decisions, recovery and greedy parity. Use `npm run network:sensitivity` to vary RTT and upload rate on the same observed prefixes. The new policy is opt-in.

**Adaptive MTP and recovery checks** · [64-token results](results/adaptive-mtp.md) · [Run the study](docs/adaptive-mtp.md)

Use `--mtp HEAD.gguf --widths 0,3,auto` for the local greedy, fixed and adaptive controls. Use `--widths 3,auto` for all 28 distributed expert layers. Add `--probe-recovery` on both runs for a separate forced rollback test. The checker compares each emitted token and the full target logit fingerprint with local greedy inference. Run `npm run adaptive:summary` to verify the paired traces and `npm run adaptive:uplink` for the fixed-RTT network estimates.

**Phase 0 now supports Nano's trained multi-token prediction head with all 28 routed target blocks distributed.** [Learned drafting results](results/learned-drafting.md) · [Build and run MTP](docs/learned-drafting.md) · [Prompt lookup study](results/speculation.md) · [Partition and deploy](docs/speculation.md) · [Earlier WAN benchmark](results/wan.md)

Use `--mtp HEAD.gguf` for greedy and learned runs on prose, code, arithmetic and summarization. In this earlier experiment the head proposes up to three tokens per pass and rolls back rejected suffixes locally. Weight storage for the full split is 6.51 GiB at the coordinator including the head. Run `npm run mtp:check` for request-level evidence and `npm run mtp:summary` for pooled timings. Both commands use the saved results without loading weights.

The [distributed decoder](runtime/wan/suite.mjs) runs the actual Nano graph with 14, 21 or all 28 routed blocks removed from the measured coordinator files. Its full split uses a 3.22 GiB spine and four banks of 5.34–5.53 GiB. Static peers support mutually authenticated TLS across hosts. The benchmark uses local processes and simulated residential paths through 8 Gbps. Workers can read their own activations and routes. Use public prompts with trusted operators.

The [full-model driver](runtime/wan.mjs) distributes the routed branches of the Nano GGUF across persistent CPU or Vulkan processes and simulates directional WAN delays. [Live verification](runtime/wan/audit.mjs) compares the worker returns with the original graph on identical inputs. [Single-site experiments](runtime/bench.mjs) still support rank-level splitting with CUDA, HIP or DirectCompute using unpacked official weights. AMD qualification and physical WAN measurements remain open. The original design review below is the planning baseline.

## CipherSwarm design review

Engineering decision record • 27 December 2026 • Proposed architecture, no measured Moenet deployment

**Fund a federated inference pilot and a bounded encrypted-expert experiment. Hold the open, credit-bearing encrypted chat swarm.** The internet is a good place to choose *which machine serves a session*. In the proposed bank the internet also sits between two computations inside every expert layer. That second use is the constraint. Preserve the ability to recruit small contributors without making the slowest residential machine part of every private answer.

This evaluates the supplied **Stateless Encrypted MoE Expert Bank** proposal, including the three tiers, speculative verification, Module-LWE projection workers, CPU TEE bridge, routing profiles, deterministic kernels and credits. It is a systems review and implementation plan. No independent cryptographic certification, hardware timings, security audit or WAN trial is claimed. All newly proposed targets are engineering hypotheses.

## Start with Mistral 5 Nano on AMD and NVIDIA

**The base experiment is Mistral 5 Nano Preview. Both GPU vendors are required from the first milestone.** Run the same checkpoint on AMD and NVIDIA, then have both execute parts of one request in both directions. Assign by verified capabilities and measured costs. The scheduler should never silently exclude one vendor. Mixed inference is a release requirement, with compatibility still to be demonstrated.

Nano has **28 routed blocks** among 72 sublayers. Each selects 10 of 512 routed experts plus a shared path. Its latent experts use clamped squared ReLU, so the proposal's SwiGLU kernel cannot implement this model as written. With the built-in three-token drafter, 80% illustrative acceptance and 12 ms RTT, 56 sequential rounds impose a 672 ms floor and a 4.39 token/s ceiling. Test an AMD–NVIDIA contiguous split before attempting remote projections. [Model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) · [Experiment specification](docs/00-nano.md)

Keep the first Nano benchmark internal. Review the [weight license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) before giving outside volunteers access or offering hosted inference. Mixtral and Qwen remain comparison models.

## Decisions to make now

| Question | Decision | What would change it |
|---|---|---|
| Can a distributed inference network provide useful capacity? | **Yes, pilot.** Route whole sessions to warm regional replicas. Give volunteers independent public batch jobs, signed artifact distribution and optional complete replicas. | Compare quality, cost per successful job, tail latency and utilization against one managed pool. Stop adding regions that do not improve availability, cost or locality. |
| Can small GPUs pool memory for a model that fits nowhere individually? | **Conditional.** First try local quantization and CPU/expert offload. Then use one contiguous cut within one authorized pool. Keep expert parallelism inside a measured fast fabric. | Require a real capacity gain or a measured win over the best local alternative under the same privacy contract. |
| Should strangers compute encrypted expert projections? | **Research only.** Test one public model, one traffic trace and one metro. Prioritize asynchronous scoring. Keep the local spine as a separate protocol. | Require measured bytes in both directions, client memory fit, verified numerical behavior, a defensible privacy and integrity contract, and a repeatable economic win. |
| Can users keep a request private? | **Local first.** Offer a separate, client-verified confidential endpoint when users explicitly accept CPU **and** GPU hardware trust. Named operators require explicit trust. Untrusted volunteers receive only explicitly public jobs. | If the requirement is secrecy from all providers with no hardware trust, provide local execution or decline. Encrypted research does not inherit the confidential service label. |
| Should the team build a DHT, escrow or slashing now? | **Defer.** Use a signed regional directory, quotas and private usage accounting. | Revisit decentralized discovery only after measured scaling or governance needs. Require independent adjudication and a sustainable unit cost before economic incentives. |

## Findings that change the plan

1. **Correct the traffic baseline.** The authors withdrew CipherGenome pending institutional IP review. Its archived version describes a 1,024-token forward window on two H100s in one host. The 6.8× figure compares **31.34 to 4.59 MB/token** across configurations. The 8.94 MB/token hint result already incorporates the largest change. There is also a separate 23 GB hint. Results do not establish autoregressive text generation, home WAN speed, mobile feasibility or malicious-worker correctness. [Status](https://arxiv.org/abs/2609.35883) · [Historical §§3–5 and Tables 8–10](https://arxiv.org/html/2609.35883v1)
2. **Measure committed tokens and pauses.** Nano's proposed split at 30 ms has a 1.68 s propagation floor per sweep. With three proposals and optimistic independent 80% conditional acceptance, the ceiling is 1.76 committed tokens/s before all other work. Delivering several tokens together still leaves long pauses. [Model and calculations](docs/02-feasibility.md)
3. **Protect the routing decision.** Expert identity, count, order and timing are prompt-derived. Neither two relays nor a small decoy multiplier substantiates general privacy. The design keeps sensitive routing inside the chosen boundary. [MoEcho, Table 3](https://arxiv.org/pdf/2508.15036#page=10) · [Route privacy preprint, Table X](https://arxiv.org/html/2612.10721v1)
4. **Keep the hardware trust choice explicit.** A CPU-only trusted gateway driving encrypted projections and a complete confidential CPU+GPU replica have different guarantees. The former remains a research track. In Bifrost+ even Qwen3 0.6B took 26.585 s to first token at 64 input tokens and 22.250 s per subsequent token on its testbed. [Bifrost Table 5](https://arxiv.org/html/2606.17421v1)
5. **Treat parallel capacity as earned.** At 100 nodes, 16 distinct layer-specific experts per node provide 1,600 placements. Nano needs 14,336 routed placements for a single complete trunk copy. A regional backbone, larger bundles or fewer supported profiles must close the gap. [Nano configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json)

## Reading order

| Deliverable | Use it to decide |
|---|---|
| [Windows builds and GPU checks](docs/windows-build.md) | Choose the Vulkan or native CUDA toolchain and verify RTX 5090 kernel results |
| [Base experiment · Nano on AMD and NVIDIA](docs/00-nano.md) | Pin the released checkpoint, plan the mixed GPU run and qualify both execution orders |
| [1 · Evidence and claim audit](docs/01-evidence.md) | Which results transfer to this system, how to compare compression methods, which claims to withdraw |
| [2 · Feasibility and economics](docs/02-feasibility.md) | Latency, bytes, client fit, useful capacity, failure amplification and local crossover |
| [3 · Architecture and protocols](docs/03-architecture.md) | Components, trust boundaries, execution, placement, typed contracts, failure handling and operations |
| [4 · Privacy and correctness](docs/04-assurance.md) | What can be promised, attestation policy, kernel reproducibility, verification and abuse controls |
| [5 · Build and validation plan](docs/05-delivery.md) | Owners, milestones, experiments, data collection, release gates and explicit stop conditions |
| [Planning calculator](tools/feasibility.mjs) · [Tests](tools/feasibility.test.mjs) | Reproduce the budgets or summarize non-overlapping decode cycles with no network access |

Run from this directory with Node.js 22. No packages, credentials, models or GPU are required.

```sh
node tools/nano.mjs
node tools/feasibility.mjs
node tools/feasibility.test.mjs
node tools/feasibility.mjs tools/example-cycles.json
```

[nano.mjs](tools/nano.mjs) calculates the base checkpoint footprint and split budgets from the [experiment profile](tools/nano-profile.json). The example cycle trace is synthetic. It shows how to charge failed work to delivered tokens. Keep measurement files outside version control. Source links sit beside the claims they support. Treat research preprints as leads to reproduce. The proposed first purchase is a **four-week measurement effort**, with a decision at the end of week one on whether even the most favorable network and memory budgets justify integrating the encrypted path.
