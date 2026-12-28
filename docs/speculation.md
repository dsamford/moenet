# Distributed Nano inference with batched verification

The [learned MTP guide](learned-drafting.md) adds general-purpose prompts, a pretrained head and local rollback. This page also covers the original prompt lookup control.

[Measurements](../results/speculation.md) · [Native decoder](../runtime/wan/decode.cpp) · [Benchmark driver](../runtime/wan/suite.mjs) · [Verifier](../tools/spec-check.mjs)

One Windows coordinator runs the Mistral 5 Nano Preview IQ2_XXS spine. It owns tokenization, attention and recurrent state, routing, shared branches, residuals, proposal generation and token selection. Each bank holds the up and down matrices for all 512 routed experts at its assigned blocks. A call evaluates all ten selected experts for every row and returns the weighted 768-wide result. All 28 routed blocks can be remote. The coordinator waits for that result before it can continue. Adding a bank divides storage and authority over the work. It cannot make dependent layers concurrent.

## Build and split

Use the [Windows x64 build prerequisites](wan.md) and [verified local model](runtime.md). Add OpenSSL 3 for the temporary lab credentials. Git for Windows supplies a supported executable. The scripts use Node 22, the pinned llama.cpp b13735 ABI, VS 2022 and PowerShell 7. Stop experiments before rebuilding.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$model = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$root = Join-Path $cache 'phase0'
node --test tools/feasibility.test.mjs test/*.test.mjs

# Skip creation when reusing the already verified layouts on this machine.
node runtime/wan/split.mjs --model $model --dir "$root\28" --count 28 --workers 4
node runtime/wan/split.mjs --model $model --dir "$root\21" --count 21 --workers 3 --reuse-dir "$root\28"
node runtime/wan/split.mjs --model $model --dir "$root\14" --count 14 --workers 2 --reuse-dir "$root\28"
~~~

[The splitter](../runtime/wan/split.mjs) walks the GGUF tensor table, checks the routed pairs, rewrites counts and offsets, and streams the original quantized bytes into separate files. It hashes the source and re-reads each output before publishing the manifest. Keep MISTRAL-LICENSE.md beside the source. The three layouts need about 51.1 GB of additional disk on one volume with hardlinks. Use new directories for new splits. Treat linked banks as immutable.

The 28-block layout stripes seven blocks per bank. Reuse takes complete banks in manifest order. It leaves all other weights on the spine. A fresh split without reuse takes the first requested routed blocks and stripes them across the requested number of workers. Select any count from 1 through 28. The export split(model, directory, owners) also accepts explicit ownership lists. The native graph can omit a tensor pair only when the coordinator has configured that block for offload. A missing response stops inference. Run the older [shadow audit](wan.md) with complete weights for independent numerical comparisons.

## Reproduce the CPU measurements

Use fresh output names. These commands keep reports separate from the checked-in evidence. They use four CPU threads per native process, 18 generated tokens and one timed repetition by default.

~~~powershell
$out = 'results/local'
node runtime/wan/suite.mjs --model $model --workloads copy,rejection,prose --widths 0,4,8 --out "$out/base.json"
foreach ($n in 28,14,21) {
  node runtime/wan/suite.mjs --dir "$root\$n" --control "$out/base.json" --devices CPU --out "$out/$n.json"
  if ($LASTEXITCODE -ne 0) { throw "Trial $n failed" }
}
$full = @('--dir', "$root\28", '--control', "$out/base.json", '--devices', 'CPU')
node runtime/wan/suite.mjs @full --widths 8 --up 5,25,100,1000,8000 --rtt 30 --down 300 --out "$out/up.json"
node runtime/wan/suite.mjs @full --links cable --workloads rejection,prose --out "$out/stress.json"
node runtime/wan/suite.mjs --dir "$root\14" --control "$out/base.json" --devices CPU --links cable --bank-nodes 1,1 --out "$out/pair.json"
node runtime/wan/suite.mjs @full --paths tools/residential.json --widths 0,4,8 --out "$out/paths.json"
node tools/spec-check.mjs "$out/base.json" "$out/14.json" "$out/21.json" "$out/28.json" "$out/up.json" "$out/stress.json" "$out/pair.json" "$out/paths.json"
~~~

- **Controls** use the full local model with dispatch disabled. Copy favors long successful drafts. Rejection tests recurrent rollback. Prose is a short unconstrained completion. The commands above use these fixed prompts. The JSON includes token IDs, decoded output and timing. A token mismatch retains the report, excludes that comparison and returns exit status 2. The checker recomputes token hashes, prompt matching, batch sizes, bytes, link costs and per-bank coverage. It emits CSV with ratios above one indicating faster execution.
- **Timing** starts after tokenization and state clearing and ends after generation. It includes prompt evaluation, target verification, state handling, network waits and replay. First-token time measures the first selected ID. The host timer also covers process I/O, reset and detokenization. Startup, hashes, TLS handshakes, model load and one warmup per workload are separate. Increase --runs for repeated trials. The order of widths reverses across successive links and repetitions. Reference ratios use the median matched control. Working sets are process high-water marks including warmup. Memory mapping means many pages can stay untouched.
- **Capacity** defaults to a 16 GiB weight-file allowance per node. The control is intentionally exempt. Each bank defaults to one simulated node. Use --bank-nodes 1,1 to account for two banks on a single remote machine. The same placement can use two remote ports. For configured endpoints use a consistent hostname per physical machine. The driver groups equal host strings without resolving aliases. These are file budgets. Leave additional space for runtime memory, scratch, KV, checkpoint buffers, GPU allocations and the OS.
- **Adapters** default to auto for simulated peers. The local inventory prefers an enabled AMD and NVIDIA Vulkan pair if the bank sizes and a 512 MiB allowance per bank fit their reported free memory. Otherwise it uses CPUs. --devices mixed requires both. --devices CPU forces all banks to CPU. Explicit lists such as --devices Vulkan0,Vulkan1,CPU,CPU follow manifest order. Use runtime/text.mjs --server .cache/wan-engine/llama-server.exe --list-devices to inspect local IDs. The coordinator remains on CPU. A requested GPU failure aborts the run.

Check the driver-reported free VRAM before requesting accelerators. The Vulkan inventory can show a much higher allocation budget than current physical availability on Windows. In this experiment nvidia-smi reported only about 5.1 GiB free on the RTX 5090, below a single seven-block bank. Auto-selection is a placement heuristic, with no guaranteed reservation.

## Speculation and recurrent state

After prefill the first greedy token is pending. At each step the coordinator finds an earlier match for the last three committed token IDs, including the prompt. It proposes up to K subsequent tokens from the same history and reserves space for a correction or bonus. K ranges from 0 to 16. This technique needs no auxiliary weights and has limited coverage on novel text. The experiment uses raw completions and greedy argmax.

One target evaluation scores the pending token and all proposed tokens in a single causal batch. The coordinator commits matching tokens up to the first disagreement, then emits the target correction. A fully accepted batch earns the target's final bonus. If there is no proposal, it executes one normal greedy step. Every nonempty proposal saves the llama.cpp sequence state before evaluation. On rejection, unless generation has ended, the decoder restores the attention and recurrent state and replays only the pending input and accepted prefix. The correction remains pending. The trace charges that replay as another full set of bank calls. No reference continuation enters the proposer.

## Network assumptions and actual peers

The default lab path uses real TCP with mutual TLS 1.3 over loopback and separate native workers. [Link shaping](../runtime/wan/network.mjs) delays the application frame before dispatch and the reply before delivery. Each direction adds half the RTT and the serialization time for that frame. With B rows each request has 16 + 3,152 B bytes and each reply 16 + 3,072 B bytes. There is one outstanding call. The byte counters exclude TLS, TCP and IP overhead. The shaper omits packet loss, congestion, jitter, contention, relay overhead, disconnections and retransmissions. Timers report actual injected waits separately from the ideal budget.

Uniform profiles give effective directional bottlenecks in decimal Mbps. [The heterogeneous example](../tools/residential.json) specifies the coordinator connection and each peer's RTT and local upload/download speeds in manifest order. The request rate is the minimum of coordinator upload and peer download. Replies use the minimum of peer upload and coordinator download. Keep --paths, --links, --up and --peers mutually exclusive.

### Run on independently managed hosts

Use authorized hosts, provisioned credentials and reachable addresses. The lab certificate generator is for disposable loopback trials only. On each worker install the built engine and runtime, its own bank file and license. On the coordinator install the engine, spine.gguf, trusted manifest, license and local reference JSON. The control may originate from a larger reference host. The coordinator needs no bank files in this mode. The manifest and control come from the trusted preparation step.

For example, start the first bank from the four-bank layout with a worker certificate issued for worker-0.example and a client certificate issued for coordinator.example. Replace the documentation IP and paths with the assigned ones. Use exact DNS subject alternative names and a private CA trusted by each side. Enroll each peer separately. Keep private keys on the machine that owns them.

~~~powershell
node runtime/wan/peer.mjs --host 192.0.2.1 --port 9443 --model C:/nano/bank-0.gguf --blocks 3,8,13,18,23,28,33 --device CPU --threads 4 --ca ca.pem --cert worker.pem --key worker.key --client-name coordinator.example
~~~

Start one listener per bank using that bank's exact block list. On the coordinator, peers.json is an array with one object like this for each bank, ordered by the manifest. Paths resolve from the working directory.

~~~json
{
  "host": "192.0.2.1",
  "port": 9443,
  "servername": "worker-0.example",
  "ca": "ca.pem",
  "cert": "coordinator.pem",
  "key": "coordinator.key"
}
~~~

~~~powershell
node runtime/wan/suite.mjs --dir C:/nano/28 --control results/local/base.json --peers peers.json --devices CPU,CPU,CPU,CPU --widths 0,8 --out results/local/hosts.json
~~~

Device IDs belong to the worker host. An AMD machine and an NVIDIA machine may both advertise Vulkan0. Specify matching IDs on both ends. Configured peers disable synthetic delays, so service time includes actual network transit. The internet label identifies this mode and does not verify physical location. The endpoint checks mutual TLS identities, the bank digest, block mask, device and frame order. Each bank serves a single coordinator at a time. No discovery, NAT traversal, replication, consensus or automatic failover is provided.

**Privacy boundary.** The coordinator keeps text and state, but each participating operator receives readable latent vectors, expert IDs, gate weights, sequence and timing information for its own blocks. A peer can observe the same request repeatedly. Splitting banks limits each peer's direct view only when operators are independent. It gives no established protection against semantic inference, collusion or dishonest computation. Use public test prompts on trusted hosts. The bank handshake binds configuration and does not attest execution.
