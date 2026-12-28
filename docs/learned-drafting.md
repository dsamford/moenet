# Learned speculation for Mistral 5 Nano

The [adaptive depth study](adaptive-mtp.md) extends this baseline with per-position confidence, exact target logit fingerprints and controlled rejection probes. Use fresh matched control files when running the new decoder.

[Measured results](../results/learned-drafting.md) · [Native MTP driver](../runtime/wan/mtp.hpp) · [Decoder](../runtime/wan/decode.cpp) · [Experiment CLI](../runtime/wan/suite.mjs) · [Placement and peer setup](speculation.md)

## Execution

The target remains the pinned 26.76 GB Nano UD-IQ2_XXS model. Its graph has 40 trunk blocks, 28 with routed experts. The optional local drafter is the pretrained [ggml-org MXFP4 multi-token prediction head](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b). It is one additional block, numbered 40, with its own embeddings and output matrices. It remains outside the 40-bit trunk offload mask. All 28 routed trunk branches can therefore stay on separate workers. Drafting requires no network calls.

The coordinator owns tokenization, target attention, recurrent state, routing, shared experts, draft attention and verification. The two models share token IDs. The loader checks every vocabulary entry and end-of-generation flag, the 3,072-wide state interface and the presence of exactly one trained head. The runner pins the complete target and head by SHA-256. It verifies the split files against the trusted split manifest. All prompts use raw text with the target tokenizer. The sidecar's chat template is unused.

1. **Prefill.** Both contexts start empty. The CPU target exports every hidden row, including rows that do not request logits. For each input token at position p the drafter receives that ID and the target state at p−1. A zero row initializes the first position. The coordinator retains the final target row across microbatches.
2. **Draft.** With one selected token pending, run the trained head recursively for up to three tokens. Each speculative step uses its own preceding predicted state. Stop at an end token or the remaining generation budget. Reserve one target correction or bonus slot. Clear the provisional draft suffix after prediction.
3. **Verify.** A single causal target pass evaluates the pending input plus the proposals. Every remote worker receives those rows in one frame per assigned block. The first mismatch commits the target correction. A full match uses the extra prediction as a bonus token. Only target-selected IDs are emitted.
4. **Recover.** Rebuild the head's committed prefix using true target rows. Remove unaccepted target suffixes using llama.cpp's bounded recurrent rollback. The retained state includes the pending input and accepted proposals. The correction or bonus becomes the next pending input. The runtime verifies sequence positions after every trim and fails on a failed removal. The local recurrent implementation may internally replay retained state updates. This requires no additional full target evaluation across the network.
5. **Account.** Traces include proposed IDs, accepted counts, trimmed rows, committed tokens, target sweeps, draft time, synchronization time, actual frame lengths and worker coverage. At the end of a request there is no need to update or trim the final caches. The next request clears them. The checker distinguishes rejected rows from earlier prompt lookup's full replay passes.

The API follows the [b13735 MTP implementation](https://github.com/ggml-org/llama.cpp/blob/b13735/common/speculative.cpp) and [Nano graph](https://github.com/ggml-org/llama.cpp/blob/b13735/src/models/nemochonk.cpp). K=0 in MTP mode leaves the head loaded but performs no drafting, synchronization or hidden-row export. All K values use the same CPU reference arithmetic, disabled flash attention and a three-token target rollback window. The head uses its own non-recurrent context. Without --mtp the original history-based runner remains available.

## Reproduce

Use [the Windows x64 build requirements and verified split instructions](speculation.md). From the workspace root run the following in PowerShell 7. Rebuild after native changes when no test is using the binaries. The fetch helper verifies an existing file in place, or downloads the pinned 3,530,462,432-byte artifact into the target model directory on C:. Keep the Mistral license with the weights.

~~~powershell
& ./runtime/wan/build.ps1
$cache = Join-Path $env:LOCALAPPDATA 'Moenet\models'
$target = Join-Path $cache 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf'
$head = & ./runtime/wan/fetch-mtp.ps1 -ModelDir $cache
$layout = Join-Path $cache 'phase0\28'

# Run this once only if the four-bank split is absent.
if (-not (Test-Path -LiteralPath "$layout\manifest.json")) {
  node runtime/wan/split.mjs --model $target --dir $layout --count 28 --workers 4
}

$base = 'results/local/mtp-reference.json'
$wan = 'results/local/mtp-wan.json'
$trial = @('--mtp', $head, '--threads', '6', '--tokens', '16', '--widths', '0,3')
node runtime/wan/suite.mjs @trial --model $target --out $base
if ($LASTEXITCODE -ne 0) { throw 'Check the local control before comparing runs' }
node runtime/wan/suite.mjs @trial --dir $layout --control $base --devices CPU --links cable,fiber,gig8,residential --out $wan
if ($LASTEXITCODE -ne 0) { throw 'Check the distributed report' }
node tools/spec-check.mjs $base $wan
node tools/mtp-summary.mjs $base $wan
~~~

Use fresh result paths each time. Increase --runs and --tokens for longer trials. The limits are 20 repetitions and 256 generated IDs. The built-in MTP workloads are prose, code, arithmetic and summary. The summary command requires the full 28-block matrix across all four built-ins at K=0 and K=3. The general trace checker also accepts selected workloads, additional draft widths of 1 or 2, and user-supplied public prompts. A mismatch retains the JSON and the CLI returns exit code 2. The independent checker fails if an output differs from the local greedy IDs.

To inspect the checked-in reports without loading weights, run these commands.

~~~powershell
node --test tools/feasibility.test.mjs test/*.test.mjs
npm.cmd run --silent mtp:check
npm.cmd run --silent mtp:summary
~~~

## Custom experiments

- **Workloads.** Pass the same --public-prompts FILE.json to both runs. Use a JSON object with 1–64 unique names and single-line UTF-8 strings, for example `{"translation":"Translate into French. The train leaves at noon."}`. Use lowercase letters, numbers, underscores and hyphens, starting with a letter. Keep each prompt within 4,096 bytes and 512 target tokens. Use --workloads to select a subset. The report includes prompt text, generated text, token IDs and predictions. Only use material suitable for the chosen operators.
- **Link rates.** Use --up 5,25,100,1000,8000 --rtt 30 --down 300 to isolate the effective upstream rate. The named gig8 profile changes both directions to 8,000 Mbps at 12 ms RTT. The [residential profile](../tools/residential.json) models each worker separately. A link's usable rate in either direction is bounded by the corresponding sender and receiver. The model excludes contention, TLS overhead, packet loss and internet jitter.
- **Independent machines.** Replace --links with --peers FILE.json to use the [static mutual-TLS endpoints](speculation.md#run-on-independently-managed-hosts) with no synthetic delay. Install the draft head only at the coordinator. The full control checkpoint can stay on a separate reference machine. Bring the trusted reference JSON to the coordinator. The simulated split does not require a complete checkpoint there.
- **Hardware.** The coordinator uses CPU reference kernels in the learned experiment. Banks support CPU and explicit Vulkan IDs per host, including a mix of AMD and NVIDIA in one request. The controlled comparison forces CPU. For a local GPU test use --devices mixed after checking free VRAM. Run the same token checks on every new backend. Mixed GPU output parity remains a separate measurement.
- **Privacy.** The MTP-specific hidden states stay at the coordinator. Workers see their assigned activations and top-10 routes for real and provisional input rows, plus timing and frame sizes. Rejection and variable verification lengths may disclose further information. TLS protects traffic in transit. Worker confidentiality, resistance to collusion and malicious-worker verification remain open.
