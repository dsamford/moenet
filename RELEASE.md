# Moenet v0.1.0-alpha.10

GPU trials default to **16 prompt rows** where supported. With both sites upgraded, generation automatically adjusts between three and seven MTP proposals per target sweep. A sweep can be shorter at end of generation. A longer accepted prefix can save WAN round trips. It also costs additional draft work and activation traffic.

The decoder uses previous sweep time, per-proposal time, observed prefix acceptance and the current draft margins. The target model verifies every proposed token. On the first disagreement the decoder commits the target's choice, rolls back unused state and starts again. The report includes `draftMode`, `draftHistogram` indexed by proposal count, `decodeSweeps` and per-step timing evidence. The controller resets for each request.

Use `--draft fixed` for the previous three-proposal policy or `--draft adaptive` to require the new protocol. Older registered workers use fixed drafting if the option is omitted. Contexts above 524,288 positions and pre-alpha.9 workers default to eight prompt rows. Pipeline depth still defaults to five.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.10/moenet-v0.1.0-alpha.10-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.10/moenet-v0.1.0-alpha.10-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.10/SHA256SUMS), extract into a fresh directory and run `verify`. Each archive includes Node.js. Upgrade both sites together. Registered alpha.8 workers negotiate at most 8 rows and depth 8.

## Two-site MXFP4 comparison

Reuse the two-card enrollment, original state and model directories, and verified cache. Keep Windows on the same address, port and MXFP4 profile. For new installations, follow the [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.10/docs/gpu-quickstart.md#resident-inference).

On Linux, start one resident session for each mode you want to test. Keep the existing `--state` and `--model-dir` options if you use them.

~~~sh
./moenet verify && ./moenet inventory || exit 1
./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident \
  2>"resident-$(date +%s).log"
~~~

On Windows, replace CODE with the approved worker ID. Wait for `ready` before the primer and check for `resident` after each request. Use a fresh session with the same flags and `$mode = 'fixed'` to reproduce alpha.9 drafting.

~~~powershell
$mode = 'adaptive'
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --draft $mode --pipeline 8 --out "primer-$mode.json"
# Wait for resident, requests 1
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --draft $mode --pipeline 8 --out "trial-$mode.json"
# Wait for resident, requests 2
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

* The optional `--extended-handover` exercise requests a longer briefing for the same 48 stations. Check `generatedTokens` and `stop` for natural completion. A capped answer may cover only some stations. The original prompt remains available without the flag.
* Confirm `prefillRows`, matching prompt hashes and layer counts, zero model transfer, and `residency.reused` on the measured requests. Check prompt throughput separately from sustained generation. Hashes can differ across batch widths. Inspect the quality and coverage fields and the generated text.
* A change in placement can reload a resident route between requests. Free memory and per-card limits still govern admission. The [placement guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.10/docs/gpu-placement.md) covers the planner.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.10/THIRD_PARTY_NOTICES.md).
