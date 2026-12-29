# Moenet v0.1.0-alpha.9

Windows and Linux can now negotiate up to **16 prompt rows per batch** and **16 batches in flight**. The defaults remain 8 rows and depth 5. Use `--rows 16 --pipeline 8` to change only the batch width relative to a depth-8 baseline. Both settings also accept `auto`. At contexts above 524,288 positions use 8 rows. Generation and MTP verification remain sequential.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.9/moenet-v0.1.0-alpha.9-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.9/moenet-v0.1.0-alpha.9-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.9/SHA256SUMS), extract into a fresh directory and run `verify`. Each archive includes Node.js. Upgrade both sites together. Registered alpha.8 workers negotiate at most 8 rows and depth 8.

## Two-site MXFP4 comparison

Reuse the two-card enrollment, original state and model directories, and verified cache. Keep Windows on the same address, port and MXFP4 profile. For new installations, follow the [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/gpu-quickstart.md#resident-inference).

On Linux, run the following from the extracted directory. Append existing `--state` and `--model-dir` options if needed. Each Windows release closes one idle session. The loop connects twice because batch width stays fixed within a session.

~~~sh
./moenet verify && ./moenet inventory || exit 1
for rows in 8 16; do
  ./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident \
    2>"resident-${rows}-$(date +%s).log" || exit 1
  sleep 5
done
~~~

On Windows, set `$rows` to 8 for the first connection and 16 for the second. Replace `CODE` with the approved two-card ID. Wait for `ready` before submitting the primer. After each submission, wait for `list` to show `resident` with the indicated number of completed requests before continuing.

~~~powershell
$rows = 8
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --extended-handover --rows $rows --pipeline 8 --out "primer-$rows.json"
# Wait for resident, requests 1
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --extended-handover --rows $rows --pipeline 8 --out "trial-$rows.json"
# Wait for resident, requests 2
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

* The optional `--extended-handover` exercise requests a longer briefing for the same 48 stations. Check `generatedTokens` and `stop` for natural completion. A capped answer may cover only some stations. The original prompt remains available without the flag.
* Confirm `prefillRows`, matching prompt hashes and layer counts, zero model transfer, and `residency.reused` on the measured requests. Check prompt throughput separately from sustained generation. Hashes can differ across batch widths. Inspect the quality and coverage fields and the generated text.
* A change in placement can reload a resident route between requests. Free memory and per-card limits still govern admission. The [placement guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/docs/gpu-placement.md) covers the planner.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.9/THIRD_PARTY_NOTICES.md).
