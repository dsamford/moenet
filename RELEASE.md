# Moenet v0.1.0-alpha.5

Moenet now places routed layers automatically across two enrolled Linux GPUs. With two equally fast R9700s and sufficient VRAM, the Windows RTX 5090 keeps seven MXFP4 layers and the R9700s run ten and eleven. Both workers reuse the original GGUF files. The single Linux GPU route stays at 14/14. The default profile is still IQ2.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.5/moenet-v0.1.0-alpha.5-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.5/moenet-v0.1.0-alpha.5-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.5/SHA256SUMS) and extract into a fresh folder. Both packages include Node.js. The [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.5/docs/gpu-quickstart.md#native-mxfp4-experts) covers model preparation and first-time registration.

## Upgrade an existing MXFP4 deployment

1. Extract the new packages on both hosts. Reuse the existing private state directories, model paths and certificates. Run `verify` and `inventory` on both hosts.
2. Restart the idle Windows server using the existing bind and port with `--profile mxfp4`.
3. From the new Linux folder, run `./moenet --worker --profile mxfp4 --allow-inference --cache-only`. Supply the previous `--state` and `--model-dir` overrides if you used them. This connection checks the local caches before readiness and transfers zero model bytes. A missing file stops the trial. Use `--sync-only` separately to populate a new worker.
4. On Windows, use `moenet.cmd list` and then `moenet.cmd run CODE --tokens 16384 --out trial.json`. Add `--reference` with a matching MXFP4 CPU control for parity.

## What changes

* The planner checks available VRAM and local limits for every contiguous Linux layer split. Optional worker `--layer-ms` measurements let it balance cards with unequal speeds. The assignment stays fixed throughout inference. The cached site boundary and one duplex WAN connection stay the same.
* Windows now warms up both sites by default. `--no-warm-up` requests a cold start. The default depth stays at five, with `--pipeline` accepting 1 through 8.
* The report records placement, model transfer, startup, warm-up and inference timing. It is written before teardown. Linux emits per-worker segment timings locally.
* A local RTX 5090 test produced identical output bytes across all 21 remote layers for one eight-row input using both 10/11 and three seven-layer spans. That check used the Windows GPU sequentially. Live mixed-GPU performance with the new cut and million-token inference remain unverified.

* The bundled CPU reference is IQ2 only. To verify MXFP4 parity, generate a matching CPU control with [tools/mxfp4-reference.mjs](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.5/tools/mxfp4-reference.mjs) from the source checkout. A run without a reference reports `localParity` as `null`.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The MIT-licensed code and binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.5/THIRD_PARTY_NOTICES.md).
