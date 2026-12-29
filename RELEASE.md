# Moenet v0.1.0-alpha.4

This prerelease adds **MXFP4 expert weights** for Mistral 5 Nano and a **7/7/14** split across one Windows RTX 5090 and two Linux Radeon AI PRO R9700s. Both sites must run alpha.4 and select `--profile mxfp4`. IQ2 remains the default.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.4/moenet-v0.1.0-alpha.4-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.4/moenet-v0.1.0-alpha.4-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.4/SHA256SUMS) and extract into a fresh folder. Both packages include Node.js. The [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.4/docs/gpu-quickstart.md#native-mxfp4-experts) covers model preparation and first-time registration.

## Scheduling and memory

* Prompt prefill now defaults to five batches in flight at eight tokens per batch. Use `--pipeline 1` for the serial baseline. Optional `--warm-up` exercises rollback and clears state before the request.
* Each GPU defaults to its reported free VRAM. A matching PCI address allows a second check against NVIDIA or Linux AMDGPU counters. The lower reading wins. A local `--vram-limit Vulkan0=23GB` limits admission on that device. Saved limits persist per state directory. Reset with `--vram-limit auto`. These estimates cannot guarantee driver residency.
* Source tools now include the [offline placement planner](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.4/docs/gpu-placement.md) and [per-layer expert store](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.4/docs/expert-layers.md). The live worker still uses the GGUF segments.

## Upgrade an enrolled two-card worker

1. Keep the existing server state, certificate pin and two-GPU enrollment. Stop the old server when idle and start the new Windows package with `.\moenet.cmd --server --bind 0.0.0.0 --port 18442 --profile mxfp4`. Use your configured bind address and port.
2. On Linux, run `./moenet verify` and `./moenet inventory`. Reuse the two-GPU state directory. Include the same `--state DIR` as before if you set one.
3. Run `./moenet --worker --profile mxfp4 --sync-only`. The worker downloads segments 1–3 into a separate cache. Reserve 40 GB for the 38,292,870,976 bytes of model data. Interrupted transfers resume.
4. When both cards are available, run `./moenet --worker --profile mxfp4 --allow-inference`. Leave the worker connected for one trial. The first card takes seven routed layers and the second takes fourteen. The one-card enrollment selects 14/14.

## Verification and limits

* A 128-token IQ2 loopback check with a Windows GPU coordinator and local CPU workers for the remote stages matched across depths 1 and 5 for all 28 routed layers. Greedy, forced-rejection and learned MTP trials each matched their own token, checkpoint and logit baseline. Live two-site performance at depth 5 remains unmeasured.

* Windows now prefers dedicated Vulkan memory and emits timing diagnostics by default. GPU checkpoint output is valid JSON even when the first checkpoint spans multiple batches.
* The Windows MXFP4 stage completed a 128-token local test with both 32,768 and 1,048,576 positions allocated. Live MXFP4 execution on the R9700s, end-to-end parity and full million-token input remain unverified.
* The bundled CPU reference is IQ2 only. To verify MXFP4 parity, generate a matching CPU control with [tools/mxfp4-reference.mjs](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.4/tools/mxfp4-reference.mjs) from the source checkout. A run without a reference reports `localParity` as `null`.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The MIT-licensed code and binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.4/THIRD_PARTY_NOTICES.md).
