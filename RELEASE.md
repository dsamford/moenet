# Moenet v0.1.0-alpha.6

This release adds GPU residency across requests, long-context warm-up, placement based on available VRAM across both sites and longer generation trials with factual checks.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.6/moenet-v0.1.0-alpha.6-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.6/moenet-v0.1.0-alpha.6-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.6/SHA256SUMS) and extract into a fresh folder. Both packages include Node.js. The [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.6/docs/gpu-quickstart.md#resident-inference) covers model preparation and first-time registration.

## Existing two-GPU Linux enrollment

Upgrade both packages. Keep the same credentials, private state and model cache. Start the Windows server with the existing bind address, port and MXFP4 profile. Verify both packages and check inventory.

~~~sh
./moenet --worker --profile mxfp4 --cache-only --allow-inference --resident
~~~

On Windows, start a trial after the worker is ready. Wait for resident status after each run. Release the idle session when finished.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --pipeline 8 --out first.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 1024 --out second.json
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

* The worker stays loaded for compatible requests, with an automatic five-minute idle timeout between runs. Each prompt starts with clean state. Ordinary one-shot workers remain supported.
* The three-card MXFP4 route can use 9/9/10 layers when memory permits. Smaller budgets shift more work to Linux. No new weights are needed for cached trials.
* Warm-up includes synthetic positions near the requested prompt length and all draft commit widths. Startup and steady inference are timed separately.
* Output caps above 16 request a detailed handover. Reports measure source-grounded factual accuracy, missing fields, repetitions and throughput. Natural early termination is preserved. The maximum output is 4,096 tokens subject to available context.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The MIT-licensed code and binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.6/THIRD_PARTY_NOTICES.md).
