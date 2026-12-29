# Moenet v0.1.0-alpha.7

Alpha.7 rechecks VRAM on all three GPUs between independent prompts. A one-time cache upgrade lets the Windows coordinator run as few as one routed layer. Both Linux cards can take more work when the Windows desktop is busy.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.7/moenet-v0.1.0-alpha.7-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.7/moenet-v0.1.0-alpha.7-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.7/SHA256SUMS) and extract into a fresh folder. Both packages include Node.js. The [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.7/docs/gpu-quickstart.md#resident-inference) covers model preparation and first-time registration.

## Existing two-GPU Linux enrollment

Upgrade both packages and reuse the enrollment, state directory and model cache. Start Windows with the original port, address and MXFP4 profile. Verify the bundles and run inventory. To expand a standard three-shard Linux cache, reserve another 12.79 GB on Linux and run the first command once. The second command starts a resident worker with no model transfers during inference. Keep any custom state and model directory arguments on both commands.

~~~sh
./moenet --worker --profile mxfp4 --sync-only --full-cache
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

* Free VRAM on each GPU is the default. Local limits remain hard ceilings. Use `--vram-limit auto` to clear previously saved limits.
* The planner checks 132 splits with the standard cache or 222 with an expanded cache. At 16 GB free on Windows it can choose 5/11/12 with the expanded cache. At 24 GB it can return to 9/9/10. These examples assume equal speed, a 16K prompt and 32 GB free per Linux card.
* A compatible split keeps the model warm. A change drains both sites and reloads the new assignment before the next prompt. The session automatically releases after five minutes idle.
* Long-output reports include source-grounded quality, coverage, recovery words, speculative verification timings and sustained speed. Inspect the text for omissions and paraphrases.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The MIT-licensed code and binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.7/THIRD_PARTY_NOTICES.md).
