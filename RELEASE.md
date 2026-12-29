# Moenet v0.1.0-alpha.8

Alpha.8 keeps a resident GPU route warm when a tighter layer split would leave the slowest movable stage unchanged. It still rebalances for a faster stage, memory pressure or operator limits. A fixed Windows stage no longer hides improvements between Linux cards.

The Linux worker can log shader compilation by request, phase, position and row count. Set `MOENET_GPU_SHADERS=1` before launch. See the [shader guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.8/docs/late-shaders.md). The stock Windows Vulkan DLL provides batch timings only. Worker errors now identify the GPU and its routed blocks.

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.8/moenet-v0.1.0-alpha.8-windows-x64.zip) or [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.8/moenet-v0.1.0-alpha.8-linux-x64.tar.gz). Verify the archive against [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.8/SHA256SUMS) and extract into a fresh folder. Both packages include Node.js. The [quickstart](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.8/docs/gpu-quickstart.md#resident-inference) covers model preparation and first-time registration.

## Existing two-GPU Linux enrollment

Upgrade both packages and reuse the enrollment, state directory and model cache. Start Windows with the original port, address and MXFP4 profile. Verify the bundles and run inventory. A full four-shard alpha.7 cache is ready for reuse. For a smaller cache follow the optional [one-time expansion procedure](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.8/docs/gpu-quickstart.md#expand-the-linux-cache). Keep your existing state and model directory arguments. Use a fresh log path for each session.

~~~sh
./moenet verify
./moenet inventory
MOENET_GPU_SHADERS=1 ./moenet --worker --profile mxfp4 --cache-only --allow-inference --resident 2>resident-linux.log
~~~

On Windows, start a trial after the worker is ready. Wait for resident status after each run. Release the idle session when finished.

~~~powershell
.\moenet.cmd run CODE --tokens 16384 --output-tokens 256 --pipeline 8 --out first.json
.\moenet.cmd list
.\moenet.cmd run CODE --tokens 16384 --output-tokens 4096 --out second.json
.\moenet.cmd list
.\moenet.cmd release CODE
~~~

* The 256-token primer and 4,096-token follow-up use independent prompts on one connection. Verify the same decoder PID and layer counts, `residency.reused=true`, `rebalance.reload=false`, and zero startup batches and warm-up time on the second report. Generation can end naturally before the requested limit.
* Free VRAM on each GPU is the default. Local limits remain hard ceilings. Use `--vram-limit auto` to clear previously saved limits.
* The planner checks 132 splits with the standard cache or 222 with an expanded cache. At 16 GB free on Windows it can choose 5/11/12 with the expanded cache. At 24 GB it can return to 9/9/10. These examples assume equal speed, a 16K prompt and 32 GB free per Linux card.
* A compatible split keeps the model warm. A change drains both sites and reloads the new assignment before the next prompt. The session automatically releases after five minutes idle.
* Long-output reports include source-grounded quality, coverage, recovery words, speculative verification timings and sustained speed. Inspect the text for omissions and paraphrases.

Use trusted operators and public trial inputs. Both sites see intermediate activations. The MIT-licensed code and binary bundles exclude model weights, credentials and drivers. See the [third-party notices](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.8/THIRD_PARTY_NOTICES.md).
