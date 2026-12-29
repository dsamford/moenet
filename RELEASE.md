# Moenet v0.1.0-alpha.11

Alpha.11 adds two independent generation experiments. **Head returns** move dense blocks 38 and 39 and the final read and normalization to the last GPU. The reply shrinks from 36 KiB to 12 KiB per row, keeping FP32 throughout. The request is unchanged. **Verified history** uses agreement between two earlier spans in the current answer to propose a continuation. The target verifies every proposal. The decoder falls back to marginal-cost MTP when the evidence is weak.

Both features are optional. Existing sessions start with full replies. The default draft mode remains adaptive on supported peers. This release also includes fixed depths 3–7, marginal pricing, prefix replay, quality checks for the extended handover, per-worker timing and [matched trial analysis](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.11/docs/gpu-return-comparison.md). Pipeline depth controls prompt overlap.

## Upgrade an enrolled MXFP4 worker

Download [Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.11/moenet-v0.1.0-alpha.11-windows-x64.zip) and [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.11/moenet-v0.1.0-alpha.11-linux-x64.tar.gz). Compare each archive with [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.11/SHA256SUMS). Extract into fresh directories. Keep your existing state, model directories, port and per-card limits. The Windows server must use alpha.11 before syncing the tail. Use the original path options on Linux if you have custom locations.

~~~sh
./moenet verify && ./moenet inventory || exit 1
./moenet --worker --profile mxfp4 --sync-only --tail || exit 1
MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker --profile mxfp4 --allow-inference --cache-only --resident --tail 2>"alpha11-$(date +%s).log"
~~~

The separate transfer adds just 311,211,040 bytes to an existing Linux cache. Model weights and credentials are excluded from releases. Both sites verify the same pinned file. A return-mode change reloads and warms both GPU pools between requests. Prime again before timing. Keep all workers trusted with plaintext activations.

## Validation scope

The RTX 5090 partial-model test exercised the final worker, rollback and projection on the same physical GPU. All 69 decisions and logit hashes matched across three requests. A loopback transfer verified the exact tail and a second sync sent zero model bytes. These checks establish framing and local equivalence for the fixture. Full-model generation speed, quality and numerical behavior across vendors require live evaluation. See the [deployment guide](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.11/docs/gpu-quickstart.md).
