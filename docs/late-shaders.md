# Shaders compiled during a request

Vulkan builds a pipeline when an operation first needs it. In llama.cpp b13735 Shaderc turns GLSL into SPIR-V on the CPU, then the driver compiles the SPIR-V. A driver's disk cache can save the second step. The first runs again in every process. A resident session pays for both only once.

The choice of pipeline depends on the batch rows and on the cache size `n_kv`, which grows in steps of 256 positions. A request can therefore stall long after it starts, when it first reaches a new combination.

## See what compiles, and when

Set `MOENET_GPU_SHADERS=1` before starting the Linux site. Each worker prints a line for a batch with newly created pipelines.

~~~text
MOENET_GPU_SHADERS {"request":2,"phase":"commit","pos":3840,"rows":8,"count":1,"shadercMs":21.1,"driverMs":3.4,"pipelines":[...]}
~~~

- `request` counts batches at position zero. With warm-up, request 1 is the warm-up itself. Lines from request 2 onward are what it missed.
- `phase` is `segment` for a worker. The coordinator uses `head` and `tail` for its first and last blocks, `draft` for one MTP prediction and `commit` for an MTP cache update.
- Each entry in `pipelines` has the name, the Shaderc time and the driver time, in milliseconds. Pipelines built while loading count toward the first batch. Timings exclude failed Shaderc variants that fell back without creating a pipeline. Concurrent compilation times can overlap.

The alpha.10 Linux x64 package includes the instrumented Vulkan backend. Worker startup lines identify each GPU and its blocks. Only the value `1` enables shader logging. The default Windows build has no shader events because `build.ps1` copies the prebuilt `ggml-vulkan.dll`, which lacks this patch. The coordinator lines appear only where the decoder is built with the patched backend, as in the Linux lab build used for the measurements below. It changes no computation, and prints nothing when unset.

## What depends on position and rows

Measured on one Radeon AI PRO R9700 with Mesa RADV, the IQ2 target and the MXFP4 MTP head. The runs used alpha.5's short warm-up, or none beyond 2,048 positions. Times add Shaderc and the driver, from one to three runs that began with an empty driver cache. Both target workers and the MTP head shared the card, so whichever process came second found some shaders in the cache. The upper values are the uncached cost. Other vendors can use other pipelines, names and times. NVIDIA was not measured.

| First needed at | Where | Pipelines | Time, ms |
|---|---|---|---:|
| position 1,024 | target and MTP | `soft_max_f32_wg512` | up to 284 |
| 1,792 | target and MTP | `split_k_reduce` | 6 to 57 |
| 2,048, sparse attention | target | `lightning_indexer`, `topk_radix`, `top_k_mask`, a fused `mul_mat_vec_f32` and two more | 268 to 481 |
| 2,048, sparse attention | MTP | the same group with two `mul_mat_vec_bf16` | 634 to 725 |
| 3,840 | MTP | a fused `add_f32` | 20 to 25 |
| above 16,384 cached positions | target and MTP | `soft_max_large1`, `2` and `3` | 38 to 57 |
| each new row count beyond 2,048 | target | a fused `mul_mat_vec_f32` | 133 to 230 |
| first draft beyond 2,048 | MTP | `mul_mat_vec_bf16`, plain and fused, and a fused `mul_f32` | 138 to 190 |
| first commit of 4 or of 3 rows | MTP | nine, mostly `mul_mat_vec_q8_0` and `mul_mat_vec_bf16` | 667 to 681, and 797 to 830 |
| first commit of 2 rows, short prompt | MTP | seven | 444 |

A single row beyond 2,048 positions needed one more target pipeline. The commit rows depend on what the warm-up already ran.

The run with a 31,864-token prompt found no other threshold. Positions from 31,928 to 32,768 were not run.

## Prepared graphs per row count

Compiled shaders are only part of the cost of a new row count. llama.cpp b13735 keeps one prepared graph per context. When a batch has another number of rows, it builds the graph, places it in memory and records its Vulkan commands again, even for a row count it has seen before. Adaptive drafting changes the row count in most rounds, and the MTP head alternates between one-row drafts and wider commits.

Strict GPU contexts therefore keep one prepared graph per combination of row count and output rows. All graphs of a context share its compute buffer. Warm-up prepares the normal prefill tile and the verification and commit widths. A partial last prefill batch can still prepare a graph on first use. With `MOENET_GPU_SHADERS=1` each context reports a new one once:

~~~text
MOENET_GPU_GRAPH rows 5 outputs 0, 3 in this context
~~~

This applies to the coordinator, the MTP head and Vulkan workers on Windows and Linux. HIP, CUDA and SYCL segment workers use separate kernels. Rebuild the decoder and llama.cpp library together. The alpha.12 binaries predate this cache. For a comparison, set `MOENET_ROW_GRAPHS=0` before starting a site to use one graph again. Compare hashes with the same model, backend, inputs and batch sizes. Each site controls its own setting.

How much it saves depends on the workers. The table shows the extra time of a round whose row count changed, against a nearby round of the same answer with the same number of rows. Three workers on two Radeon AI PRO R9700, coordinator on one of them, adaptive drafts, 16 prompt rows. Mean with a 95% interval from resampled pairs.

| Workers | Link | One graph | Graph per row count |
|---|---|---:|---:|
| Vulkan | none | +30.2 ms (26.0 to 34.2) | +3.8 ms (1.0 to 6.4) |
| HIP | simulated, 42 ms round trip | +2.6 ms (0.9 to 4.6) | +0.3 ms (-0.6 to 1.2) |

With native workers only the coordinator's own contexts are left, so expect little: with HIP workers the whole round didn't get measurably shorter. CUDA workers and Windows were not measured.

## Smallest warm-up

The original three-proposal experiment covered every row above except 3,840 with the following steps.

1. A full tile (8 or 16 rows) at position zero, committed to the MTP head.
2. A full tile and commit near the prompt boundary, beyond 2,048 positions.
3. From there, a draft, a decode and a commit for 4, 3, 2 and 1 rows, each committing all its rows.

The fixed-depth long warm-up seeds the cache positions and adds one rollback. The following measurements used this sequence on the R9700.

| Request after warm-up | Still compiled |
|---|---|
| 16,384-token prompt, 64 output tokens | one `add_f32` in the MTP head at 3,840, about 24 ms |
| then 1,156 and 2,083-token prompts in the same session | nothing |
| 31,864-token prompt, 64 output tokens | the same `add_f32`, and `soft_max_f32_wg512` at 1,024, up to 164 ms once per process |
| 16,384 positions through the MXFP4 segments 1, and 2 with 3 | nothing |

Alpha.10 defaults to adaptive drafting and normally warms a 16-row prefill tile. Its long warm-up exercises a seven-proposal rollback and commits eight through one rows. At and beyond the prompt boundary, both sites enforce the rollback window plus one row, including during warm-up. The measurements above predate that sequence. A trial with `--execute` and a site file, at most 16 output tokens and no registered peer uses only the short warm-up, so it still compiles the pipelines beyond 2,048 positions during the request.
