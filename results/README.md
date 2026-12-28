# Mistral 5 Nano Preview · Local control measurements

The subsequent [full-model expert offload study](wan.md) connects the routed branches to worker processes and measures simulated WAN profiles. These earlier local runs establish the controls.

27 December 2026 · [Runtime and reproduction guide](../docs/runtime.md) · [Design review](../README.md)

**The RTX 5090 sped up decode. The CPU delivered the first visible text sooner.** The relative end-to-end result changed across launches. The measurements support running either local placement and retaining explicit controls. There is too little evidence for a fixed scheduling preference.

## Matched full-model workload

The same 512-token public science lesson prompt generated 128 tokens on every call. Two server launches per placement yielded two cold and three warm requests each. The table pools the three warm calls per placement. First visible text and wall times are arithmetic means. End-to-end rates divide 384 generated tokens by the sum of all three warm request durations. Decode rates use the server's decode step counts weighted by decode time.

| Placement | Mean first visible | Mean wall | Decode tok/s | End-to-end tok/s | Warm wall range |
|---|---:|---:|---:|---:|---:|
| CPU only, 40 trunk blocks | 12.33 s | 31.75 s | 6.44 | 4.03 | 26.02–35.92 s |
| CPU + RTX 5090, 25 of 40 trunk blocks on Vulkan | 15.54 s | 29.52 s | 8.93 | 4.34 | 27.94–30.42 s |

The larger placement requested 26 GPU layers. The engine recorded 25 trunk blocks on Vulkan and 15 on CPU. Across these calls, partial offload increased pooled throughput by 7.5% and delayed the first visible chunk by 3.21 seconds on average. The first launch favored CPU, 4.92 versus 4.24 tok/s. The second favored partial offload, 4.39 versus 3.70 tok/s. Other host activity varied. Each placement repeated its own answer consistently across five calls, but the answers differed between placements. No claim of output parity, tail latency or a stable speedup follows from this sample.

| Launch | CPU evidence | CPU + NVIDIA evidence | Cold load plus first generated chunk, CPU / partial |
|---|---|---|---|
| Initial, one warm call | [CPU](lesson-cpu.json) | [RTX 5090](lesson-nvidia26.json) | 15.55 s / 53.47 s |
| Repeat, two warm calls | [CPU](repeat-cpu.json) | [RTX 5090](repeat-nvidia26.json) | 21.07 s / 38.18 s |

Reproduce the pooled comparison from the project root. Arguments alternate between control and trial reports. The tool checks measured lengths, settings, stopping conditions and device consistency across repeats.

~~~powershell
node tools/compare-text.mjs results/lesson-cpu.json results/lesson-nvidia26.json results/repeat-cpu.json results/repeat-nvidia26.json
~~~

## Setup and boundaries

- Windows, Ryzen 9 9950X3D, 128 GiB host RAM, RTX 5090 with 32,607 MiB reported and NVIDIA driver 610.88. The integrated Radeon was disabled throughout. Only one physical GPU participated. Other applications remained running. Available GPU memory varied from around 4 GiB in the early trials to over 23 GiB before larger placements. Vulkan's reported budget differed from the physical free-memory reading.
- The [IQ2_XXS GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf) is 26,760,020,512 bytes. Verified SHA-256 is `72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839`. The GGUF and license are local under `%LOCALAPPDATA%\Moenet\models`.
- Text trials used llama.cpp b13735, 8 CPU threads, context 1,024, batch 128, microbatch 64, memory mapping, no repack, no prompt caching, greedy seed 42 and MTP off. The public workloads used a zero reasoning budget except for the initial 32-token probes. Timing begins after local template calibration. Cold means a newly started server, with possible file cache reuse.
- All text rates in the comparison include prefill unless labelled decode. First visible time is from request submission to the first streamed text chunk. Decode uses llama.cpp's own step accounting. Outputs that reached 128 tokens were truncated by the configured cap. Text equality on a single prompt does not establish quality or numerical equivalence.

## Additional text probes

| Public task | CPU | CPU + RTX 5090, three trunk blocks offloaded | Interpretation |
|---|---|---|---|
| 28 input, 42 generated | [4.27 tok/s](visible-cpu.json) | [2.54 tok/s](visible-nvidia.json) | All six calls returned the same visible answer. Two warm calls per placement. First visible ranges were 1.68–1.92 s and 2.16–2.51 s. |
| 512 input, short response | [35 generated](sized-cpu.json) | [54 generated](sized-nvidia.json) | Different natural stopping points. Excluded from the equal-length comparison. |
| 28 input, low reasoning, cap 32 | [CPU probe](text-cpu.json) | [GPU probe](text-nvidia.json) | No visible answer before the limit. These runs measure generation activity only. |

## Expert execution at layer index 5

One deterministic public pair of residual inputs drove the original Nano router and selected ten experts from 512. The worker benchmark uses a separate official checkpoint fixture, with MXFP4 and BF16 tensors expanded to FP32. Each row below includes host routing, gathering, projection and shared-branch work. The routed column measures only the middle dispatch interval including local IPC. Values are medians after warmup. The CPU controls are scalar JavaScript references, so these ratios do not predict gains against a tuned CPU kernel or full text generation.

| Placement | Measured rows | Site ms | Routed ms | Vectors checked | Max absolute error |
|---|---:|---:|---:|---:|---:|
| [CPU control, CUDA series](experts-native.json) | 30 | 104.51 | 65.08 | 363 | 0 |
| [RTX 5090 CUDA](experts-native.json) | 30 | 43.65 | 4.88 | 363 | 3.73e-7 |
| [CPU control, DirectCompute series](experts-d3d11.json) | 10 | 76.44 | 50.22 | 132 | 0 |
| [RTX 5090 DirectCompute](experts-d3d11.json) | 10 | 45.06 | 5.33 | 132 | 2.15e-6 |
| [CUDA then DirectCompute](experts-cross-api.json) | 30 | 54.02 | 4.83 | 363 | 2.86e-6 |
| [DirectCompute then CUDA](experts-cross-api-reverse.json) | 30 | 48.99 | 3.90 | 363 | 1.91e-6 |

All checked values passed the configured tolerance. Each repetition checks ten expert outputs and one combined vector, including three warmups in the 30-row series or two in the 10-row series. These are repeated computations of one route.

**Same-request diagnostic passed on one GPU.** The two worker processes each supplied five of the ten contributions with positive GPU timing. Reversing worker order swapped ownership of alternate ranks. Both reports correctly record `mixedVerified: false`. CUDA and DirectCompute accessed the same NVIDIA board. AMD, HIP and physical AMD/NVIDIA text and expert execution still require a qualifying host. A successful matrix run can include skipped placements.

## Phase 0 decision

The local harness is usable for further experiments. No mixed-vendor release decision follows from this machine. The expert worker path is independent of the GGUF generation path. Neither experiment measures encrypted projections, remote network costs, speculative verification, cold NVMe paging or private inference. The proposed residential WAN speedup gate remains open.
