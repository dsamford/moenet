# Kernel selection

A device picks its kernels by family, operation and row count. No setting is needed. The default uses a faster kernel only if it writes the same bits as the earlier one and was faster on a card of that kind. A card without such a measurement keeps the earlier kernels.

`MOENET_KERNELS=baseline` returns every backend to the earlier kernels. It cannot be combined with one of the variables below.

| Device | Default | Variable for comparisons |
|---|---|---|
| R9700 (gfx1201) | `all,joined,beside,wide,ahead,many,near,scan,times,gate`, residual and decode fusion at every row count | `MOENET_GFX1201`, `MOENET_FUSION` |
| RTX 40 series (SM89) | Packing from 1 row, attention and recurrence from 4, dense products above 16 rows and from 256 groups, router from 32 | `MOENET_CUDA_KERNELS`, [CUDA experiments](CUDA-MIXERS.md) |
| Radeon Instinct MI50 and other gfx906 cards | `dense,experts,float`: packed products with dot instructions, shared weight reads for the router | `MOENET_DOT` |
| Battlemage (Xe2) | Packed dense, expert and mixer products, attention, recurrence | `MOENET_INTEL` |
| RTX 5090 (SM120) | Earlier kernels, fusion at one row | `MOENET_CUDA_KERNELS`, `MOENET_CUDA_MIXER16`, `MOENET_FUSION`, [CUDA experiments](CUDA-MIXERS.md) |
| Other cards | Earlier kernels | The same variables |

The packed products of `MOENET_DOT` need dot instructions and 64 lanes per group, but no matrix units. Up to eight rows, or eight jobs of one expert, share one read of the weights. Results have the same bits as those of `quant_project`. `float` does the same for the router's FP32 rows without packing them, with the bits of `float_project`. gfx906 uses them by default. `MOENET_DOT=all` selects them on the other AMD cards without matrix units (gfx101x, gfx103x), where they have only been compiled. They have not run on a gfx906 card yet: the evidence so far is a CPU model of the device with 64 lanes per wave. `moenet-gpu dots ORDINAL [speed]` in a build with `qualification` checks them on a card against a calculation on the CPU, without model files. [first-session-amd.sh](package/first-session-amd.sh) goes on with real layers.

On gfx1201, `wide` starts above 64 rows (router: above 32) and `ahead` ends at 16. `many` starts at 64 rows. `near` scores every index key and picks the best 2,048. From 32,768 to 262,144 keys a sample narrows the cutoff, so the picks need two passes over the scores instead of six. Longer contexts use the six passes again: the sample is then too thin for the candidates that fit in local memory. **Contexts of 1M tokens therefore need a larger sample before this saves time there.** `scan` starts at 128. It does the convolution, normalization and update of a recurrent mixer in one launch. At 2,048 rows that takes 1.9 ms instead of 3.6 ms. `times` chooses which launches run at the same time with measured times that grow with the rows. `gate` chooses the experts from rounded sums with an error bound from 256 rows, and keeps a router in BF16 tiles below that. Any list in `MOENET_GFX1201` keeps fusion on, like the default, unless `MOENET_FUSION` says otherwise. `MOENET_GFX1201=off` and `MOENET_KERNELS=baseline` also turn fusion off. Before this rule a list without `MOENET_FUSION` ran without fusion: check `kernel_fusion` in older logs.

These choices stay off:

- The half-width split changes the order of rounded additions. With `fold`, `halves` and `online,precise` it passed the paired 840 questions and 56 long documents ([HALF-WIDTH.md](HALF-WIDTH.md)). It stays an option.
- `online` and `precise` attention change it too. They are on only in `generate` and `serve` sessions like the ones that passed that run: Nano with Q8_0 weights, and every card an AMD card in the same machine. Over 840 questions with two seeds each, the scores were 91.43% with them and 90.71% without (+0.71 points, 95% interval −0.24 to +1.67, limit −2). On long documents the difference was +0.45 points (−0.89 to +1.79, limit −3), and 120 of 120 answers were the same with and without fusion. The half-width split, Flash, other weight formats, mixed makers and the `run` command keep the exact kernels. So do sessions with remote workers, unless both ends name `"attention": "precise"` in their start files ([SERVICE.md](SERVICE.md)). With 8-bit links it missed the limit of −2 points (int8 with precise attention: 90.36 against 91.43% of 840 questions x 2, difference -1.07 points [-2.02, -0.12], not allowed), so they always use the exact kernels. `MOENET_GFX1201=all,joined,beside,wide,ahead,many,near,scan,times,gate` selects the exact kernels in every session.
- `short` and `pack` keep the bits, but no gain is proven. `turn` merges the end of a block with the reads of the next one. It keeps the bits, but it was not faster on an R9700.
- The 2-bit draft matrix is a file in the plan, not a kernel setting.
