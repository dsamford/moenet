# Kernel selection

A device picks its kernels by family, operation and row count. No setting is needed. The default uses a faster kernel only if it writes the same bits as the earlier one and was faster on a card of that kind. A card without such a measurement keeps the earlier kernels.

`MOENET_KERNELS=baseline` returns every backend to the earlier kernels. It cannot be combined with one of the variables below.

| Device | Default | Variable for comparisons |
|---|---|---|
| R9700 (gfx1201) | `all,joined,beside,wide,ahead,many,near,scan,times,gate`, residual and decode fusion at every row count | `MOENET_GFX1201`, `MOENET_FUSION` |
| RTX 40 series (SM89) | Packing from 1 row, attention and recurrence from 4, dense products above 16 rows and from 256 groups, router from 32 | `MOENET_CUDA_KERNELS` |
| Battlemage (Xe2) | Packed dense, expert and mixer products, attention, recurrence | `MOENET_INTEL` |
| RTX 5090 (SM120) | Earlier kernels, fusion at one row | `MOENET_CUDA_KERNELS`, `MOENET_CUDA_MIXER16`, `MOENET_FUSION` |
| Other cards | Earlier kernels | The same variables |

On gfx1201, `wide` starts above 64 rows (router: above 32) and `ahead` ends at 16. `many` starts at 64 rows. `near` scores every index key and picks the best 2,048. From 32,768 to 262,144 keys a sample narrows the cutoff, so the picks need two passes over the scores instead of six. Longer contexts use the six passes again: the sample is then too thin for the candidates that fit in local memory. **Contexts of 1M tokens therefore need a larger sample before this saves time there.** `scan` starts at 128. It does the convolution, normalization and update of a recurrent mixer in one launch. At 2,048 rows that takes 1.9 ms instead of 3.6 ms. `times` chooses which launches run at the same time with measured times that grow with the rows. `gate` chooses the experts from rounded sums with an error bound from 256 rows, and keeps a router in BF16 tiles below that. Any list in `MOENET_GFX1201` keeps fusion on, like the default, unless `MOENET_FUSION` says otherwise. `MOENET_GFX1201=off` and `MOENET_KERNELS=baseline` also turn fusion off. Before this rule a list without `MOENET_FUSION` ran without fusion: check `kernel_fusion` in older logs.

These choices stay off:

- `online` and `precise` attention and the half-width split change the order of rounded additions. They need the paired 840-question run first.
- `short` and `pack` keep the bits, but no gain is proven. `turn` merges the end of a block with the reads of the next one. It keeps the bits, but it was not faster on an R9700.
- The 2-bit draft matrix is a file in the plan, not a kernel setting.
