# Kernel selection

A device picks its kernels by family, operation and row count. No setting is needed. The default uses a faster kernel only if it writes the same bits as the earlier one and was faster on a card of that kind. A card without such a measurement keeps the earlier kernels.

`MOENET_KERNELS=baseline` returns every backend to the earlier kernels. It cannot be combined with one of the variables below.

| Device | Default | Variable for comparisons |
|---|---|---|
| R9700 (gfx1201) | `all,joined,beside,wide,ahead,many`, residual and decode fusion at every row count | `MOENET_GFX1201`, `MOENET_FUSION` |
| RTX 40 series (SM89) | Packing from 1 row, attention and recurrence from 4, dense products above 16 rows and from 256 groups, router from 32 | `MOENET_CUDA_KERNELS` |
| Battlemage (Xe2) | Packed dense, expert and mixer products, attention, recurrence | `MOENET_INTEL` |
| RTX 5090 (SM120) | Earlier kernels, fusion at one row | `MOENET_CUDA_KERNELS`, `MOENET_CUDA_MIXER16`, `MOENET_FUSION` |
| Other cards | Earlier kernels | The same variables |

On gfx1201, `wide` starts above 64 rows (router: above 32) and `ahead` ends at 16. `many` starts at 64 rows. Setting `MOENET_GFX1201` to any value, also `off`, leaves fusion to `MOENET_FUSION`.

These choices stay off:

- `online` and `precise` attention and the half-width split change the order of rounded additions. They need the paired 840-question run first.
- `short` and `pack` keep the bits, but no gain is proven.
- `scan` keeps the bits. One launch does the convolution, normalization and
  update of a recurrent mixer. At 2,048 rows it takes 1.9 ms on an R9700
  instead of 3.6 ms in three launches. At 1 to 64 rows there is no clear gain.
- `times` (needs `beside`) keeps the bits. It chooses which launches run at the
  same time with estimates that grow with the rows. On an R9700, blocks 3-9 take
  142.0 instead of 146.2 ms at 2,048 rows and 74.4 instead of 77.0 ms at 1,024.
- The 2-bit draft matrix is a file in the plan, not a kernel setting.
