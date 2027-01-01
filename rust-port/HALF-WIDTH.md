# Two HIP cards, half of every Nano block each

`half_width` is an opt-in layout for two R9700s. Both cards run every block of a stage together. It halves the weight memory per card. In the first seven-block test it was 10% faster than one card at four rows. It changes the rounding of some sums, and **no quality test has been run yet**. Without the option, nothing changes.

## Use

Give the stage exactly one helper:

```json
"helpers": [{"half_width": true, "blocks": {}, "device": {"backend": "hip", "path": "matrix", "index": 1, "...": "..."}}]
```

The plan is refused for Flash, for other backends or paths, with a `transfer` setting, and together with column parallelism, expert shards, paged experts or border layers. Joined prefill, remote peers and DFlash2 taps are refused when the stage runs.

`MOENET_FUSION` works in this layout for the routed reads, the expert input and, where the head count allows it, the recurrent output. The mixer update and the feed-forward read stay separate, because the update adds both cards' results first.

## Layout

| Part | Each card holds |
|---|---|
| Attention and recurrent heads | its half of the heads and of their state |
| Experts, shared and dense feed-forward | every matrix with half of the hidden channels |
| Latent-up projection | half of the output columns |
| Norms, routers, index keys, full-attention K and V, residual streams | everything |

The encoded blocks of 32 weights are cut, never changed. Down projections leave partial sums. The cards add the two halves in the same order, so their residuals, routes and expert weights stay bit-identical to each other.

A block with a feed-forward part needs two exchanges. The experts read the residual before the mixer writes to it, so the first exchange carries the mixer output and the expert sum together. The second carries the shared or dense output. Blocks without a feed-forward part need one.

The cards exchange through one page-locked host buffer. Kernels write and read it in place. An event pair orders both queues, without a CPU wait inside a batch. The buffer has two generations. The [Verus model](hip_fence_bounds.rs) covers their reuse, given events that HIP reports faithfully. No card accesses the other card's memory.

## Seven-block test

Nano blocks 3–9, calibrated Q8_0 trunk, MXFP4 experts, 4,096 recorded rows at four rows per batch. Two Radeon AI PRO R9700s, ROCm 10.1.0, `MOENET_GFX1201=all`. Five fresh processes per layout in alternating order, timed through the final wait of both cards. The host load average was 5–9. **These figures are from the revision before this branch was moved to main `c4f78b9`. They need a repeat on the final commit.**

| Run | One card, ms | Two halves, ms |
|---:|---:|---:|
| 1 | 5.966 | 5.372 |
| 2 | 5.941 | 5.294 |
| 3 | 5.965 | 5.356 |
| 4 | 5.980 | 5.316 |
| 5 | 5.949 | 5.405 |
| **Median** | **5.965** | **5.356** |

* **Memory:** 5.50 GB per card, against 10.94 GB on one card, plus 0.25 MB of host memory.
* **Repeatability:** all five runs of each layout gave identical bytes. After every block both cards held the same residual, expert IDs and weights. Replay and rollback were bit-identical.
* **Difference to one card:** in block 3 the parts differ by 1.6e-7 to 2.9e-7 (median relative error per row). The difference grows through the blocks. After block 9 the residual differs by 6.6e-3 in the median row and 7.4e-2 in the worst. There is no seven-block control with a last-bit input change yet, so it is open how much of this is the model amplifying normal rounding.

Other batch sizes have not been timed.

## Before any wider use

1. Repeat the seven blocks on the final commit, at 1, 4, 8 and 16 rows.
2. Run the paired 840-question comparison that the [handoff](R9700-HANDOFF.md) requires. The lower 95% bound must be above −2 percentage points.
3. Keep the exact layouts selectable.

## Checks

* Unit tests cut every Nano tensor and check that each weight goes to exactly one card, in head order.
* `MOENET_HALF_CHECK=1` compares both cards after every block. It waits after each block, so leave it off when timing.
* `MOENET_HALF_TRACE=PATH` (qualification builds) records the mixer output, the expert sum and the feed-forward output of each block, for either layout.
* `cargo test --test exchange_hardware -- --ignored` in `accelerator` checks and times the exchange alone on a reserved pair.
