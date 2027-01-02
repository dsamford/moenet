# Two HIP cards, half of every Nano block each

`half_width` is an opt-in layout for two R9700s. Both cards run every block of a stage together. It halves the weight memory per card. On seven blocks it took 4% less time than one card at one row, 12% less at four and about 20% less at 16. It changes the rounding of some sums. Together with `fold`, `halves` and `online,precise` it passed 840 short questions and 56 long documents ([below](#layout)). **Other combinations haven't been tested.** Without the option, nothing changes.

## Use

Give the stage exactly one helper:

```json
"helpers": [{"half_width": true, "blocks": {}, "device": {"backend": "hip", "path": "matrix", "index": 1, "...": "..."}}]
```

The plan is refused for Flash, for other backends or paths, with a `transfer` setting, and together with column parallelism, expert shards, paged experts or border layers. Before they read any weights, `generate` and `serve` refuse a DFlash2 drafter, remote blocks, a wider coordinator, and other stages with `expert_slots` or other helpers in the same plan. Before every batch the program checks that both cards hold its input. `MOENET_LOCAL_OVERLAP=1` is accepted with this layout, and `2` falls back to `1`. See [what has been checked](#checked-so-far). At `af9b0e0` and before, either setting gave wrong output here, because the second card never received the new input. Files with grouped int8 (IQ8R) get the scale of 128 columns into each block of 32 first, and are cut after that. At `af9b0e0` and before this step was missing. Such files gave wrong output and read past the end of the matrices. Joined prefill is refused when the stage runs. A batch has at most 1,024 rows, or 128 with grouped int8 (IQ8R), the largest sizes whose memory accesses have all been checked. An automatic `tile` stays below that by itself.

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

With `halves` in `MOENET_GFX1201` each card also keeps its own half in its arena. It then fetches only the other half from the host buffer, and issues all those loads before it waits for the first one. A sum of two halves doesn't depend on their order, so the bits stay the same. It works with and without `fold`. Off by default.

`fold`, also in `MOENET_GFX1201` and off by default, saves launches in batches of up to 16 rows. A kernel that produces the next product's input packs it itself, with the bits of `pack_codes`. It helps whole blocks per card as well.

`online,precise` computes attention in one launch here too, if it is asked for. Its usual kernel needs a multiple of 16 heads, and a card has 8 of Nano's 16. So `amd_attn_half` takes one row per group, and each matrix instruction carries the large and the small parts of 8 heads side by side. Batches of up to 1,024 rows have run on the CPU stand-in, with every access inside its buffer and the same bytes as batches of 16; larger ones keep the older kernels. It changes the last bits, so it stays off by default.

An earlier build passed 840 questions with two seeds each: the split with `fold`, `halves` and `online,precise` got 90.42% right, whole blocks per card with the default kernels 90.71%. The difference is −0.30 points, 95% interval −1.31 to +0.71, limit −2. The prompts were short, about 120 tokens. `amd_attn_half` has been rewritten since. The new one isn't the same machine code, but its output was equal in all tests: on cards, blocks 3–9 with 4,096 rows in batches of 1, 4 and 16, and 32 chat prompts with MTP; on the stand-in, batches of 128, 256 and 512 rows.

The new one passed long documents: 56 documents of 16K to 128K tokens, 1,344 answers per layout, no drafter. The split got 92.34% right, whole blocks per card 93.15%. The difference is −0.82 points, 97.06% interval −2.38 to +0.67, and the limit of −3 was fixed beforehand. At 64K and 128K alone it is −0.39 points (−2.21 to +1.43). The whole blocks ran in an earlier build with the default kernels. So the difference includes the newer build and `online,precise`, not only the split. The texts differ: 275 of the 1,344 answers have the same tokens. Questions that need two places in the document did worst, 96.43% against 98.51%. Not tested: drafting with long documents, IQ8R, and more than 128K tokens.

Both together, switched from batch to batch in one process on blocks 3–9, with equal output:

| Rows per batch | Without, ms | Difference, ms | 95 % interval |
|---:|---:|---:|---:|
| 1 | 2.475 | −0.356 | −0.368 to −0.343 |
| 4 | 3.901 | −0.216 | −0.224 to −0.205 |

## MTP without second copies

A drafter shares the last stage's card, and this layout leaves about 4 GB free there. Two options in the `draft` part of a request save card memory. They need the native MTP drafter on HIP or CUDA and are off by default.

| Option | Effect | Saves |
|---|---|---:|
| `host_embeddings` | keeps the drafter's embeddings in page-locked system memory, same bits | 1.61 GB |
| `target_head` | scores guesses with the target's output matrix, can change which tokens are guessed | 0.86 GB |

The target still decides every token.

On two Radeon AI PRO R9700s with `fold`, `halves`, both options and three guesses, this layout gave 123 tok/s over 31 chat prompts. Whole blocks per card gave 96 tok/s with the drafter's own matrix. That is one start each on a busy host.

## Output matrices on two cards

`MOENET_HEAD_SPLIT=1` gives each of the last two local cards half of the vocabulary, in this layout and with whole blocks per card. Off by default.

Every score comes from its own matrix row, so scores and choices keep their bits. Each card sends its best token and score. A tie across the border goes to the lower ID, as on one card. With `min_p` each card sends its own short list of candidates, and the host reads a complete row only if a list that matters is too long. `top_k` moves all scores through the host. Grammars see the same rows as before.

With `target_head` the MTP drafter's 2-bit matrix is split too. For each guess the cards exchange the hidden row and ten candidates through page-locked host memory, in order, without a CPU wait. Only the ten best by rough score count, as on one card. A drafter with its own output matrix keeps it whole.

Both cards must use one backend. Remote stages and overlapped prefix checks are refused. No speed has been measured on cards yet.

## Seven-block test

Nano blocks 3–9, calibrated Q8_0 trunk, MXFP4 experts, 4,096 recorded rows. Two Radeon AI PRO R9700s, ROCm 10.1.0, `MOENET_GFX1201=all,joined,beside` with all fusion. Two fresh processes per layout and batch size in alternating order, timed through the final wait of both cards. The host was busy, with a load average of 35–55.

| Rows per batch | One card, ms | Two halves, ms |
|---:|---:|---:|
| 1 | 2.80 / 2.79 | 2.69 / 2.66 |
| 4 | 4.58 / 4.55 | 4.04 / 4.03 |
| 16 | 9.03 / 9.00 | 7.24 / 6.95 |
| 64 | 18.6 / 18.3 | 15.3 / 15.7 |
| 128 | 28.4 / 27.9 | 22.9 / 22.7 |
| 256 | 45.0 / 44.4 | 38.5 / 42.5 |

**For prompts, whole blocks per card are the better use of two cards.** With overlapping batches they come close to half the time of one card, and the split doesn't. `wide`, `ahead` and `many` were not part of this run.

* **Memory:** 5.50 GB per card, against 10.94 GB on one card, plus 0.25 MB of host memory.
* **Repeatability:** all runs of each layout gave identical bytes, at every batch size. After every block both cards held the same residual, expert IDs and weights. Replay and rollback were bit-identical.
* **Difference to one card:** in block 3 the parts differ by 1.6e-7 to 2.9e-7 (median relative error per row). The difference grows through the blocks. After block 9 the residual differs by 6.6e-3 in the median row and 7.4e-2 in the worst. There is no seven-block control with a last-bit input change yet, so it is open how much of this is the model amplifying normal rounding.

## Before any wider use

1. Time it with `wide`, `ahead` and `many`.
2. Test drafting with long documents. The comparisons with 840 short questions, which the [handoff](R9700-HANDOFF.md) requires, and with long documents have passed for `fold`, `halves` and `online,precise` together.
3. Keep the exact layouts selectable.

## Checked so far

On a CPU stand-in for the cards that reports every access outside a buffer, the split passed with 1, 4, 16, 128 and 1,024 rows, with and without rejected MTP guesses up to 128 rows. Overlapped prompts passed there with one split stage.

Run with commit 374bbe1 on two R9700s, which has the same split code except for IQ8R files:

* blocks 3-9 with 1, 4 and 16 rows per batch, two starts each, with and without `fold,halves`: one output
* 1,003 and 4,096 rows with a reset, a rollback in every batch and overlap: the same bytes as without overlap. Both cards held equal residuals after every block
* a reset, a second prompt, save and restore, serial and overlapped: the same bytes as new stages
* whole Nano with MTP through `serve`, 32 chat prompts, with and without overlap: all answers equal those of an earlier version

With the limit raised to 1,024 rows, blocks 3-9 gave the same bytes on two R9700s with 16, 128 and 1,024 rows per batch, and blocks 3-4 with 1,100 rows in batches of 16 and 1,024. With `fold`, `halves` and `online,precise`, blocks 3-9 gave the same bytes with 1, 4, 16, 512 and 1,024 rows per batch. In the whole model, 32 chat prompts with MTP gave the tokens of the earlier version, and documents of 16K and 124K tokens, read 1,024 rows at a time, gave the same 16 answers whether they were kept or read again. Peak memory was 28.2 and 29.0 GiB.

Not run yet in this version:

* two split stages, or a split stage next to whole blocks, on real cards. Both pass on the stand-in
* DFlash2, which is refused
* IQ8R files on real cards. On the CPU stand-in, blocks 3 and 4 of such a file pass: a reset, a second prompt, save and restore, and overlap all give the bytes of new stages. Compared with whole layers, 22 rows differ by a median of 0.06% (worst 0.33%). Changing the last bit of the input moves whole layers by 0.35%

## Checks

* Unit tests cut every Nano tensor and check that each weight goes to exactly one card, in head order.
* `MOENET_HALF_CHECK=1` compares both cards after every block. It waits after each block, so leave it off when timing.
* `MOENET_HALF_TRACE=PATH` (qualification builds) records the mixer output, the expert sum and the feed-forward output of each block, for either layout.
* `cargo test --test exchange_hardware -- --ignored` in `accelerator` checks and times the exchange alone on a reserved pair.
