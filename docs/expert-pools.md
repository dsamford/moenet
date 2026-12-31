# Expert pools: chosen experts of a block on another card

A Flash worker can keep chosen experts of its routed blocks on a second card in the same machine. The split is fixed: every card loads its experts once, at the start, and no weights travel during a run. The router, the expert numbers and the order of the final sum stay the same. The aim is memory: one Flash expert is 11,698,176 bytes, so 256 of a block's 512 free 2.79 GiB on the owner. Everything here is off by default.

Owner and helper can each be a HIP, CUDA or SYCL worker. Measured so far: an R9700 as the owner, with another R9700 or an Arc Pro B50, B60 or B70 as the helper. Owner and helper exchange rows through pinned host memory. No card reads another card's memory.

## Use

`MOENET_EXPERT_PLACEMENT=FILE` names a list. It has one line per block and helper, with ascending expert numbers.

```
model SHA256
route SHA256
# block backend/pci experts
29 hip/0000:03:00.0 7,19,23
```

* `MOENET_EXPERT_OVERLAP=1` lets a HIP or CUDA owner compute at the same time as its helper. Leave it off for Flash: in a nine-card session with splits between R9700s it made output rounds up to 5% slower and never faster.
* `MOENET_EXPERT_TIMES=1` prints the parts of every exchange. The launcher passes it on to the owner of an approved list only.

### With the launcher

The route decides which card keeps experts of which block on a second card, how many, and on which card. The list only says which ones. `model` is the SHA-256 of the Flash manifest. `route` is the number that the launcher prints for this machine, as `Expert route on SITE SHA256`. It covers the model, the context, the layers of every card, the fixed split and the PCI addresses of this machine's cards, but no free memory or times.

The launcher compares the whole list with the approved split before it starts any worker: one line per entry and nothing else. It passes the owner's lines on in `MOENET_EXPERT_ADMISSION`. The worker compares that with the file and with its own card before it opens any device. The worker then reports the bytes of the experts loaded on the second card, and separately everything the helper card allocated. The first must equal the approved split. The second counts against the card's budget: address tables, work buffers and all. After a change of cards, layers or context the list needs a new `route`, and should be chosen again.

There are two kinds of route.

**The planner's own splits.** One helper per card, the owner's last routed block, a number in steps of 32. See [resident experts](resident-experts.md#native-backend-pairs). A list replaces the highest expert numbers by others.

**`expertPools` in the settings of a route.** You name the split: several blocks per owner, several helpers per block, several owners per helper. The planner then uses exactly this layout, or refuses it if a card lacks memory.

```json
{"context":32768,"expertPools":{"version":1,"modelSha256":"MANIFEST_SHA256","inexact":true,
  "layers":[["windows/Vulkan0",9],["lab/Vulkan0",14],["lab/Vulkan1",13]],
  "moves":[{"site":"lab","from":"lab/Vulkan0","to":"lab/Vulkan1","layer":12,"experts":128,"set":"SET_SHA256"}]}}
```

* `layers` gives every card in the order of the route and its number of routed layers. The figures above only show the format.
* `layer` counts the routed layers from 1. `tools/expert-place.mjs --entries` prints the entries, with the digest `set` of the chosen experts. The expert numbers stay on the machine of the owner.
* `"inexact":true` is needed as soon as a helper is not the same kind of card as the owner (backend, architecture, kernel path). The output is then no longer bit-identical to that of an unsplit block. It says nothing about who made the card.
* Memory is counted per physical card: all experts that it holds for others, 16 MiB of buffers for each partner, and 512 MiB that must stay free on every card that takes part.
* The entries are part of the route's fingerprint. Every machine builds the route again for itself and compares. A machine with an older version is refused, and the split is never replaced by another one.
* Owner and helper can each be a HIP, CUDA or SYCL worker with int8 products. `moenet-segment-native --devices` prints `expertPoolV1` for a card that can take part. A helper needs routed layers of its own in the same route.
* At the first start the launcher prints the `route` number and refuses the list without it. Add it and start again.

### Standalone

Start `moenet-segment-native` yourself with `MOENET_EXPERT_STANDALONE=1`. It ignores `model` and `route` and keeps the lines of the blocks that it loads, so one list can serve every owner of a machine. You are responsible for the memory of every card. The launcher never passes this variable on.

## Choose the experts

Record which experts your prompts use. Set `MOENET_EXPERT_PROFILE` and `MOENET_EXPERT_ROWS=1`. The worker then writes every selection in order to a `.rows` file beside its profile, without the warm-up. The file names the model and the run, and nobody else can read it. It stays on this machine. It says something about the prompts, so treat it like them.

For a route that the launcher approved, give one `--move` for each entry of its split. The tool then takes exactly that many experts, the rarest, and prints a digest of every set:

```sh
node tools/expert-place.mjs SAMPLE.rows --holdout OTHER.rows --cards CARDS.json --blocks 9 \
  --move 9:hip/0000:03:00.0:128 --model SHA256 --route SHA256 --out LIST
```

Without `--move` the tool chooses blocks, helpers and numbers itself, for standalone workers or to prepare a route:

```sh
node tools/expert-place.mjs SAMPLE.rows --holdout OTHER.rows --cards CARDS.json --blocks 29,30 --out LIST
```

`--holdout` judges the choice by another run of the same model. The tool refuses the same run twice, samples of different models, and samples with gaps or without their end. `--phase` limits everything to prompts (`prefill`) or answers (`verify`).

`CARDS.json` holds the memory each card has for experts of these blocks. `card` selects a built-in measured cost. `cost` replaces it with your own.

```json
{"expertBytes":11698176,"owner":{"freeBytes":8984199168,"speed":500},
 "cards":[{"where":"hip/0000:03:00.0","card":"R9700","level":"box","freeBytes":2994733056,"speed":500,"exchangeMs":0.1}]}
```

| Goal | Rule |
| --- | --- |
| `cheap` (default) | No split if the owner has room. Whole blocks come first: while a helper has room for one, the tool says so and stops, unless you add `--split-anyway`. For the rest exactly as many as are lacking, the rarest experts of as few blocks as possible. From one block a helper takes at most as many as cost 0.1 ms per batch by its measured figures (`--limit-ms`). By the table below that is 448 on an R9700, 413 on a B70, 280 on a B60 and 164 on a B50. |
| `near` | The rarest experts go to the slowest card, except those often used with frequent ones. The rest stays as near as possible. |
| `balance` | Experts that are used together go to different cards. |

For every goal the tool prints the extra time by the measured table. It names blocks for which nobody measured that many experts.

## Measured

Extra time of one real Flash block on an R9700 for a batch of 4 rows after a pause of 40 ms, against no split. The rarest experts are on the second card, `MOENET_EXPERT_OVERLAP=1`. Mean and 95% interval over separate starts.

| Second card | Starts | 64 experts there | 256 there | 448 there |
| --- | ---: | ---: | ---: | ---: |
| R9700 | 16 | +0.008 ± 0.018 ms | -0.016 ± 0.016 | -0.076 ± 0.021 |
| Arc Pro B70 | 6 | +0.014 ± 0.029 ms | -0.010 ± 0.036 | +0.122 ± 0.026 |
| Arc Pro B60 | 6 | +0.038 ± 0.021 ms | +0.058 ± 0.041 | +0.391 ± 0.029 |
| Arc Pro B50 | 6 | +0.063 ± 0.054 ms | +0.134 ± 0.040 | +0.748 ± 0.034 |

The block takes 1.65 to 1.74 ms without a split. The tool counts gains as 0. In the test text the 256 rarest experts took about 7% of the jobs. A text that uses them more costs more, above all on the slower cards. Prompts were not measured: there a helper also computes layers of its own.

## Output

* **Same kind of card** (tested with R9700s): bit-identical to no split in every test, with up to 448 of 512 experts on the second card, four split blocks in one worker, two owners sharing one helper, and two cards that are owner and helper for each other.
* **Another kind of card** (tested: an R9700 with Arc helpers, an Arc B70 with R9700 and Arc B50 helpers): not bit-identical, and the worker says so when it starts. Repeated runs give the same output. Most rows were equal to no split. Largest relative difference of an output row in the tests: 8.4e-4. The quality of whole answers has not been tested.
* CUDA cards use the same interface, but lists have not run on one.

## Not supported

`expertPools` for Nano, splits chosen by the planner itself beyond one pair of cards, helpers without layers of their own, helpers in another machine, and replicas of busy experts.
