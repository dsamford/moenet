# Expert pools: chosen experts of a block on another card

A Flash worker can keep chosen experts of its routed blocks on a second card in the same machine. The split is fixed: every card loads its experts once, at the start, and no weights travel during a run. The router, the expert numbers and the order of the final sum stay the same. The aim is memory: one Flash expert is 11,698,176 bytes, so 256 of a block's 512 free 2.79 GiB on the owner. Everything here is off by default.

An R9700 (HIP) owns the block. A helper is another R9700 or an Arc Pro B50, B60 or B70 (SYCL). Owner and helper exchange rows through pinned host memory. No card reads another card's memory.

## Use

`MOENET_EXPERT_PLACEMENT=FILE` names a list. It has one line per block and helper, with ascending expert numbers.

```
model SHA256
route SHA256
# block backend/pci experts
29 hip/0000:03:00.0 7,19,23
```

* Set `MOENET_EXPERT_OVERLAP=1` as well. Owner and helper then compute at the same time.
* `MOENET_EXPERT_TIMES=1` prints the parts of every exchange. The launcher passes it on to the owner of an approved list only.

### With the launcher

The route decides which card keeps experts of which block on a second card, how many, and on which card. The list only says which ones. `model` is the SHA-256 of the Flash manifest. `route` is the number that the launcher prints for this machine, as `Expert route on SITE SHA256`. It covers the model, the context, the layers of every card, the fixed split and the PCI addresses of this machine's cards, but no free memory or times.

The launcher compares the whole list with the approved split before it starts any worker: one line per entry and nothing else. It passes the owner's line on in `MOENET_EXPERT_ADMISSION`. The worker compares that with the file and with its own card before it opens any device. The worker then reports the bytes of the experts loaded on the second card, and separately everything the helper card allocated. The first must equal the approved split. The second counts against the card's budget: address tables, work buffers and all. After a change of cards, layers or context the list needs a new `route`, and should be chosen again.

A route can split a block only between two HIP cards of the same architecture, to one helper per card, and only from the owner's last routed block. **Arc helpers, several helpers and several split blocks per owner therefore work standalone only.**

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
| `cheap` (default) | No split if the owner has room. Whole blocks come first: while a helper has room for one, the tool says so and stops, unless you add `--split-anyway`. For the rest exactly as many as are lacking, the rarest experts of as few blocks as possible. An R9700 or B70 takes up to 256 experts of a block, a B60 or B50 up to 128. |
| `near` | The rarest experts go to the slowest card, except those often used with frequent ones. The rest stays as near as possible. |
| `balance` | Experts that are used together go to different cards. |

For every goal the tool prints the extra time by the measured table. It names blocks for which nobody measured that many experts.

## Measured

Extra time of one real Flash block on an R9700 for a batch of 4 rows after a pause of 40 ms, against no split. The rarest experts are on the second card, overlap on. Mean and 95% interval over separate starts.

| Second card | Starts | 64 experts there | 256 there | 448 there |
| --- | ---: | ---: | ---: | ---: |
| R9700 | 16 | +0.008 ± 0.018 ms | -0.016 ± 0.016 | -0.076 ± 0.021 |
| Arc Pro B70 | 6 | +0.014 ± 0.029 ms | -0.010 ± 0.036 | +0.122 ± 0.026 |
| Arc Pro B60 | 6 | +0.038 ± 0.021 ms | +0.058 ± 0.041 | +0.391 ± 0.029 |
| Arc Pro B50 | 6 | +0.063 ± 0.054 ms | +0.134 ± 0.040 | +0.748 ± 0.034 |

The block takes 1.65 to 1.74 ms without a split. The tool counts gains as 0. In the test text the 256 rarest experts took about 7% of the jobs. A text that uses them more costs more, above all on the slower cards. Prompts were not measured: there a helper also computes layers of its own.

## Output

* **R9700 helper:** bit-identical to no split in every test, with up to 448 of 512 experts on the second card, four split blocks in one worker and two owners sharing one helper.
* **Arc helper:** not bit-identical, and the worker says so when it starts. Largest relative difference of an output row in the tests: 8.4e-4. The quality of whole answers has not been tested.

## Not supported

Arc helpers, several helpers or several split blocks through the launcher, owners other than HIP, NVIDIA helpers, helpers in another machine, and replicas of busy experts.
