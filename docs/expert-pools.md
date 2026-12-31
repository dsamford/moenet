# Expert pools: chosen experts of a block on another card

A Flash worker can leave chosen experts of its routed blocks to other cards in the same machine. The router, the expert numbers and the order of the final sum stay the same. The aim is memory: one Flash expert is 11,698,176 bytes, so 256 of a block's 512 free 2.79 GiB on the owner. Everything here is off by default.

An R9700 (HIP) owns the block. A helper is another R9700 or an Arc Pro B50, B60 or B70 (SYCL). Owner and helper exchange rows through pinned host memory. No card reads another card's memory.

## Use

`MOENET_EXPERT_PLACEMENT=FILE` names a list. One line per block and helper, with ascending expert numbers. A list can serve every owner of a machine: each keeps the lines of the blocks it loaded.

```
# block backend/pci experts
29 hip/0000:03:00.0 7,19,23
```

* Set `MOENET_EXPERT_OVERLAP=1` as well. Owner and helper then compute at the same time.
* The Flash launcher passes the list to its HIP workers. The approved plan still fixes how many bytes an owner moves and to which card. A worker that reports anything else is refused.
* `MOENET_EXPERT_TIMES=1` prints the parts of every exchange.

## Choose the experts

Record which experts your prompts use. Set `MOENET_EXPERT_PROFILE` and `MOENET_EXPERT_ROWS=1`. The worker then writes every selection in order to a `.rows` file beside its profile. The file stays on this machine. It says something about the prompts, so treat it like them.

```sh
node tools/expert-place.mjs SAMPLE.rows --cards CARDS.json --holdout OTHER.rows --blocks 29,30 --out LIST
```

`CARDS.json` holds the memory each card has for experts of these blocks. `card` selects a built-in measured cost. `cost` replaces it with your own.

```json
{"expertBytes":11698176,"owner":{"freeBytes":8984199168,"speed":500},
 "cards":[{"where":"hip/0000:03:00.0","card":"R9700","level":"box","freeBytes":2994733056,"speed":500,"exchangeMs":0.1}]}
```

| Goal | Rule |
| --- | --- |
| `cheap` (default) | Whole blocks first: the tool says so while a helper has room for one. For the rest the rarest experts of as few blocks as possible. An R9700 or B70 takes up to 256 experts of a block, a B60 or B50 up to 128. |
| `near` | The rarest experts go to the slowest card, except those often used with frequent ones. The rest stays as near as possible. |
| `balance` | Experts that are used together go to different cards. |

For every goal the tool prints the extra time by the measured table. It names blocks for which nobody measured that many experts.

## Measured

Extra time of one real Flash block on an R9700 for a batch of 4 rows after a pause of 40 ms, against no split. The rarest experts moved, overlap on. Mean and 95% interval over separate starts.

| Helper | Starts | 64 moved | 256 moved | 448 moved |
| --- | ---: | ---: | ---: | ---: |
| R9700 | 16 | +0.008 ± 0.018 ms | -0.016 ± 0.016 | -0.076 ± 0.021 |
| Arc Pro B70 | 6 | +0.014 ± 0.029 ms | -0.010 ± 0.036 | +0.122 ± 0.026 |
| Arc Pro B60 | 6 | +0.038 ± 0.021 ms | +0.058 ± 0.041 | +0.391 ± 0.029 |
| Arc Pro B50 | 6 | +0.063 ± 0.054 ms | +0.134 ± 0.040 | +0.748 ± 0.034 |

The block takes 1.65 to 1.74 ms without a split. The tool counts gains as 0. In the test text the 256 rarest experts took about 7% of the jobs. A text that uses them more costs more, above all on the slower cards. Prompts were not measured: there a helper also computes layers of its own.

## Output

* **R9700 helper:** bit-identical to no split in every test, with up to 448 of 512 experts moved, four split blocks in one worker and two owners sharing one helper.
* **Arc helper:** not bit-identical, and the worker says so when it starts. Largest relative difference of an output row in the tests: 8.4e-4. The quality of whole answers has not been tested.

## Not supported

Owners other than HIP, NVIDIA helpers, helpers in another machine, and replicas of busy experts.
