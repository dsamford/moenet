# Per-layer expert files

One 4-bit file per routed layer, plus an index that gives every expert its own byte range. A machine downloads only the experts it runs, checks each one, and repacks it for its card in memory.

[Store](../runtime/expert-store.mjs) · [Converters](../runtime/expert-convert.mjs) · [Command](../tools/expert-layers.mjs) · [Tests](../test/expert-layers.test.mjs)

**Status.** The files, the reader and the reference converters work. No worker consumes them yet: the current llama.cpp segment workers load GGUF shards ([split.mjs](../runtime/wan/split.mjs)), and nothing in the runtime calls this store.

## Files

~~~text
index.json                       what is where, with SHA-256 for every expert
MISTRAL-LICENSE.md               required in every copy
layer-05.mxfp4.safetensors       512 experts, 1.6 GiB
...                              28 files, named by checkpoint layer number
~~~

Each layer file is ordinary safetensors, with the tensor names of the original checkpoint (`layers.5.experts.0.w1.weight`), so standard tools open it. Safetensors has no alignment rule and forbids gaps between tensors, but two facts make 4 KiB alignment possible:

- the JSON header may end in spaces, so it is padded until the data starts on a 4 KiB boundary;
- each of the four tensors of an expert is already a multiple of 4 KiB.

GGUF was the alternative. It stores all experts of a layer as one tensor per projection, so a single expert would need several reads and could not carry its own name.

| Offset in expert | Length | Tensor | Shape | Content |
|---:|---:|---|---|---|
| 0 | 1,572,864 | `w1.weight` | 4096 × 384 | E2M1 codes, 768 inputs per row |
| 1,572,864 | 98,304 | `w1.weight_scale` | 4096 × 24 | one E8M0 byte per 32 values |
| 1,671,168 | 1,572,864 | `w2.weight` | 768 × 2048 | E2M1 codes, 4,096 inputs per row |
| 3,244,032 | 98,304 | `w2.weight_scale` | 768 × 128 | one E8M0 byte per 32 values |

One expert is 3,342,336 bytes, exactly 816 pages. There is no `w3`. The first value of a pair is in the low nibble. A code has a sign in bit 3 and the magnitude 0, 0.5, 1, 1.5, 2, 3, 4 or 6 in bits 0–2. The value is code × 2^(scale − 127).

The checkpoint and moenet number layers differently. Checkpoint layer 5 is GGUF block 3, for example. Both numbers are in the index (`layer`, `block`).

The separate prediction head has another 512 experts (`mtp_layers.0`). They are not included, because the head runs on the coordinator.

## Index

~~~json
{"kind":"moenet-expert-index","version":1,
 "model":{"checkpoint":"...","revision":"...","experts":512,"topK":10,"shards":{"<source file>":"<sha256>"}},
 "license":"MISTRAL-LICENSE.md","licenseSha256":"...",
 "formats":{"mxfp4":{"container":"safetensors","alignment":4096,"expertBytes":3342336,"tensors":[...],"encoding":{...}}},
 "files":[{"layer":5,"block":3,"format":"mxfp4","file":"layer-05.mxfp4.safetensors","bytes":0,"sha256":"...",
   "header":{"bytes":0,"sha256":"..."},
   "experts":[{"id":0,"offset":0,"length":3342336,"sha256":"...",
     "exact":{"w1":["mxfp4","int8"],"w2":["mxfp4","int8","nvfp4"]}}]}],
 "repacks":{"int8":"...","nvfp4":"..."},"calibrations":{}}
~~~

`offset` counts from the start of the file. The tensor layout is stated once per format, because it is the same for every expert.

**Exact or calibrated, nothing else.** `exact` lists, for each matrix, every format that holds the source values unchanged. `split` finds this by converting the matrix, so a planner knows the memory each expert needs before downloading it. A stored matrix is accepted only if

- the file's own format is in its `exact` list; or
- the expert entry has `"calibration":{"w1":"<key>"}` (or `w2`), and `calibrations["<key>"]` gives `method`, `data`, `dataSha256` and `sourceIndexSha256` (the index it was calibrated from). More fields may be added.

The reader refuses the whole index otherwise, also for formats it does not know. Today `calibrations` is empty: every stored matrix is a byte copy of the source.

**Adding a format.** Add a key to `formats` and one more `files` entry per layer. Version 1 readers skip formats and fields they do not know. A format may list only some experts, for example only those it holds exactly. If a future tensor is not a multiple of 4 KiB, fill the gap with a named U8 padding tensor. Change `version` only when the meaning of an existing field changes; old readers then stop.

**What a reader checks.** Every expert is hashed before use. The safetensors header is hashed too, and must name each expert at the offset the index gives, so an index that points at the wrong expert is refused even if its checksums are consistent. The index itself is only as trustworthy as its source: get its SHA-256 over a trusted channel and pass it as `--pin`.

## Commands

~~~bash
# Checkpoint -> layer files. Checks the source shards first. Safe to repeat: existing files are compared, never replaced.
node tools/expert-layers.mjs split --model CKPT --sums SHA256SUMS.txt --out DIR --license LICENSE.md \
  --checkpoint NAME --revision REV [--layers 5,32] [--workers 4]

# Verify the license and full layer files. Add --model to compare every expert with the checkpoint.
node tools/expert-layers.mjs verify --dir DIR [--model CKPT] [--pin SHA256]

# Download experts 0-99 and 200 of layer 5 and all of layer 7, from a directory or an HTTP server with range support.
node tools/expert-layers.mjs fetch --from https://host/path/ --dir DEST --select "5:0-99,200 7" --pin SHA256

# Measure which matrices convert exactly; --decode also compares every converted value with the source.
node tools/expert-layers.mjs scan --dir DIR [--pin SHA256] [--layers 5] [--decode] [--out rows.json]
~~~

`--select-file` takes the same choice as JSON: `{"5":[0,1,2],"7":"all"}`.

`fetch` stores each expert as `experts/<sha256>.mxfp4`. A partial download keeps the suffix `.partial` and continues from its last byte on the next run. You can use this local directory as `--from` to copy the experts it holds. HTTP sources and `verify` require the original layer files. To recheck a partial cache, repeat `fetch` with the same selection and pin. Already cached experts are checked against the index without downloading them again.

~~~js
import {openExperts} from '../runtime/expert-store.mjs';
import {convertExpert} from '../runtime/expert-convert.mjs';
const store=await openExperts(dirOrUrl,{pin});
const expert=convertExpert(await store.load(5,17),'int8',{fallback:'mxfp4'});
~~~

## Conversion on load

Weights are never changed without calibration, so conversion only repacks. A matrix that does not fit the target exactly raises `InexactError`. No option rounds, and none flushes tiny values to zero. Int8 has no negative zero, so −0 becomes 0; every number stays equal.

**Keep an inexact matrix in MXFP4.** `fallback:'mxfp4'` returns it unchanged and its `format` says so, so check `format` on each matrix. The alternative is a calibrated conversion made ahead of time and stored as its own format with its provenance.

| Target | Layout | Exact when |
|---|---|---|
| `int8` | codes −127…127, one power-of-two float32 step per row, value = code × step | peak magnitude divided by the largest common power-of-two step in each nonzero row ≤ 127 |
| `nvfp4` | same code packing, one E4M3 byte per 16 values, one float32 per matrix, value = code × scale × tensorScale | the required power-of-two scales span at most 2^17 |

The NVFP4 test allows for moving codes and scale together (1 × 2 = 2 × 1). It searches power-of-two scales only. Before connecting a kernel, check that it takes the low nibble first and multiplies by the tensor scale. Some tools store its inverse. Both converters reject inputs that would decode to a nonfinite float32 value.

The converters are references for correctness, not for speed.

### Measured on all 28 × 512 experts

The contributor reported these results on `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`, revision `10de1c68`, comparing every decoded value with the source. Run `scan --decode` on the intended checkpoint before using the counts for capacity planning.

| Matrices held exactly | `w1` of 14,336 | `w2` of 14,336 | All 28,672 |
|---|---:|---:|---:|
| int8, one step per row | 14,336 | 11,450 | 25,786 |
| NVFP4, one scale per matrix | 7,402 | 14,335 | 21,737 |
| At least one of the two | 14,336 | 14,335 | 28,671 |

An expert whose two matrices are both exact: int8 11,450, NVFP4 7,402. The one matrix that fits neither is layer 5, expert 74, `w2`.

**Why int8 fails.** In 6,571 `w2` rows, about 0.06% of all `w2` rows, the largest common power-of-two step requires a code above 127 in magnitude. The original scan estimated up to 0.74% relative Frobenius error if rounded. Recheck that estimate with the current scanner, which includes failures even when the ratio of largest to smallest nonzero magnitude is below 127.

**Why NVFP4 fails.** Some `w1` rows are almost zero, down to about 2^-60 of the largest scale in the matrix, and NVFP4 cannot span that with one tensor scale. No `w1` in layers 5–14 fits. Rounding would have changed a matrix by at most 9.4 × 10^-7 (same measure), but would have set 525 million tiny values to zero. That counts as changing weights without calibration, so it is refused.

**Possible extension, not built.** With one tensor scale per row, 6,934 of the 6,935 failed matrices would be exact. A worker could do that by multiplying each output row by a power of two after the NVFP4 product.

## License

Provide the license distributed with the checkpoint to `split --license`. Both `split` and `fetch` copy it as `MISTRAL-LICENSE.md`. Check that file and any additional checkpoint terms before using or distributing weights. The SHA-256 check confirms that the license matches the pinned index. It cannot establish that a particular license applies to a checkpoint.
