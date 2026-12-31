# Run a fine-tune of Nano

Moenet normally runs only the models whose checksums are pinned in the release. This page is for other weights in the same architecture. Both owners decide on each such model themselves, once.

A custom model must have the same architecture, tokenizer, chat template, tensor names, shapes and number formats as one of two pinned models:

| Base | Token embedding |
| --- | --- |
| `mxfp4` | Q8_0 |
| `mxfp4-q8` | BF16 |

The experts are MXFP4 in both. Other number formats, other tokenizers, `iq2` and Mistral 5 Flash are not supported yet.

## Describe it (the maker)

Put these files into one folder:

| File | Contents |
| --- | --- |
| `spine.gguf`, `layer-01.gguf` to `layer-28.gguf` | the trunk, one file per routed layer as in [layer files](layer-files.md) |
| `tail.gguf` | blocks 38 and 39 and the output norm, also contained in the spine |
| `mtp.gguf` | optional. Without it the model uses the MTP draft head of its base |
| `MISTRAL-LICENSE.md` | the unchanged license of the base |

```sh
./moenet model make DIR --name "Recipes 1" \
  --made "Fine-tuned for three epochs on 40,000 public recipes." \
  --calibrated "Q8_0 solved with GPTQ on 600 recipes, experts by quantization-aware training."
```

`--from MODEL.gguf` first splits one complete MXFP4 GGUF into the trunk files. It copies tensors and never converts a number format. The base is detected from the spine.

The files themselves are only read. Don't add or remove hard links to them while a session uses them, because Moenet then treats them as changed.

The command reads every file, checks its structure and looks for scales and values that are not numbers. It then writes `moenet-model.json`, a small text with the names, sizes and SHA-256 of all files and your two statements. The SHA-256 of that text is the identity of the model.

Both statements are only the maker's word. Moenet stores and shows them, but neither Moenet nor another owner can verify them. Weights that were only rounded can be clearly worse than the original, and the files don't show it. Say honestly what was done.

## Approve it (every owner, the maker too)

Get `moenet-model.json` from the maker and compare its SHA-256 over a channel that you trust.

```sh
./moenet model approve moenet-model.json
```

This shows the name, the base, the size and both statements. To agree, type the first 8 characters of the SHA-256. A script can pass the whole one with `--digest`. The approval is stored in the private state directory of this machine, so use the same `--state` as for the server or worker. `model list` shows approvals and `model remove DIGEST` takes one back.

## Use it

Name the digest where a profile name goes, on both sites. The first 8 or more characters are enough.

```sh
./moenet --server --bind IP --profile 04f36a31 --model-dir DIR --backend native
./moenet --worker --profile 04f36a31 --allow-inference
./moenet fetch CODE --model 04f36a31 --model-dir DIR
```

A new worker receives its layers from the coordinator as usual. [`--share-model`](fetch-models.md) and `fetch` work too. Use a separate `--model-dir` for each model.

Reports name the model, its base and its digest. Comparisons between a custom model and its base say so first. References recorded with a pinned model are refused for a custom one.

`run` measures speed and repeatability. It says nothing about whether the answers of a fine-tune are good.

## What protects you

- **Nothing that arrives can approve itself.** A site that is asked for an unknown model refuses it and names the command to run. No file, name or manifest from the other side is installed.
- **Any change makes another model.** Each file is compared with its SHA-256, and the manifest with the whole digest, never with the 8 typed characters. If two approved models begin alike, the short form is refused.
- **The approval keeps the text you read.** A manifest that changes in the folder afterwards has no effect, and a changed approval record is refused.
- **The structure is checked before native code sees a file.** A strict reader checks every count, length and offset of the GGUF header, then compares all metadata, tensor names, shapes and types with the pinned base.
- **The manifest names no paths.** File names are fixed.

An approval still means trust in the maker. The check cannot tell whether a model gives harmful or wrong answers, and it does not replace the license terms that apply to a fine-tune.

`model check DIR` reads all files again and compares them with the manifest. It takes a few minutes.
