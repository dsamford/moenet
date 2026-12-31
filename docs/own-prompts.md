# Your own prompts

`moenet run` normally sends the built-in handover text at a fixed length. It can also send a text or a list of token ids of your own. This needs a coordinator built from this version, including `moenet-decode.exe`. The worker does not have to be upgraded.

> The worker's operator is not shown your text, but this is **not private**. Read [what the other site can learn](#what-the-other-site-can-learn) first.

## Run one

Start the server and the worker [as usual](gpu-quickstart.md#resident-inference), then on the coordinator:

~~~powershell
.\moenet.cmd run CODE --prompt-file question.txt --reasoning low --out q1.json --answer q1.txt
.\moenet.cmd run CODE --prompt-ids conversation.json --out q2.json --answer q2-answer.json
~~~

| Option | Meaning |
|---|---|
| `--prompt-file FILE` | UTF-8 text, sent as one user message in the model's chat format. |
| `--reasoning low\|high\|max` | Reasoning effort for `--prompt-file`. The model's own default is `high`. |
| `--prompt-ids FILE` | Token ids from 0 to 262143: a JSON array, or numbers separated by spaces, commas or line breaks. Used exactly as given. Nothing is added, not even the start token 1. |
| `--output-tokens N` | Upper limit, 2 to 4,096. Generation ends earlier if the model ends its answer. The default is 4,096, or less if a resident session reserved less. |
| `--answer FILE` | Saves the answer. A name ending in `.json` gets `tokens`, `text` and `stop` (`eog` for a natural end, `cap` for the limit). Any other name gets the text alone. |
| `--tokens N` | Reserves a larger session, see below. |

The answer text keeps markers such as `[THINK]` and leaves out the end token. The token list includes the end token.

`--reference`, `--replay-prefix` and `--extended-handover` belong to the built-in text and are refused here. All other options work as usual.

### The text is not changed

Line breaks (also Windows ones), tabs, spaces and a final empty line stay as they are. A name such as `[INST]` or `</s>` inside your text is ordinary text and cannot become a control token. The decoder turns the tokens back into text and refuses the prompt unless every byte matches. A file with a byte order mark, or one that is not UTF-8, is refused. In Windows PowerShell 5, `>` and `Out-File` write UTF-16, so save the file from an editor as UTF-8 without BOM.

The chat format covers one user message. For a system prompt, tools or a conversation, build the ids yourself and use `--prompt-ids`.

## Several prompts in one session

With a `--resident` worker, each `run` can bring another prompt without loading the model again. The state of the previous prompt is cleared, so a conversation has to send its earlier turns again.

A session has one fixed size: 4,096, 8,192, 16,384, 32,768 and so on. By default it is the smallest one that holds the first prompt. Shorter prompts run inside it. A longer one is refused with a message. If longer prompts will follow, reserve room in the first run:

~~~powershell
.\moenet.cmd run CODE --prompt-file short.txt --tokens 32768 --out a.json --answer a.txt
.\moenet.cmd run CODE --prompt-file long.txt --out b.json --answer b.txt
~~~

A larger session needs more memory. The built-in text can run in the same session if `--tokens` names the size of the session.

## What the files contain

- `--out` has the kind `moenet-own-prompt-v1`. It names the length and the SHA-256 of the prompt's token ids (as a JSON array without spaces), timings, draft results and a hash per output token. It has no prompt, no answer and no guesses. There are no checkpoints and no comparison with a reference: `localParity`, `comparison` and `quality` are null.
- The [run report](gpu-telemetry.md) that both sites save names the prompt's length and the session size. It has no hash, because a hash would confirm a guessed prompt.
- On an older worker, its own printout splits prompt and output at the session size, not at the length of your prompt.

## What the other site can learn

The other site computes part of the model for you, so it handles your data in an unencrypted form. TLS protects the connection against third parties only. The operator of a worker can learn:

- **Length and timing.** The size of the session, the position and number of rows of every batch, and so the length of the prompt and of the answer, when each request ran, and how many guesses were accepted.
- **The computed values.** Every token of the prompt and of the answer passes through the worker as a row of numbers. These rows depend directly on the text. Someone with the same model, which every worker has in part, can reconstruct at least parts of the text from them.

moenet does not hide any of this. Send only text that the worker's operator may read.
