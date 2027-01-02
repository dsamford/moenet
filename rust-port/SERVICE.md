# Local service

`moenet-gpu serve CONFIG.json` loads the model once and answers requests until it gets SIGTERM or SIGINT. It is in normal builds and needs no other library. It uses the same loop as `generate`, so a greedy or seeded answer has the same tokens as one from a new `generate` process with the same plan.

```json
{
  "plan": {"family":"nano","tile":0,"capacity":65536,"tokens":[],"logits":true,
           "shards":[...],"stages":[...]},
  "draft": {"strategy":"mtp","depth":3,"device":{...},"checkpoint":"/models/mtp.gguf"},
  "listen": "127.0.0.1:8600"
}
```

`plan` and `draft` are those of a [generation request](NATIVE-ROUND.md), with an empty `tokens` list. `remote` can move layers to [other machines](#layers-on-other-machines). The worker prints `serving,ADDRESS` when it is ready.

`"head":[{"stage":1}]` in `plan` puts the output matrix on the card of `stages[1]`. Without it, the last card holds the matrix. If all local cards are Intel, the worker times each card that has room for it, and takes another one only if it is at least 10% faster. The tokens are the same on every card. Other backends may use the setting too, but have not been tested with it.

`extend` in `draft` also guesses from text that repeats. It is on by default for Nano with MTP and off for other drafters and models. `true` or `false` in the request always decides, and `depth` is the number of guesses the drafter makes, 3 if it is not set. If experts are paged from system memory, 2 guesses can be faster than 3: about 5% less time per token on chat and about 10% less on texts that are hard to guess, measured with `extend` on for Nano on one R9700. If the last two tokens and all of the drafter's guesses already stood earlier in the prompt or the answer, the tokens that followed there are added, up to 7 guesses in all. The target checks every guess as before, also when sampling and with a grammar. Batches then vary more in size, which can change the last bits of a result and, at near ties, a greedy answer. The log line `draft_extend,ADDED,RIGHT` counts the added guesses of an answer.

| Setting | Default | Meaning |
| --- | --- | --- |
| `listen` | required | `127.0.0.1:PORT`, `[::1]:PORT` or `unix:/absolute/path` (only its owner can open it) |
| `name` | the family | Model name in answers and in `/v1/models` |
| `origins` | none | Web origins that may use the service from a browser, such as `http://localhost:3000` |
| `queue` | 8 | Requests that may wait behind the running one. Further ones get status 503 |
| `max_output` | the context | Most tokens of one answer |
| `body_mib` | 16 | Largest request. Lists and objects may be 64 deep |
| `timeout_ms` | 30000 | To receive a request, and for a write to a slow client |
| `state_mib` | 1024 | Host memory for conversation states. 0 reads every prompt in full |
| `chats_mib` | a quarter of the free memory, at most 16384 | Host memory for waiting conversations. 0 turns them off |
| `share_beginnings` | true | Whether requests may reuse the beginning of any conversation. false: only of those with the same `Authorization` header |
| `remote` | none | Layers on other machines |
| `pipeline` | 128, or what the worker allows | Most frames of 16 rows on their way to a worker while a prompt is read. 1: one tile at a time |
| `stop_with_stdin` | false | Stop at the end of standard input, for systems without SIGTERM |

## Stopping

Send SIGTERM or SIGINT to the worker itself. It finishes the step the cards are computing, fails the running and waiting requests with status 503, frees the cards and prints `stopped`. Do not use SIGKILL while it computes. That takes the memory away under running kernels, and the driver may have to reset the card.

- **Container:** make the worker the container's own process, `docker run --init IMAGE moenet-gpu serve CONFIG.json`. Docker sends SIGTERM only to that process, and after 10 seconds it kills the rest. Allow more time with `docker stop -t 120 NAME`.
- **Shell wrapper:** start the worker with `exec moenet-gpu serve CONFIG.json`. Without `exec` the shell gets the signal and ends, and the worker is killed with the container.
- **No SIGTERM:** set `stop_with_stdin` and close the worker's standard input.

## Requests

* `POST /v1/chat/completions` with `messages`. The worker applies the model's own template. Message text is never read as a control token. `reasoning_effort` is `low`, `high` (default) or `max`. Thinking comes back as `reasoning_content`.
* `POST /v1/chat/count` with the same body. It checks the complete request using the same chat template, tokenizer and limits. It never enters the GPU queue or warms the conversation cache.
* `POST /v1/completions` with `prompt`, a text or a list of token IDs.
* `GET /v1/models`, and `GET /health`, which has status 503 while the model loads.

Both POST paths accept `max_tokens` (or `max_completion_tokens`), `stop`, `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `top_k`, `min_p` and `seed`. `return_token_ids` adds the IDs of the answer. Without sampling fields the worker uses Mistral's recommendation, temperature 1 with min-p 0.005. Temperature 0 is greedy. `top_p` and `top_k` work on the 32 most likely tokens and cannot be combined with `min_p`. A field that would change the answer and is not supported, such as `tools`, is an error.

An answer can be limited to a [grammar or a JSON schema](GRAMMAR.md) with `grammar`, `json_schema` or `response_format`.

One request runs at a time. If its client closes the connection, the answer ends after the running tile or round.

## Long requests and benchmark telemetry

In `GET /v1/models`, the entry in `data[0]` advertises `moenet_pilot: 1`, `family`, `remote_count`, `context_length`, `max_output`, `body_bytes` and `moenet_session`. The session is a public, random 32-digit hexadecimal label for this service process. It conveys no permission. Pin both `model` and `moenet_session` in each count and completion request to detect a changed service before submitting work. After a restart, a stale session returns HTTP 400.

The count response gives `model`, `moenet_session`, `prompt_tokens`, `max_tokens`, `context_length` and `max_output`. Without a limit in the request, an answer may use the rest of the context, or `max_output` if that is less. `max_tokens` in the count response is that number. Above the service limit or the remaining context, a requested cap is refused with HTTP 400. The entire UTF-8 JSON request must fit `body_bytes`. Count each new turn with its actual history.

For the calibration pilot, an approved full-window plan can use `capacity: 1048576` without `max_output`. The pilot sends no output limit. The plan must fit the participating cards, including the requested draft and attention history. The longest case has 990,932 input tokens with the Nano chat template. `timeout_ms` applies to receipt of the request and individual writes. Allow enough client time for the entire prompt and answer. For example, 256,000 tokens at 10 generated tokens per second take over seven hours before adding prefill and queue time.

For remote sessions, the service adds `moenet.remote_prompt` to the reply or final stream event. The generator returns the same list as `remote_prompt`. Each entry records the half-open block range, attention mode, negotiated formats and row limits. The original `batch_rows`, `coordinator_rows` and `pipeline` describe the local plan. `frame_rows` is 16. `effective_tile_rows` is the smallest of the coordinator width and all worker offers. `window_frames` is the negotiated credit limit. `tile_window_frames` includes space to finish at least one whole named tile. These are ceilings. Use the engine's `remote_rows_on_the_way` log for observed occupancy.

Flash and every INT8 link require `exact` attention. This also applies when only Nano's DFlash2 features use INT8. For a comparison with an exact FP32 control, keep the attention mode fixed on the local model as well. See [Flash qualification](FLASH-LINKS.md).

* Completion responses include `id` and `moenet_session`. The same pair follows the finish reason in the coordinator's `answer` line. If an accepted job fails in the engine, its `answer_failed` line begins with the pair. A rejected request has no answer record.
* `usage.prompt_tokens_details.cached_tokens` reports rows reused. The three fields of `usage.completion_tokens_details` sum to `completion_tokens`. `reasoning_tokens` counts thinking delimiters and thinking text, even at a cutoff. `visible_tokens` counts generated text-bearing IDs outside thinking before stop-text filtering, including tool text. `control_tokens` accounts for the remainder, including EOG and any unused suffix after a stop. These are emitted IDs, so a split UTF-8 character can count more than once.
* Without `max_tokens`, or with `null`, an answer runs until the model ends it or the context is full. Only the operator's `max_output` can end it earlier. `finish_reason` is `stop` for an answer that ended by itself and `length` otherwise. Then `moenet.limited_by` names the limit: `max_tokens`, `max_output` or `context`.
* `timings.prompt_ms` measures time in the engine through the first token, including any state restoration. `timings.predicted_ms` covers the remaining decode. Neither includes HTTP parsing or queue wait. `moenet.batch_rows`, `moenet.coordinator_rows` and `moenet.pipeline` are the loaded engine's prefill policy, as in `generate`. Use worker reports for actual batches and link traffic. For streams, timings appear on the finish chunk and counts on the optional usage chunk.

## Who can reach it

There is no login and no encryption. The worker therefore refuses to listen on other addresses. Loopback alone does not keep out web pages in the user's browser, so a request also needs

* a `Host` header with `127.0.0.1`, `localhost` or `[::1]` and the port,
* no `Origin` header, unless `origins` lists it,
* `Content-Type: application/json` for POST.

Every local user can still connect to a TCP port. Use a Unix socket on a shared machine. Logs contain counts and times, no text and no tokens.

## Layers on other machines

`remote` is a list of ranges in layer order, with the same fields as in a `generate` request: `first`, `end`, `residual_only`, `network`, `feature_format`, `link_format` and `endpoint`. The worker at the other end runs `moenet-gpu prefill` with `"prompt_tokens": 0`, since every answer has another length. Limits: Nano only, a `tile` that is a multiple of 16 up to 1024 or automatic (0), a capacity that is a power of two.

One connection serves any number of answers. If it is lost:

* The running answer ends with status 503 and "a remote machine was lost, try again". A stream that has already started ends with the same message. Nothing is sent twice.
* The local layers stay loaded. The next request opens the links again and tries for 30 seconds, plus the time the worker needs to load.
* A link that was lost between two requests is opened again without an error for the client.

Standard error shows `remote_lost,FIRST,END,REASON` and `remote_back,FIRST,END`. When a link ends, it also shows `remote_total,FIRST,END,FRAMES,ROWS,REWOUND_ROWS,SENT_BYTES,RECEIVED_BYTES`. The bytes don't include TLS. A worker ends with `segment_total,FRAMES,ROWS,GPU_US,PEAK_DEVICE_BYTES`. The time includes copies to and from the card, and the peak is 0 because it isn't measured. `segment_batches,ROWS:COUNT,...` shows how many rows it joined into one computation, and how often.

A worker computes the same tiles as the cards here. The coordinator names each one before its rows, so the result doesn't depend on when they arrive. States and attention rows of remote layers stay on their worker, and a few bytes tell it to keep or restore them. They never travel.

Long prompts run as a pipeline: tiles go out while the replies to earlier ones are still on their way, and cards and workers compute at the same time. A prompt then depends on the slowest link or card, not on the delay. The results equal those of one tile at a time. Standard error shows `remote_pipeline_ms,MS,tiles,N,most_frames_on_the_way,[...]`, with 0 for local cards, and `remote_rows_on_the_way,FIRST,END,most,ROWS,average,ROWS` for each worker. Each new token still makes one round trip per worker.

The worker's owner sets three limits in its admission file:

| Setting | Default | Meaning |
| --- | --- | --- |
| `tile_rows` | the largest power of two up to 512 that fits | Most rows at once, a power of two from 16 to 1024. The service uses smaller tiles if a worker asks for them |
| `states_mib` | 1024 | Host memory for conversation states, at most 64 of them. With less than two states, every prompt is read in full |
| `chats_mib` | a quarter of the free memory, at most 4096 | Host memory for the attention rows of waiting conversations. 0 turns them off for the whole service |

A worker can use several cards of its computer. `stage` is the first one, and `more` lists those that follow, without a gap. Each has its own `device` with its own limit, and every batch passes them in this order, through the computer's memory. They share the connection and the three limits above, and `tile_rows` has to fit on all of them. The `GPU_US` of such a worker is the sum of its cards.

`"attention": "exact"` or `"precise"`, at the top level of the service's configuration, of a `generate` request and of a worker's admission file, names the attention kernels of R9700s. `moenet-gpu probe` lists in `attention` what a card can run. Without the field, a service with all layers on its own R9700s chooses for itself ([KERNEL-SELECTION.md](KERNEL-SELECTION.md)), and one with remote layers runs `exact`. Every worker tells the coordinator at the start which kind it runs, and the coordinator refuses another kind than its own. `precise` needs Nano in Q8_0, whole layers on R9700s at both ends, and links with `"link_format": "float32"`. Setting `online,precise` in `MOENET_GFX1201` on every machine instead is for tests: it also runs over int8 links, which has not been scored. A program that can't run the kind in its file doesn't start, and `MOENET_GFX1201` can't contradict the file.

The worker checks every message against these limits before it computes or allocates anything. A wrong one ends the session. After a lost connection all states are gone, and the next prompt is read in full.

Both programs need the same session version, which `moenet-gpu version` prints. Update the coordinator and all workers together: version 2 and older programs refuse each other before a model loads, or at the first message without the network program.

`moenet-gpu reach` says which layers fit on a card. It reads a question from standard input and only the headers of the model files, and opens no card:

```json
{"family":"nano","shards":["/models/nano.gguf"],"stage":{"first":0,"end":1,"device":{"backend":"hip","index":0,"product":"...","budget_mib":28000}},
 "capacities":[32768,65536],"rows":[512],"rollback":7}
```

For each context, `ends` has one number per routed layer: where the longest range that begins there ends. It is the layer's own number if not even this layer fits. With `"front":true`, the card also holds the blocks before the routed layers, as the coordinator's first card does. With `"tail":true`, it also holds the blocks after them and the output matrix, and the layers in between are on other machines.

## Continued conversations

The worker keeps the newest conversation on the cards and earlier ones in host memory. A prompt that begins with the same tokens continues from the last saved boundary instead of row 0. `usage.prompt_tokens_details.cached_tokens` shows how many rows were not read again.

* Attention rows stay on the cards. Recurrent states and the drafter's state are copied to host memory at up to three tile boundaries of each prompt: before its newest message, before its last rows, and at its end. This is about 30 MiB per state for Nano (calculated), and 20 MiB more with DFlash2. Above `state_mib`, the least recently used state is dropped.
* With more than 256 prompt rows per tile, a tile also ends with a message of the user or of a tool, if it then has at least 256 rows. The next turn of a chat can continue there. The cut follows from the earlier tokens alone, so a full read makes the same cuts. Measured on two Radeon AI PRO R9700s with 512 prompt rows and no drafter: the next turn of a 13,900-token chat starts after 0.14 s, and a full read of it takes 3.0 s. For 150 very short exchanges the shorter tiles make a full read 17% slower (2.14 instead of 1.83 s), for usual chats 1-4%.
* The model's previous answer is read again as part of the new prompt, in the same tiles as in a new process. An answer therefore does not depend on earlier requests.
* When another conversation comes in, the attention rows of the current one are copied to host memory, in blocks of 1,024 rows. Conversations with the same beginning share its blocks. Between requests the worker copies the newest rows ahead, so that a switch has less to do. For Nano this is about 10 MiB per 1,024 rows, and 1.3 MiB more with MTP (calculated). Above `chats_mib`, the least recently used conversation is dropped. At most 64 wait. Measured on two Radeon AI PRO R9700s with conversations of 32,000 and 16,000 tokens that take turns: the first token comes after 0.2 to 1.0 s with 512 prompt rows and no drafter, and after 7.1 s with a full read. Tokens and the last prompt row had the same bits in both cases.
* With layers on other machines, every worker keeps its part of each waiting conversation, and the smallest offer counts for all. Their states share `states_mib` of the worker, so a small value there means fewer conversations. If one layer's experts are split with another machine, only the newest conversation is kept, and switching means a full read.
* **Conversations are private.** They stay in memory, never go to a file, and the kept tokens, rows and states are overwritten with zeros when they are dropped. The text of a request and its answer pass through ordinary memory, which isn't overwritten. Reuse can still be noticed: a fast answer shows that somebody sent the same beginning before. If several people use one service, set `share_beginnings` to false and give each an own `Authorization` header. The service doesn't check this key, it only keeps the conversations apart. Requests without the header share one group.
* After an error, the worker keeps nothing and reads the next prompt in full. After a cancel it finishes the tiles that already run. On local cards it then keeps a state at that row, within `state_mib`, so the same prompt continues there. Another cancel in the same conversation replaces that state. With remote layers, or when experts are paged in layer by layer, a cancelled prompt continues only from a state that was saved before the cancel, and otherwise from the beginning. Two failed answers in a row end the process.
* With DFlash2, a state from an overlapped prompt has no drafter rows. It is used only if 2,048 or more prompt rows follow it.
