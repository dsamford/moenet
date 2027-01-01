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
| `remote` | none | Layers on other machines |
| `stop_with_stdin` | false | Stop at the end of standard input, for systems without SIGTERM |

## Requests

* `POST /v1/chat/completions` with `messages`. The worker applies the model's own template. Message text is never read as a control token. `reasoning_effort` is `low`, `high` (default) or `max`. Thinking comes back as `reasoning_content`.
* `POST /v1/completions` with `prompt`, a text or a list of token IDs.
* `GET /v1/models`, and `GET /health`, which has status 503 while the model loads.

Both POST paths accept `max_tokens`, `stop`, `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `top_k`, `min_p` and `seed`. `return_token_ids` adds the IDs of the answer. Without sampling fields the worker uses Mistral's recommendation, temperature 1 with min-p 0.005. Temperature 0 is greedy. `top_p` and `top_k` work on the 32 most likely tokens and cannot be combined with `min_p`. A field that would change the answer and is not supported, such as `tools`, is an error.

An answer can be limited to a [grammar or a JSON schema](GRAMMAR.md) with `grammar`, `json_schema` or `response_format`.

One request runs at a time. If its client closes the connection, the answer ends after the running tile or round.

## Who can reach it

There is no login and no encryption. The worker therefore refuses to listen on other addresses. Loopback alone does not keep out web pages in the user's browser, so a request also needs

* a `Host` header with `127.0.0.1`, `localhost` or `[::1]` and the port,
* no `Origin` header, unless `origins` lists it,
* `Content-Type: application/json` for POST.

Every local user can still connect to a TCP port. Use a Unix socket on a shared machine. Logs contain counts and times, no text and no tokens.

## Layers on other machines

`remote` is a list of ranges in layer order, with the same fields as in a `generate` request: `first`, `end`, `residual_only`, `network`, `feature_format`, `link_format` and `endpoint`. The worker at the other end runs `moenet-gpu prefill` with `"prompt_tokens": 0`, since every answer has another length. Limits: Nano only, a `tile` of 16, a capacity that is a power of two.

One connection serves any number of answers. If it is lost:

* The running answer ends with status 503 and "a remote machine was lost, try again". A stream that has already started ends with the same message. Nothing is sent twice.
* The local layers stay loaded. The next request opens the links again and tries for 30 seconds, plus the time the worker needs to load.
* A link that was lost between two requests is opened again without an error for the client.

Standard error shows `remote_lost,FIRST,END,REASON` and `remote_back,FIRST,END`.

The state of remote layers can't be saved yet. With `remote`, every prompt is read in full.

## Continued conversations

The worker keeps the state of the newest conversation. A prompt that begins with the same tokens continues from the last saved boundary instead of row 0. `usage.prompt_tokens_details.cached_tokens` shows how many rows were not read again.

* Attention rows stay on the cards. Recurrent states and the drafter's state are copied to host memory at up to three tile boundaries of each prompt: before its newest message, before its last rows, and at its end. This is about 30 MiB per state for Nano (calculated), and 20 MiB more with DFlash2. Above `state_mib`, the least recently used state is dropped.
* With more than 256 prompt rows per tile, a tile also ends with a message of the user or of a tool, if it then has at least 256 rows. The next turn of a chat can continue there. The cut follows from the earlier tokens alone, so a full read makes the same cuts. Measured on two Radeon AI PRO R9700s with 512 prompt rows and no drafter: the next turn of a 13,900-token chat starts after 0.14 s, and a full read of it takes 3.0 s. For 150 very short exchanges the shorter tiles make a full read 17% slower (2.14 instead of 1.83 s), for usual chats 1-4%.
* The model's previous answer is read again as part of the new prompt, in the same tiles as in a new process. An answer therefore does not depend on earlier requests.
* **Only one conversation is kept.** Switching to another one overwrites its attention rows, and the first one is then read in full: 7.0 s for 32,400 tokens on two Radeon AI PRO R9700s with 1,024 prompt rows, against 0.35 s for 656 new tokens on top of a kept state (medians of 3). A client that alternates between two conversations pays this each time.
* After an error, the worker keeps nothing and reads the next prompt in full. After a cancel it keeps only finished tiles. Two failed answers in a row end the process.
* With DFlash2, a state from an overlapped prompt has no drafter rows. It is used only if 2,048 or more prompt rows follow it.
