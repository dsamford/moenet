# moenet-net

Joins computers for the Rust engine. The coordinator has one open port. Workers connect to it, so they need none. The owner of the coordinator approves every worker.

**Fit for the internet on Linux, for a small group of machines that you know.** That is the result of a second AI agent, which reviewed the state of commit `f788679` in four rounds, with attacks. Its last round found no way in, but three faults: a worker whose certificate ended during a connection could still get work, and two ways in which a lost worker stopped a session for good. It has checked the fixes for these since then. It also attacked the [upgrade of older enrolments](#from-the-older-moenet-program): no stranger got in, but somebody who was revoked could come back with an old approval. It has checked the fix. One case was left, two old approvals of the same person, and that is fixed and tested since then. `serve --upgrade no` switches that off.

What nobody has done yet: a human cryptographer hasn't looked at it, it has never run on a real Windows, and no session has crossed the internet. It has carried real sessions of the whole Nano model between two Radeon AI PRO R9700 cards in one computer, over loopback, with the same tokens as a local run with 32-bit links. That worked with a simulated delay of 42 ms too.

The review's conditions:

- Open enrolment only while you expect somebody.
- Compare the pin and the worker's code over a channel that you trust.
- Revoke a lost or stolen machine at once, and again after you restore the coordinator's folder from a backup.
- Look at `list` for who is a member and who is connected. The log alone isn't enough.
- The coordinator needs the real source addresses and a correct clock.
- A firewall that lets in only the homes you know is recommended.

The cryptography comes from [`moenet-tls`](../tls/README.md).

## Use

On the coordinator:

```
moenet-net serve --state DIR --listen 0.0.0.0:18442
```

It prints its pin, the SHA-256 value of its public key. Give that and the address to the worker's owner over a channel you trust. Nobody can ask to join until you open enrolment, for 10 minutes or up to 60:

```
moenet-net enrol --state DIR --minutes 10
```

`--minutes 0` closes it and refuses the requests that still wait. Otherwise they may wait for five minutes more. Enrolled workers don't need it. On the worker:

```
moenet-net join --state DIR --server HOST:18442 --pin SHA256 --name NAME --devices gpu0
```

It shows a code of 32 digits. The coordinator's owner compares it with the worker's owner and approves it within five minutes:

```
moenet-net list    --state DIR
moenet-net approve --state DIR --worker CODE
```

Then the worker waits for sessions. Its owner names the engine worker and its plan with their SHA-256 values. The coordinator can't choose either.

```
moenet-net work --state DIR --exe FILE --exe-sha256 SHA256 --plan FILE --plan-sha256 SHA256
```

The engine starts `moenet-net LINK.json` for a remote part, and uses its standard input and output like those of [`moenet-transport`](../transport/README.md):

```json
{"direction":"dial","protocol":"moenet-prefill/2","plan_sha256":"...","peer_sha256":"...",
 "state":"DIR","worker":"CODE","timeout_ms":60000}
```

### From the older moenet program

Workers that joined the Node program don't have to join again. Both sides use the folder that they used before:

1. The coordinator's owner ends the older program, and starts `moenet-net serve` with the same `--state`, address and port. It says how many workers can move.
2. Each worker's owner starts `moenet-net work` with the same `--state` as before. Usually nobody has to approve anything, and there is no pin to copy.

Each worker gets new keys and a new code. `list` shows where it came from, with its old code and the day. The older files are only read, so the older program still works with them. Both can't run on one port at the same time.

- This works until the old certificates end, 30 days after the older enrolment. Later, use `join`.
- **It works once per worker.** If another computer already used the old key, the worker stops and says so, and so does the coordinator's log. If you didn't reinstall that worker, somebody has a copy of its old key. Revoke the new code, and let the worker join again in a new folder.
- **Who was revoked or denied here doesn't come back with an old approval.** The program can't know which older approvals belong to the same person. So after the first `revoke` or `deny`, no older worker moves without your yes: `list` shows them under `older`, and `approve --worker OLD-CODE` lets one in. The same holds for an older worker with the name of one that joined here. `approve` counts until you revoke or deny somebody, or restart the program.
- `revoke --worker OLD-CODE` shuts out an older worker that hasn't moved yet, for good. This is saved in the new folder. `revoke` and `deny` list who could still come that way.
- A worker that was revoked in the older program can't move. If you revoke it there later, that counts here too, at its next login, before its next session and within a minute while it is connected. Revoking it here doesn't change the older files.
- If you have no older workers left, start with `--upgrade no`.

`peer_sha256` is the worker's `fingerprint` in `list`. Further commands are `deny`, `revoke`, `stop` and `why`, which says how a worker's last session ended. Revoking ends a running session at once, and the engine worker still finishes its current batch.

## Live plans

Instead of one fixed plan, a worker's owner can set limits, and the coordinator divides the layers.

**On the worker,** `moenet-net work --state DIR --offer OFFER.json`:

```json
{"engine":{"file":"/opt/moenet/moenet-gpu","sha256":"..."},
 "model":{"file":"/models/nano.gguf","sha256":"..."},
 "device":{"backend":"hip","index":0,"product":"...","pci":"0000:03:00.0","budget_mib":28000},
 "capacity":65536,"available_mib":8192,"layer_ms":{"prompt":0.8,"answer":0.6}}
```

This command lists the cards of this computer and writes such a file for all of them, on Linux, Windows and Mac. It never changes an existing file:

```sh
moenet-net cards --engine /opt/moenet/moenet-gpu                       # only the list
moenet-net cards --engine /opt/moenet/moenet-gpu --model /models/nano.gguf --write OFFER.json
```

The suggested `budget_mib` is the memory that is free now, minus 2 GiB. **Every session uses all cards in the file, so delete those that you want to keep for yourself.** Left out are cards with less than 4 GiB to offer, and those whose driver tells no address or free memory. By hand, take `product` and `pci` from `moenet-gpu probe BACKEND INDEX`. `device` can also be a list of up to 16 cards in this computer, each with its own limit. Older programs refuse an offer with more than 8. Then every session uses all of them, one after the other in the order of the list. `capacity` is the largest context that this worker accepts. `layer_ms` is optional: the time of one layer per 16 prompt rows, measured with large batches, and for a short batch of an answer. A device can have its own `layer_ms`. Without it, the program [measures the card](#how-fast-a-card-is). `paths` in `device` is optional too and lists the kernels that a coordinator may ask for, `["auto"]` if it is missing. Only what all cards of the list allow counts. Three more limits are optional and go to the engine, see [SERVICE.md](../SERVICE.md): `tile_rows` (512 here), `states_mib` and `chats_mib`. **Host memory:** these limits add up. A coordinator can make this worker use `available_mib` for waiting batches, plus `states_mib` for the states of its conversations (1,024 if it isn't set), plus `chats_mib` for the waiting ones (a quarter of the free memory if it isn't set, at most 4,096). In this example that is up to 8 + 1 + 4 GiB, and `work` prints it as `moenet_host_memory`. With `"chats_mib":0`, this worker keeps no waiting chats, and then no machine of the session does. The coordinator learns the product names, the usable memory of each card, the context, these times, which layers fit, and the SHA-256 values. It never learns paths or the PCI address.

**Helper cards (optional, off unless the owner names them).** A card that is too small for whole layers can hold some experts of another card's layers. It frees memory there and doesn't make answers faster. In the offer, such a card stands in `helpers` of the card that it helps, with the experts for each model block:

```json
"helpers":[{"backend":"hip","index":1,"product":"...","pci":"0000:04:00.0","budget_mib":12000,
            "blocks":{"13":[40,41,42],"14":[7,9]}}]
```

Every expert has one place, and the card itself keeps at least one of each block. Which ones are used least often is for the owner to measure. All cards together are at most 16. Helpers use the kernels of the card that they help, and are tested like it before their first use. If a session gives one of these blocks to another machine, its experts aren't loaded here, and a helper without any stays unused. The coordinator learns how many helpers each card has, and nothing else about them. `session` takes the engine's own `helpers` in the stages of `serve.plan` in the same way. It has only run on stand-ins for the cards so far.

**A Mac** has one GPU, without a PCI address: write `"backend":"metal","index":0,"pci":"metal:0"`. Its GPU shares the memory with macOS, so `available_mib`, `states_mib` and `chats_mib` come off what the GPU may use, and macOS keeps 1/16 of the memory, at least 4 GiB. More in [the guide for Macs](../package/macos.md).

**On the coordinator,** with `serve` running, `moenet-net session --state DIR --plan SESSION.json`:

```json
{"engine":{"file":"/opt/moenet/moenet-gpu","sha256":"..."},
 "serve":{"plan":{"family":"nano","capacity":65536,"stages":[...]},"listen":"127.0.0.1:8600"},
 "layer_ms":{"prompt":0.8,"answer":0.6},"timeout_ms":300000,
 "required":["CODE"]}
```

`layer_ms` is optional here too, except for Flash, whose cards are [never measured](#how-fast-a-card-is). If it is there, it counts for this computer's cards and for every worker without a number. Without it, this computer's cards are measured, and a worker without a number counts like the slowest card here.

For Nano and Flash, `serve` is the engine's own configuration, with one stage for each card of this computer, in order, and without `remote`. `first` and `end` aren't needed, because the program decides which blocks a card gets. It uses all cards of the list, and the last one also gets the blocks after the routed layers and the output matrix. The `budget_mib` of a device limits everything on that card except a drafter, which has its own. On a card with both, the layers also leave room for the drafter's whole budget and 2 GiB, and on AMD for 384 MiB of the runtime. Older session files also have `layers_mib`, the memory for the routed layers alone. Remove it, and check that `budget_mib` covers everything. Without `tile` in the plan, prompts are read 512 rows at a time. Each link uses the number format for its kind of network, see [below](#local-network-or-internet). `"network":"wan"` (internet) or `"lan"` sets the kind for all links, and `"link_format":"float32"` or `"int8"` the format, in both directions. Workers in `required` have to take part. Others are used if that helps. If `serve.draft` names no `strategy`, a DFlash2 file is used before an MTP checkpoint, on both sides of each link. Each owner also decides which kernels may calculate: the `path` of the stages' devices (`auto`, if it isn't set, and the same for all) has to be one of the worker's `paths`.

### Flash sessions

The last local card holds the output matrix by default. To put it on another local card, set `"head":[{"stage":0}]` inside `serve.plan`, replacing 0 with the zero-based stage index. Choose one stage without helpers. The last card still runs the dense suffix. When MTP uses `"target_head":true`, put its draft on the card that holds the output matrix. The controller charges the matrix once and reserves the draft budget on that card.

Build each controller and engine from the same revision. On every machine, `moenet-gpu version` must report `"session":2` and `"flash_remote":1`. This is checked before the Flash self-test. Each site needs the same three MXFP4 GGUF shards in checkpoint order. The worker owner can use an offer like this, replacing file names, digests and device details with the local values.

```json
{
  "family":"flash",
  "engine":{"file":"/bin/moenet-gpu","sha256":"..."},
  "model":[
    {"file":"/models/flash-00001-of-00003.gguf","sha256":"..."},
    {"file":"/models/flash-00002-of-00003.gguf","sha256":"..."},
    {"file":"/models/flash-00003-of-00003.gguf","sha256":"..."}
  ],
  "device":{"backend":"cuda","index":0,"product":"...","pci":"...","budget_mib":26000},
  "capacity":131072,"tile_rows":256,"available_mib":8192,"expert_slots":64
}
```

* **Identity.** The coordinator uses `serve.plan.family = "flash"` and puts its own three file records in `serve.plan.shards`. The common target pin is SHA-256 of the three concatenated 32-byte digests in order. Each engine still checks its individual files. The offer discloses the common pin without file names. Existing Nano offers still accept one file without a family field.
* **Only some layers.** A worker that is meant for a few layers needs only their files. Its offer then has `"layer_files":true`, one GGUF file for each routed layer in `model` without a gap, and in `target_sha256` the common pin of the whole model. Such a file holds all blocks of one routed layer: its own, and those up to the next one. The worker offers only these layers, and the engine gets only the files of its part. This works with several cards too. Before it offers anything, the worker checks the digests of these files. The engine does that again when it loads. **The digests prove the files, but not that they come from this model. For that, the worker's owner vouches with `target_sha256`.** The coordinator still has all three shards.
* **Loading** may take 30 minutes for each worker, from the connection to its first reply. That includes the check of its files. `timeout_ms` only counts after that. The limit of 25 s for silence counts while the engine loads too. A `timeout_ms` under 20 s makes that limit shorter.
* **Experts outside the card.** Each entry of `device` can have its own `expert_slots` instead of the offer's. `expert_store_mib` in the offer, a number or `"auto"`, is the most host memory that each card may lock for experts that don't fit on it. With several cards, use a number: the first card to load could take everything with `"auto"`. The coordinator doesn't learn either value. The self-test uses the same `expert_slots`, but not the store.
* **More slots for single blocks.** `block_slots` next to `expert_slots`, in the offer or in an entry of `device`, gives single model blocks another number, for example `{"5":512}`. Blocks that the session puts elsewhere are ignored. The coordinator's own stages take the same setting. With `"auto"`, the model's first three routed blocks get up to twice as many as the others, within the memory of `expert_slots` for each layer. Without `block_slots`, every layer gets `expert_slots`.
* **Lost workers.** If another worker has the missing blocks, the session makes a new plan, unless the lost one is in `required`. If nobody has them, it names them and waits for a worker that does.
* **Placement.** Use a loopback `serve.listen`, `serve.plan.tokens` set to `[]`, `serve.plan.logits` set to `true` and one stage for each card of this computer. `first` and `end` can be left out (or 0 and 52). Each device needs `backend`, `index`, `product` and `budget_mib`. The coordinator keeps the prefix, suffix and output head and may keep some initial routed layers. With several cards of its own, each of them gets at least one. The 36 routed layers can all run elsewhere, from block 3 up to but excluding block 50. Workers receive disjoint, ordered ranges. A worker's optional `expert_slots` limits resident experts per routed layer. Set the coordinator's independently inside its stage. The engine prices these limits during planning and at admission. Size them on the actual cards. Explicit helper block lists keep those routed layers on the coordinator, and only its first card can have them. A worker's `device` can be a list of cards here too, and `expert_slots` then applies to each of them. During a lost-worker search the controller reuses the admitted local quote and checks it again once the previous engine has stopped.
* **Draft and memory.** Omit `serve.draft` for a 512-row default. For MTP supply its separate checkpoint, device and depth 1–7. Its default is 256 rows. Explicit MTP tiles are 16, 64, 128 or 256. Flash does not support DFlash2. When a stage and the draft share a card and free memory is available, planning reserves the draft budget before asking the engine which target layers fit. Remote sessions use per-layer residency. Omit `pass_rows` and `expert_pool_slots`. Worker offers need space for at least two 16-row frames in the host queue. Budget for expanded float32 values with either format. Planning uses the 16-row worker minimum and the configured coordinator tile. The worker then selects the widest tile within its host, device and `tile_rows` limits. The estimate counts several tiles on their way, as for Nano. The engine negotiates its actual credit window at startup.
* **Links.** Flash uses exact attention, residuals only and 16-row network frames. The session uses the same defaults as Nano, INT8 on internet links and float32 on local links. Set `"link_format":"float32"` beside `serve` for a bit-exact comparison against a local run with exact attention. INT8 changes values and may change tokens. Run the unified quality comparison separately. The Nano results below do not qualify Flash. Both the generated worker assignment and the coordinator's link name the chosen format. In the report, `network` retains the format convention (`lan` for float32 and `wan` for INT8), including with an override.

For the first lab run compare the same recorded prompt and output cap at one and two workers. Repeat without drafting and with MTP. Keep the three shard digests, actual ranges, expert slots, tile, effective link format and report together. Repeat a forced rollback before scoring responses. Check the whole token stream against the float32 control. A placement or controller check alone cannot establish Flash accuracy or throughput.

### Attention and placement

R9700s have two kinds: `exact` gives the same bits as the portable kernels, `precise` is faster and differs a little. All machines of a chain use the same kind, and each engine checks that. The session takes `precise` only if every card of the chain has it, its owner allows it, the model file is Q8_0 and all links carry 32-bit values. Together with 8-bit links it missed the limit of -2 points at the lower end of the 95% interval (int8 with precise attention: 90.36 against 91.43% of 840 questions x 2, difference -1.07 points [-2.02, -0.12], not allowed). So these links always use `exact`. `"attention":"exact"` in an offer or in the session file keeps `precise` out, and so does a `MOENET_GFX1201` or `MOENET_KERNELS` variable. The log says which kind is used, and why it isn't the faster one: `moenet_attention,exact,REASON`. An engine older than this field always uses `exact`. Update the coordinator before the workers: an older `moenet-net` there refuses the offer of a worker that has `precise`.

1. The program asks each waiting worker for its offer, and measures round trip and speed with about 4 MB in each direction.
2. It looks for the chain with the best mix of prompt and answer speed. For prompts it counts several tiles on their way at once, like the engine: up to 128 messages of 16 rows to each worker, or `pipeline` in `serve`. Then the slowest card or link sets the speed, and not the sum of all. Each further machine can fail too. So a chain with one more has to make prompts or answers at least 10% faster, unless the layers don't fit without it or it's in `required`. Which layers fit is calculated, not estimated: each engine says so for its own card, for every context and every first layer. On the coordinator it counts the blocks around the routed layers and the output matrix too. `moenet-gpu reach` reads only the header of the model file for that. If not all layers fit, the message says how many each machine can hold. For the calibrated Nano file with tiles of 512 rows, two cards with 29,700 MiB each have room for three layers more than needed. One with 25,200 MiB beside a drafter and one with 29,700 MiB fit exactly. A 24 GB and a 32 GB card need 23,300 and 31,400 MiB, or 23,300 and 30,700 MiB with the smaller card as the worker.
3. It writes the engine's configuration and one link file per worker, and starts `moenet-gpu serve`. `moenet_serving,ADDRESS` means that all machines are ready.
4. Each worker checks its part against the offer: same model, whole layers, a context that it allows, and layers that fit into the free memory now. Only then does it write the engine's start file.
5. If a worker is lost, the running answer fails, and the engine keeps its own layers. For the next request it starts all links again. The program makes a new plan if the worker stays away for 30 s, or if it is back but the engine couldn't open its link for 30 s. That happens if its owner allows less now, or its card is full. If all its workers are back before the new plan is ready, the old one stays. If the new plan is a different one, the program ends the engine and starts it again. Otherwise it waits. An error of the old engine at that point is only a warning. If the same part fails twice in a row while it loads, and no other chain is possible within 30 s, the program ends and names the worker. Five failed starts in a row end it too. Waiting for a worker that isn't connected, for example because it still tests its card, doesn't count as a failed start: the session waits until the worker is there or you stop it. The same goes for a card of this machine without enough free memory for its `budget_mib`: nothing is loaded before it has room, and `moenet_waiting` names the card. No batch is sent twice. If packets just vanish, for example because a router or a computer lost its power, nothing says that the connection is over. Both ends send a sign of life every 5 s, also while a card computes, so 25 s without a single byte count as a loss, whatever `timeout_ms` is. Interruptions of up to 15 s do no harm: TCP may need 21 s until data flows again, because it retries less and less often.

   **A worker keeps its model loaded after a broken connection**, for 2 minutes at most. The next request of the same session then starts on a card that is ready, instead of after a minute or two of loading. Set `"keep_s"` in the offer to another number of seconds, or to 0 to free the card at once. The engine only goes on for the same coordinator (its key is proven on the new connection), with exactly the same request, and only if the model file and the engine's file weren't changed meanwhile. Nothing of the old connection is used again: no rows, states, waiting chats or replies. If that can't be shown, or after any error of the card, the engine ends and a new one loads. Your stop, another request or a new plan free the card at once. `moenet_held`, `moenet_kept` and `moenet_released` in the worker's log say what happened. This doesn't help if the worker's program itself ended, because its engine ends with it. Then the next start reads and checks the whole file again: 122 s until the next answer in a test with 32 blocks on two cards. The other workers of the session keep their models in the same way: the coordinator ends their connections like lost ones, and opens all of them again for the next request. If a required worker stays away, `moenet_waiting,away` in the session's log names it after about 30 seconds. The others free their cards when their own time is up.
6. A worker whose part failed twice within 10 minutes, for example because of a damaged file, is left out if the others can hold all layers. The same happens to a worker that was lost three times within 10 minutes, even if it came back each time, unless it is in `required`. For such a worker, the engine only starts again if there is a chain without it. `moenet_doubt` in the log names it.

If several people use one session, set `"share_beginnings":false` in `serve` and give each an `Authorization` header of its own. Otherwise the speed of an answer can show that somebody has sent the same text before.

Ctrl-C or SIGTERM ends the session in order. The engine is never killed, because a card may be working.

**What has run with the real engine.** On 1 January 2027 it ran the whole Nano model on two R9700 cards in one computer, over encrypted loopback with 32-bit links and a context of 16,384:

- The program's own split, once with one worker and once with two. Every answer had the same tokens as one machine with the same kernels.
- Without a drafter, with MTP and with DFlash2.
- Chats went on without reading everything again. They did so after other chats in between, too.
- A worker stopped between two answers and came back. The coordinator and the other worker kept their layers. The next answer took 72-86 s to its first token, because the returned worker checks its files and loads them again.
- A member of the older program moved over without a new approval.
- An earlier version also ran with a simulated delay of 42 ms. The tokens were the same with 32-bit links. 8-bit links worked too, where small differences are normal.

One machine with only R9700s uses a faster kind of attention for Nano with Q8_0 weights. A session uses it only with 32-bit links, see [attention kernels](#live-plans). Its sums are rounded in another order, so a close choice can fall the other way: the same question can get another wording over an 8-bit link than on one machine. To compare the two, set `"attention":"exact"` on both sides.

Answers over loopback took 17-24 ms per token, against 16 ms on one machine without a link.

Two machines with two R9700s each, both in one computer, passed as well, with a simulated delay of 42 ms and 265 Mbit/s: with 32-bit links and the faster attention, all four answers had the tokens of a local run. After the worker's program ended in the middle of an answer, the next one came after 122 s with the right tokens.

Not tried yet: a real internet connection, other cards than the R9700 in a session, and a card that fails in the middle of an answer. Refusals and such failures are tested with [a stand-in](tests/engine.cjs) without model and card.

## Local network or internet

```
moenet-net links --state DIR                                    # show the rules, and on the coordinator each worker's link
moenet-net links --state DIR --internet-mbps 50                 # limit what this machine sends over the internet
moenet-net links --state DIR --local 192.168.1.0/24 --internet CODE
```

Each owner can do this, on the coordinator and on a worker. The running program reads the rules when it starts. `auto` clears a setting.

For each worker both sides decide whether the way between them is a local network or the internet, and always come to the same result:

1. **An owner's choice** comes first. `--local` and `--internet` take codes, addresses, subnets or `all`, and the most exact entry counts. `--local-address` and `--internet-address` set an address of this machine aside for one kind of network. A choice beats what the other side found. If one owner chose "internet", nobody can overrule it.
2. Otherwise it is local only if both sides see private addresses at both ends and measure at most 5 ms there and back.
3. In every other case, and until both sides have answered, it is the internet.

They tell each other only the result and one of five reasons, never an address. The code of the coordinator is the first half of its pin.

**Limits.** `--internet-mbps` and `--local-mbps` are for everything that the program sends over its session connections and for model files, headers included. All connections share them. In the test, 50 Mbit/s came out as 50.0. Signs of life, short messages and the end of a session don't wait. If only the other owner calls a link local, your limit for the internet still applies.

**Formats.** `--local-format` and `--internet-format` are for the coordinator's owner: `float32` or `int8`, or two of them for prompt and answer. The default is `int8` over the internet and `float32` on local links. `int8` needs about 28% of the bytes. With Nano and `exact` attention, which is what these sessions use, it passed the paired test with 840 questions in this engine (two answers each: 90.83% right, 90.71% with 32-bit values, difference +0.12 points [-0.89, +1.13], limit -2). That run had one worker with the blocks from 18 on, MTP and prompts of at most 789 tokens. Other cuts, longer prompts, several workers and DFlash2 weren't part of it. The link rounds the values where the model is cut, so another cut can give another text for the same question. To use 32-bit values everywhere, set `--internet-format float32`, or `"link_format":"float32"` in one session file. The log names the format (`moenet_format`), and the estimate counts with it. The engine can't use two different ones on a link yet.

None of this changes encryption, approval or what a worker's owner allows.

## What protects a connection

| | |
|---|---|
| Version | TLS 1.3, without tickets or early data |
| Key exchange | X25519MLKEM768 only |
| Certificates and signatures | ML-DSA-65 only |
| Cipher | AES-256-GCM with SHA-384 |
| Codes, fingerprints, second proof | SHA-256 and HMAC-SHA-256 |

There is no fallback, and one exception: the upgrade below accepts an old P-256 certificate once, to get a new one. All of this is in [`src/crypto.rs`](src/crypto.rs). The enrolment record names the algorithms, and the protocol name and the folder `enrolment-2` carry the version. So other algorithms later mean a new enrolment, not a new program.

### Enrolment and login, exactly

`C` and `W` are the SHA-256 values of the coordinator's and the worker's public key (SubjectPublicKeyInfo, DER), `0` is 32 zero bytes, `|` joins bytes. `X(label, context)` is 32 bytes from the TLS 1.3 exporter of this connection. `H` is HMAC-SHA-256. Messages are JSON after a 32-bit big-endian length, at most 12 KiB before approval and 64 KiB after it. Length 0 is a sign of life.

Enrolment, protocol `moenet-enrol/2`. The worker checks `C` against the pin before it sends anything.

1. Worker: the request and an ML-DSA-65 signature with context `moenet-enrol/2` over `X("EXPORTER-moenet-enrol-request/2", C | 0) | SHA-256(request)`. The digest covers the request's compact JSON with its fields in the given order.
2. The owner approves the code, which is the first half of the SHA-256 of the worker's public key. The coordinator sends the worker's certificate and its authority. The worker checks that this authority signed itself, the new certificate and the one that the coordinator showed.
3. Both take `secret = X("EXPORTER-moenet-enrol-secret/2", C | W)`. It is never sent. Each saves it with mode 0600.
4. With `x = X("EXPORTER-moenet-login/2", C | W)`, the worker sends `H(secret, "moenet-enrol/2 worker" | x)` once its files are saved. Only then does the coordinator save and admit it, and answers with `H(secret, "moenet-enrol/2 coordinator" | x)`.

Login, protocol `moenet-tunnel/4` or, with an older program, `moenet-tunnel/3`, with certificates on both sides. New fields in messages are only sent after `/4` was agreed:

1. Worker: `H(secret, "moenet-login/2 worker" | x)`.
2. Coordinator: `H(secret, "moenet-login/2 coordinator" | x)`, or a refusal. Nothing else is sent or accepted before.

Two refusals are proven too: `connected` with `H(secret, "moenet-login/2 connected" | x)`, and `revoked` with `H(farewell, "moenet-login/2 revoked" | x)`. `farewell = H(secret, "moenet-farewell/2")` is all that the coordinator keeps of a revoked worker's secret. `unknown` and `proof` can't be proven, because the two sides share no secret then. So the worker doesn't rely on them: it keeps its files and tries again.

Proofs are compared in constant time. A proof from another connection, the other side or another step doesn't match. Revoking deletes the secret, and the same key can't enrol again.

Upgrade, protocol `moenet-upgrade/1`, with the **old** P-256 certificates on both sides. Each side accepts only the exact certificate that it knows from the older enrolment, by its SHA-256 value, and only while it is valid. Key exchange and cipher are the same as everywhere. `c` and `w` are the SHA-256 values of these two certificates.

1. Worker: a request as in an enrolment with its new key, the old name and cards, and an ML-DSA-65 signature with context `moenet-upgrade/1` over `X("EXPORTER-moenet-upgrade-request/1", c | w) | SHA-256(request)`.
2. Coordinator: the new certificate, its authority and its new pin `C`, or a reason why not. It reads the older record again for this.
3. From here on as in an enrolment from step 3, with `C` and the new `W`. Before the coordinator saves, it checks everything again.

If the connection breaks, the worker starts again with the same new key. The coordinator only saves after the worker has, so a lost connection never uses up the one time.

This connection can do nothing else. An old certificate never reaches a login, a session or an enrolment (tested), and the coordinator stops offering it when nobody can move any more. **What it can't protect from:** somebody who copied an old key, or who can break P-256 within these 30 days, can take that worker's place before the worker does. The worker notices it then.

### Renewal

Certificates last 30 days and are renewed by themselves after 15. **The keys stay, only the dates change.** What people compared is the public key, so the pin, the worker's code and the shared secret stay valid. A new key would prove nothing more, because only the old one could vouch for it. To change a key, enrol again in a new folder.

- A worker gets its new certificate on its waiting connection, where both sides have already proven their key and the secret. It accepts it only for its own key, from the same authority key, and if it ends no earlier. Until it is saved, the old one stays in use.
- The coordinator renews its own certificates at the start and every minute if it is time, also if they have expired. Running sessions go on.
- A worker may come back up to 180 days after its certificate ended. It still has to prove its key and the secret, and it gets nothing but a new certificate until it has saved that. Meanwhile `list` shows it as `renewing`. After 180 days, or if it is revoked, only a new enrolment in a new folder helps.
- **After you restore the coordinator's folder from a backup, revoke again.** A worker that was revoked after the backup is a member again. The program can't notice that, because everything it knows is in this folder. A worker that had moved here after the backup can move again then, if it isn't revoked in the older files.
- A stolen worker folder also renews itself. It works until you revoke the worker.
- A wrong clock on either side only delays this. Both programs keep trying, and check their certificates every minute.

### Strangers

Strangers are handled on a thread of their own, and sessions on another. A stranger gets no expensive step before it sent a complete first message.

| At most | Strangers | Members' last addresses |
|---|---|---|
| Connections before login | 64, 4 per address, 16 per IPv6 /48 | 64 more, 16 per address |
| Handshakes per second | 20, 2 per address or /48 | 20 more, 10 per address |
| Time for the first message | 3 s | 3 s |
| Time for the login after it | 10 s | 10 s |
| Bytes before the login | 32 KiB | 32 KiB |

A request that waits for its approval stays on the strangers' thread too, and may send 1 KiB more.

IPv6 addresses count as one per /64. Short bursts may be larger: 40 handshakes together and 10 for one address.

The program also turns off crash files, and keeps secrets in memory that is wiped after use. Copies that the compiler, rustls or the allocator make can't be ruled out.

## Notes between the sides

Each worker keeps a second connection for small messages, also during a session. It needs the same certificate and the same proof. A note names its module and has at most 64 KiB. A new feature is a file of its own and one line in `src/modules.rs`. The modules tell whether a worker's session ended in order, was stopped by its owner, or failed, agree on the kind of each link, prepare direct links, share the report, and ask a worker for model files.

## Direct links

Two workers that follow each other in a chain can send their data directly to each other, so it doesn't make the detour through the coordinator's home. Both owners have to allow it:

```
moenet-net work ... --direct internet
```

`home` also allows addresses in the own network, for two workers in one home. Without `--direct`, a worker never opens a socket for this. **With it, the owner of a neighbouring worker can learn this computer's public address.** No program writes a neighbour's address into its log.

The coordinator only introduces the two and never sees the data of a direct link:

1. Each worker makes a key and a certificate for this session. Its lasting enrolment key signs them together with the session's number.
2. Each one asks the coordinator, from a new port, how that port looks from outside. This is a separate connection with the full login.
3. Both dial each other from these ports at the same moment. That opens most home routers, without any setting in them. IPv6 comes first, then IPv4.
4. Both check the exact certificate of the other side, and then that both mean the same session, workers and connection. Only then the link counts, and only after both reported it may it be used.

A missed meeting gets a second try from new ports. A wrong certificate or session is final. Everything else ends at the relay through the coordinator, which always works. A link that is lost during a session ends the session: nothing is sent twice or moved to another way.

Some routers use a new port for each destination. Two workers behind such routers, or one behind such a router and one behind an ordinary one, need an open port on one side. That owner forwards it in the router and names it: `--direct-address HOST:PORT`, and `--direct-listen PORT` if the port in the home is another one.

The coordinator's owner can try it out, outside a session:

```
moenet-net direct --state DIR --workers CODE,CODE
```

Each worker prints its own lasting fingerprint, and that of each neighbour. A dishonest coordinator could introduce itself as a neighbour. **Only comparing these fingerprints once with the other owner, over another channel, rules that out.** The program doesn't remember yet that you compared them.

Links are not used by sessions yet. [`src/peers.rs`](src/peers.rs) offers them to the engine's pipeline: `introduce_chain` and `release` beside the coordinator, `take` on a worker.

## Model files

Two owners can pass model files to each other, in both directions. Nobody shares anything by default, and nobody receives anything that its own owner didn't ask for.

**From the coordinator to a worker.** The coordinator's owner allows it, until its program stops or `unshare`:

```
moenet-net share --state DIR --dir MODELS --model mxfp4-q8 --workers all
```

The worker's owner gets the files. This needs no running `work`:

```
moenet-net fetch --state DIR --model mxfp4-q8 --parts 15-28,tail --to MODELS
```

**From a worker to the coordinator.** The worker's owner allows it with `work ... --share MODELS --share-model mxfp4-q8`. The coordinator's owner runs the same `fetch` with `--worker CODE`.

- A model is a list of files with their lengths and SHA-256. `mxfp4`, `mxfp4-q8` and `flash` are the published splits. For other files, `moenet-net layout` writes such a list and prints its SHA-256, which then is the model's name on both sides. **Get that value from the other owner over a channel that you trust.**
- The side that asks names a file's SHA-256 and the number of a block of 4 MiB, never a path. The side that gives reads only files in its list, and hashes each one completely before its first block leaves. Symbolic links are not followed.
- A file arrives as `NAME.partial`. It gets its name only if its whole content has the right SHA-256, and never replaces another file. `fetch` connects again by itself. If it was stopped or killed, the same command goes on after the last good block.
- Files wait while a session runs: on the coordinator during any session, on a worker during its own. `--during-sessions yes` turns that off for one side, so **both sides need it**. A block that is on its way still arrives.
- `--max-mbps` (on a worker `--share-max-mbps`) limits what one side sends for model files, for all its transfers together. The [limits for the line](#local-network-or-internet) count as well. Set it if files may move during a session. Otherwise they compete with the session for the line.
- One transfer per worker at a time. `revoke`, and the end of the worker's certificate, end it.
- `fetch` checks that there is enough space, with 1 GB to spare. It trusts files that already have their name and size. `--verify yes` reads all of them again.

## Report of a session

Each start of the coordinator's engine with one plan is a session, and each session gets one report with the same bytes at every site, also after a fault. `moenet-net report --state DIR` shows the newest one, on the coordinator and on a worker. The files are in `enrolment-2/reports`, the newest 100 stay.

- **Contents.** The coordinator's part has the answers, tokens, times and drafts, one line for each of the newest answers (200 or more), and per worker the number format, the measured round trip and speed of the link, and how often it was lost. A worker's part has its blocks, its card's product name, start, end and reason for the end, the number of connections, the bytes in both directions, and the memory, loading time, batches, rows and card time that its engine printed. The bytes include frame headers and signs of life, but not TLS. A field is `null` if the engine didn't print it.
- **Matching an HTTP result.** Keep the response's `moenet_session` and the final numeric part of its `id` together. Match the former to `coordinator.moenet_session` and the number to exactly one `coordinator.answers[].seq`. A new engine process gets a fresh 32-digit hexadecimal nonce. The outer `session` identifies the network report itself. Older reports and answers without valid identifiers omit the new fields. A missing or evicted answer has no confirmed match. Keep captures for every turn and use separate short sessions for controls and timing repeats. At eight workers a report retains the newest 218 answers.
- **Privacy.** The report excludes worker codes, computer names, addresses, paths, PCI addresses, model names, prompts, full HTTP IDs and error texts. Sites only have a number, in the order of the chain. Values are whole numbers, words from fixed lists, random session numbers or product names of at most 128 printable ASCII characters.
- **How it gets everywhere.** `session` gives its program's part to `serve` every 10 seconds and at the end. A worker sends its part as a note, and again until the report comes, also after a restart. `serve` joins them once all have ended, or 8 seconds after the coordinator's end. A worker without a part is then listed as `no-answer`. If the `session` program disappears, `serve` closes the report after 60 seconds. The next session doesn't wait for any of this.
- **Without `serve`.** If `serve` itself stops before the end, there is no common report. Each worker keeps its own part, marked `incomplete`, for at most seven days and eight sessions. A fixed plan (`work --plan`) never has more than this part.
- **Where the time went.** With remote workers, the coordinator also keeps times for each answer, separately for prompt and output: its own cards, the conversion of rows for the links, how long its engine's thread ran and how long it waited for a processor (Linux only), and for each link how long a batch was away, from its last row sent to its last row back (the middle value, and where the slowest tenth starts). If batches are away for long, compare that with the worker's card time in the report. The rest is the network and both programs. `report` shows the newest five answers. These times aren't part of the report: they stay in `times-SESSION.json` beside it, for at most 1000 answers, and other sites never get them.
- **Trust.** Only the workers of a session can add to its report, each only its own blocks. They can write wrong numbers about themselves. A worker refuses a report that changes its own part, and reports of sessions in which it had no part. Sums stop at 2^53 - 1. Verus proves that, and that a full report fits into one note as long as its parts keep the sizes that a test measures (`report_bounds.rs`).

## Test before the first use

`work --offer` and `session` test each of their cards before they connect, one after the other, once for each combination of engine file, model file, card and driver. The engine computes a block of each kind of the owner's own model from made-up inputs, and the reference in Rust does the same on the CPU. If the results differ too much, the card isn't used. `moenet-net selftest --state DIR --offer OFFER.json` runs the same test alone.

- **What it computes.** The file's first routed block with attention and its first with a recurrent mixer, each alone, in batches of 16, 1, 128 and 4 rows. A worker with a single layer file tests only that kind of mixer. If the card has more than one kind of attention kernels (`exact` and `precise` on an R9700), the block with attention is tested with each of them. It leaves out a kind that the owner or a variable keeps out of sessions, see [attention kernels](#live-plans). The engine also repeats every batch, and its last rows once more after taking them back, which must give the same bits.
- **Which kernels.** The same as in a session: every kind that a worker's owner allows in `paths`, each with its own test, and the coordinator's `path`. The report shows for each site which ones ran in the test and in the session (`matrix` for the card's matrix units, `direct` for the portable, slow ones), and which attention kernels the session used. It warns if they differ or if the engine didn't say.
- **When it fails.** A row may differ by at most 3% of the change that the block makes, and the middle row by 0.8%. That is 3.5 and 2 times what the reference itself shows after a change in the last bit of its input. Missing rows, values that aren't numbers and every error of the engine fail too. Nothing is kept then, and the next start tests again.
- **Limited experts.** With `expert_slots`, the log says for each run of a block how many experts were loaded and replaced. Without replaced ones, the test says nothing about that limit.
- **What is kept.** A pass, in `enrolment-2/selftests`. Another engine or model file, card, slot, driver, system version or `MOENET_` setting needs a new test.
- **How long it takes.** On a Radeon AI PRO R9700 (1 January 2027, one run each): 11 s with a file of one layer, 33 s with one of 12.8 GB and 96 s with the whole Nano model, about 2 GiB on the card and up to 3.4 GiB of host memory. Most of it is the model file's checksum, once for each kind of attention kernels. Later starts use the kept pass and take 0.2 s. Two engines with deliberately wrong kernels (recurrent decay 2% off, some experts 10% off) were refused on that card by an earlier version of this test, the second one by the engine's own repeat. The test hasn't run on real cards of other makers yet.
- **What it can't find.** Errors that only appear in contexts above 132 rows, among them the choice of keys by attention above 2,048 rows. Errors in other blocks, in the coordinator's embedding, output matrix and draft model, or when the card is hot or full. Differences below the limits, and these can be real errors: with the softmax scale of the `precise` attention planted 20% too low, the test passed (3.3e-3 in the middle row, limit 8e-3). The limits can't simply be tighter, because a correct attention block further back in the model differs as much (3.4e-3).
- **Without it.** Only the owner can switch it off, with `"skip_selftest": true` in the offer or the session file, also after a failure. The program says so when it refuses a card. The report then shows a warning. A fixed plan (`work --plan`) has no test, and its part says `unknown`.

## How fast a card is

The coordinator divides the layers by the speed of the cards. The first of these that exists counts, and the log says which one it is (`moenet_speed`):

1. **The owner's `layer_ms`.** It always wins, and nothing is measured then.
2. **Finished requests.** The engine notes the median time of its batches after each request, separately for full prompt tiles and for short batches of answers (up to 16 rows). Two requests in a row have to agree within a tenth, with at least 8 batches of a kind each. So one slow request changes nothing. A worker with fewer than four layers doesn't learn, because each batch also has a fixed cost. The next plan uses the new number. A running session keeps its plan.
3. **A measurement** after the [self-test](#test-before-the-first-use). The engine loads four layers of the real model, with the model's usual mix of attention and recurrent mixers. It computes 512 rows at once and then batches of 4 rows, in several groups with pauses. The card also rests after each large batch, as it does in a session: under constant load a card with a low power limit would look slower than it is there. With the exact attention kernels, later places in the context take longer, so each place has its own median and their mean counts. Only calm groups that agree count. If the card is busy, there is no number, the log says so, and the next start tries again. Something else that uses the card *evenly* all the time isn't noticed.

- **What a number belongs to.** The model family, backend, card (product and slot), the kind of placement (whole layers, or experts on helper cards), the number of layers and the attention kernels. Another engine or model file, driver or `MOENET_` setting needs new numbers. They are in `enrolment-2/speeds`. Only the two times leave the computer, as before with `layer_ms`.
- **Attention kernels.** A card with two kinds is measured with both. The plan uses the numbers of the kind that the chain can use: if one machine has only the exact kernels, or a link uses 8-bit values, that's the exact kind for all. On a Radeon AI PRO R9700 (Nano, four routed layers, test rows, one run on 2027-01-02), a layer took 0.152 ms per 16 prompt rows with the precise kernels and 0.189 ms with the exact ones, so the exact ones took about 24 % longer. Short batches showed no clear difference. The offer then has a second pair of times, `exact_ms`. A coordinator from before this field gets only the card's best kind, so computers can be updated in any order.
- **Copying.** The measurement counts only the layers' work. A session's batch also goes to the card and back, which takes about the same time for any number of layers. So numbers from finished requests are usually higher, and most for a worker with few layers.
- **What isn't learned.** The time of a request is only known for the whole computer, so a worker with several cards keeps the measured numbers, and so do the coordinator's own cards. The measurement always uses whole layers, also for a card with helpers.
- **Flash.** Only Nano is measured, and nothing is learned from Flash requests. Numbers for Nano never count for Flash. So a Flash session needs `layer_ms` in its file, and it also counts for every worker whose owner gives none.
- **Without it.** `"skip_selftest": true` leaves out the measurement too. A worker without any number still takes part. A session needs `layer_ms` then.

## Limits

- The coordinator names the addresses that a worker dials for a direct link, and a member names its own IPv6 address. So a dishonest one can make a worker with `--direct` try connections to other public addresses, and learns whether they answer. With `--direct home` this includes **every address in the worker's own network**. Only addresses of the computer itself are always refused. A worker takes part in 20 sessions per hour, 4 of them at once, with at most 7 attempts of a few seconds per neighbour.
- Model files: a dishonest member that may fetch can ask for the same blocks over and over. Your upload limit holds, and `revoke` ends it. A dishonest one that gives can waste the time of one file, which is then deleted.
- Direct links were tested with simulated routers only, never between real homes. Two workers behind one router need `--direct home` on both sides. If the coordinator's program is killed, unused links close after 30 minutes at most.

- 16 requests may wait, 2 per address or IPv6 /48, and 256 workers may be members, revoked ones included. While enrolment is open, 8 strange addresses can take all places for requests. Close it, or open it for a short time only.
- About 16 or more attacking addresses can keep out a member **whose address has just changed**. Members at their last address have places of their own. An attacker in the same home or behind the same provider's shared address also gets them.
- All limits need the real addresses. Behind a proxy or a router that replaces them, everybody shares one address.
- Strangers can't end a session in use, and the program's own limits keep handshakes from slowing it. They can still fill your internet connection, or the system's queue for new connections. Only a firewall helps against that. Allow just the homes you know.
- Windows: built with MinGW and tested with Wine. **Nobody has run it on a real Windows yet.** Wine can't show the rights of the state folder on NTFS, Ctrl-C and Ctrl-Break, or what a display driver does. [`moenet-check`](tests/check.rs) tests the first two on the owner's computer, and the third with the real engine. [The steps for that test](WINDOWS.md) start from the source.
- Windows: an engine is never killed. If it still works 5 s after its input has closed, it gets a request to stop between two batches. If that takes too long too, `moenet-net` reports an error and leaves it alone. It starts no other engine for the same state folder while that one lives, also after a restart. Two state folders don't know of each other. The Task Manager, a logoff or a shutdown can still end an engine while the card works.
- macOS: type-checked, and tested with an emulated GPU on Linux. **Nobody has run it on a Mac yet.** During a session and the first test, the program asks macOS not to fall asleep by itself. A closed lid or a low battery still ends the session.
- Live plans: Nano with the MXFP4 file or Flash with its three MXFP4 files, at most 16 cards per worker and 8 workers in a chain. All cards of a worker need the same kernels, and batches go through the computer's memory from one to the next. Flash still has to be tried over the internet, and never ran with several cards in one computer.
- The coordinator and the workers need engines with the same message version (`moenet-gpu version`). Engines without this command have to be the same file.
- The session's common report needs `moenet-net` of the same version at every site. A program from before `moenet_session` and `seq` were added refuses a report that has them, and keeps only its own part. Newer programs read older parts and reports.
- If `moenet-net session` is killed, its engine ends by itself. If it is still loading, it finishes that first. Wait for its end before the next start.
- If a worker is lost while nobody asks anything, two requests can fail before a refusing worker is replaced.

## Checks

The rules in [`enrolment_bounds.rs`](../enrolment_bounds.rs) are proven with Verus: who may be approved, move here from an older enrolment (valid, not revoked, with its exact certificate, once, and only with the owner's yes after any worker was revoked), connect and start a session, and all limits on numbers and rates. The rules in [`session_bounds.rs`](../session_bounds.rs) are proven too: a plan gives every layer to exactly one card, in order and within the card's limit, and a worker accepts only what its owner allows. The rules in [`class_bounds.rs`](../class_bounds.rs) are proven as well: both sides call a link local or internet alike, and nobody overrules an owner who says internet. So are those in [`peer_bounds.rs`](../peer_bounds.rs): at most two neighbours and a few attempts each, a refusal is final, a link can be used once and only after both sides confirmed the same values, and which addresses a worker may dial. Those in [`share_bounds.rs`](../share_bounds.rs) too: which bytes a block is, at most 4 blocks on their way, and a file is complete only with all its blocks and the right digest. What fits on a card comes from the engine's own memory plan. That plan, TLS, files, JSON and timing are outside the proofs.

```
cargo +1.97.1 test --locked --manifest-path rust-port/controller/Cargo.toml
cargo +1.97.1 build --release --locked --manifest-path rust-port/controller/Cargo.toml
node rust-port/controller/tests/loopback.mjs PATH/moenet-net     # Node 24.8 or later
node rust-port/controller/tests/upgrade.mjs PATH/moenet-net      # also OpenSSL 3
```

The first script contains a second worker, written with OpenSSL, that follows the description above. It also tries wrong secrets, reflected and recorded proofs, older algorithms, and a flood of handshakes during a session. The second one lets the older program make its own state, moves its workers, and then runs the older program again on the same files.

[`tests/faults.mjs`](tests/faults.mjs) shows what a client sees when links and workers fail, with 1 to 5 workers on simulated links: cut, silent, slow or lossy links, lost and late workers, two losses at once, and a coordinator that starts again. It prints the time to the next right answer after each fault. It needs `tests/faults-net.sh` in the same network namespace, and can also run real engines. Its first lines say how.

[`tests/peers.py`](tests/peers.py) runs the program in homes behind simulated routers, in a container without a network. Its first lines say how.

`cargo test` also runs `moenet-check`. It needs no Node, model or card: joining, sessions, a killed coordinator, stops, and rights of files, with real processes. [`package/build.sh`](../package/build.sh) builds one folder per system with the programs, the licences and their SHA-256 values. The same commit gives the same files.

On Windows, all calls of the system for rights, pipes and the stop request are in [`moenet-windows`](../windows/src/lib.rs). `moenet-net` itself has no unsafe code.
