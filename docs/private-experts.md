# Private expert sets

A machine can keep chosen experts of its layers on a second card without telling anyone which ones. The choice comes from the prompts of its users, so the numbers say something about them. With a private set, the route names a keyed digest instead. The other machines still check the cards, the layers, the number of experts and the memory.

This is the form to use as soon as not every machine belongs to people you trust. The [shared lists](expert-pools.md) of `exact` send the numbers to the coordinator and, with Flash, to every site. The two forms can't be combined in one route. A private route never falls back to shared numbers: if something is missing, the session does not start.

With a **fixed route** you choose the sets and layers yourself. This works for Flash, and for Nano with one worker machine and a fixed GPU list. With **automatic placement** the coordinator chooses them from prices that each machine calculates for itself. Both Flash and Nano support automatic placement.

## On the machine that owns the cards

Make a list as described in [Choose the experts](expert-pools.md#choose-the-experts), one per owner card. Then turn it into a private list:

```
node tools/private-experts.mjs owner0.list --model flash --site lab --owner Vulkan0 \
  --card sycl/0000:07:00.0=Vulkan6 --out private/experts.json
```

`private/experts.json` holds the numbers and a random 32-byte key. Never copy it to another machine. On Linux and macOS the launcher refuses the file if other accounts can open it. The command prints the entries for the route. They hold no numbers:

```json
[{"site":"lab","from":"Vulkan0","to":"Vulkan6","layer":7,"experts":256,"set":"9f…"}]
```

Start the worker with `MOENET_EXPERT_PRIVATE=private/experts.json`. Leave `MOENET_EXPERT_PLACEMENT` unset.

## On the coordinator, for Flash

Put the finished layout into the trial settings of `flash auto`. `layers` names every card that takes part, in order, with its number of routed layers. They add up to 36, and the coordinator's card comes first.

```json
{
  "context": 32768,
  "epoch": 1,
  "privateExperts": {
    "version": 1,
    "modelSha256": "SHA-256 of the Flash layout",
    "inexact": true,
    "layers": [["windows/Vulkan0",2],["lab/Vulkan0",5],["lab/Vulkan1",29]],
    "moves": [{"site":"lab","from":"Vulkan0","to":"Vulkan1","layer":7,"experts":256,"set":"…"}]
  }
}
```

(The numbers only show the form.) Leave `inexact` out if owner and helper use the same kernels. Remove Flash prices from the resident settings, or leave them: a private route doesn't use them. Every site named in `layers` has to be connected, and all sites need a version that knows private sets. An older one is refused.

## On the coordinator, for Nano

Write the same record into a file of its own, and start the coordinator with `--private-experts FILE`. `layers` adds up to 28. The coordinator's cards are called `coordinator/Vulkan0` and so on, those of the worker `CODE/Vulkan0`, with its 16-character code. The model digest is that of the profile, `mxfp4` or `mxfp4-q8`.

Both sites need one file per layer. The machine that owns a set also needs `MOENET_EXPERT_OVERLAP=1`. For the list, use `--model nano` and the site name `coordinator` or the worker's code.

`--auto-gpus`, sessions with three or more machines, and Nano prices in `--resident-experts` can't be combined with it. A worker that can't take its part of the route is refused with the reason. It never gets another placement instead. Between requests the layout stays as it is.

## Where to store a private list

Keep a separate list for each model and machine in a directory owned by the worker account. Linux and macOS require an owner-only regular file. New lists use mode `0600`. On Windows, use an ACL-capable local volume and Windows PowerShell 5.1. The launcher creates a protected access list for the current account and checks it before reading or writing. It refuses inherited or shared access, links and oversized files. Recreate an old broadly accessible list privately with a fresh key and regenerate its route. The launcher does not loosen permissions to make a test pass.

## Automatic placement for Nano

Start the coordinator with `--profile mxfp4 --private-placement exact` or use the `mxfp4-q8` profile. Only `--private-placement inexact` allows a pair with different kernels. Leave out `--private-experts` and public Nano prices. Use one file per layer and fixed GPU rosters on each connection. An elastic `--auto-gpus` worker must reconnect with an explicit list. All participants need this version. Use the normal `run` command with a worker code for one remote host, or without a code to plan a chain.

Use the two variables below for a participating owner. Use the `nano` section of the price file, site `coordinator` locally or the worker's 16-character registration code remotely, and the matching model digest. For splits enable `MOENET_EXPERT_OVERLAP=1` on the owner with compatible native INT8 pools. Whole-only cards need a measured layer time for the selected width. The launcher can measure this at startup. A connection with no price offer receives no price requests.

The planner uses whole-layer prices for site selection, then prices same-host helpers in the selected order with current memory and link estimates. When whole layers exceed memory, it tries private splits on up to eight eligible orders, starting with the smallest shortfall. Each order respects the available files, requested machines, exclusions and any fixed order. Nano can combine up to four helpers for a capacity shortfall. During a resident session the chosen assignment stays loaded. Release and start another session to change the roster. The older finished-route mode remains limited to two sites.

## Automatic placement for Flash

The coordinator picks the layers of every card and the number of experts on a second card. It never learns which experts these are. Put this into the trial settings of `flash auto`, instead of `privateExperts`:

```json
{"context":32768,"epoch":1,"privatePlacement":{}}
```

Write `{"inexact":true}` instead of `{}` to allow owner and helper with different kernels. Prices from `--resident-experts` are not used.

**On each machine that may split layers,** describe its cards and links as in the `flash` part of the [resident settings](resident-experts.md), with a usage profile of your own. List only the cards of this machine, and give it the site name of its Flash settings. Then start the worker with two variables:

```
MOENET_EXPERT_PRIVATE_PRICES=private/prices.json
MOENET_EXPERT_PRIVATE=private/experts.json
```

The first one is your consent to give prices. The second names the private list. It may be missing at first: the worker creates it with a new key, and adds the sets that a route uses. A machine without the first variable is never asked for a price. It still takes whole layers if its Flash settings have measured times (`flashLayerMs`). The same goes for the coordinator's card.

**What happens at the start of a session**

1. The coordinator asks for the times of whole layers, then for splits it may need: this layer, from this card to that one, with 64, 128, 256 or 384 experts. The rarest experts always go first.
2. For every kind of batch the machine answers with three times: the owner's elapsed time with its wait for the helpers, the GPU time left on the owner, and the GPU time on each helper. It adds the digest of each set.
3. The coordinator compares layouts. If several owners use one helper, its GPU times add up. Whole layers always take part, and win unless a split is needed or shortens the estimate by more than 3%.
4. The result is an ordinary private route, and every check below applies to it.

Prices are only asked before a session loads, many in one message, and are kept while the machine is connected. The layout doesn't change during a request. If a price or a layout is missing, the session doesn't start.

Flash searches for at most one helper per layer. Multiple owners can share one helper. Both model searches are bounded and may miss a feasible layout. They use the measured prefill width when available and the observed mix of verification widths. A site offering only a whole-layer time has no separate verification measurement. In a mixed comparison, the coordinator logs that it uses the serving width for all candidates. Treat generation time in that comparison as a proxy.

Set `baseMs` if you have measured the non-expert work directly. Otherwise the owner subtracts estimated expert work from the measured whole-layer time and carries the residual to nearby widths without a matching measurement. A card with neither a measurement nor `baseMs` can supply only a lower bound. Elapsed verification time already includes waits. Prompt service on a helper accumulates across owners. A shared AMD helper is a capacity fallback. Check the estimates against real measurements, especially Flash's default 1 ms local handoff allowance.

The owner's combined table stays local. Public Flash prices still have a 48,000-byte limit. Private requests and answers keep their own limits. The coordinator reports when a connection exhausts its allowance. A failed search with skipped questions does not establish that a fitting layout is impossible.

Both models limit requests to the current offer, split large inventories across bounded messages and cache raw measurements only for this connection. A worker checks that the approved layers, owner, helper group, counts and digests match a quote before adding sets to its list. The coordinator receives the quoted costs. The two variables name one calibration and list per process, so use separate settings when switching models.

## A layer between two machines (experimental)

Two neighbouring worker machines can share the first layer of the second one. The second machine owns the layer. The first machine holds some of its experts on its last card and sends their results right behind the ordinary data of each batch, on the direct link of the two. **So far this works for Flash with a fixed route, on AMD cards. No complete session has run with it yet, so nothing is known about its speed.**

Use `"version": 2` and add `toSite` to the move. `site` and `from` are the owner, `toSite` and `to` the last card of the machine right before it:

```json
{"site":"second","from":"Vulkan0","toSite":"first","to":"Vulkan3","layer":12,"experts":128,"set":"…"}
```

- Both machines need the same set with the same key in their private list. Hand it over yourself, over a channel that you trust. The two then know the numbers, nobody else does.
- The first machine also needs the shared layer file. The planner charges an uncached file against its download budget and reserves space for its router and input buffers in addition to the expert pool and the 512 MiB safety margin.
- The coordinator and both machines start with `--peer-links`, and every link uses `float32`. If the direct link fails, the session stops before the first batch. The shared products stay on the direct link. If the link breaks mid-request, the request fails. A new request negotiates the direct link again, without replaying a partially applied batch.
- The coordinator's own card can't share a layer this way yet, and neither can Nano.
- Messages are padded to a multiple of 16 products (`bucket16`). `"padding": "none"` in the move turns that off for comparisons. It saves some traffic, but then the size of every message tells an observer of the link how many of the shared experts a batch used.
- A machine in the middle can share its first layer with the machine before and hold experts for the machine after it.
- A layer can have experts on the machine before and on other cards of its owner at the same time, 480 in all.

The first machine sees which of its experts a batch uses, and the second machine gets the whole choice of the layer, as it does anyway. The shared report separates ordinary activation bytes from rounded border bytes by phase and direction. When the prompt boundary is unavailable the phase is `unknown`. Timing totals cover routing and expert work at the sender and waiting at the receiver. They can overlap with other work. Both participants are excluded from ordinary layer-price calibration. With exact sizes and the prompt, others could work out which experts the first machine holds.

## What each machine checks

- Every site checks the finished layout itself against the inventory that it offered: its own cards, `--vram-limit`, free memory, context and room for downloads. A layout that exceeds one of them, or names a card that wasn't offered, is refused before anything loads. The coordinator can't raise a limit.
- Memory counts as for shared lists: the bytes of the experts move from the owner to the helper, each pair takes 16 MiB at both ends, and 512 MiB stay free on every card that takes part.
- The owning machine looks up each digest in its private list. The model, the layer and the number of experts must match, and no expert may appear twice in a layer.
- It then gives the numbers to its own worker with the same approval as for shared lists. The worker compares every number before it opens a card.

## What others learn

| | owning machine | coordinator | other sites |
| --- | --- | --- | --- |
| Expert numbers and key | yes | no | no |
| Which cards share a layer, how many experts, bytes | yes | yes | yes, in shared reports |
| Digest of the selected set | yes | yes | Flash assignment only |
| Counts per expert | yes | no | no |
| Times per layer and split (automatic placement only) | yes | yes | no |

The digest is HMAC-SHA256 over the model, layer and expert numbers. The digest alone does not let another site verify a guess without the key. It is stable under that key, so a site that sees two assignments can recognize a repeated set. Shared reports and printed plans omit individual set digests. The route fingerprint remains part of approval.

Owner and helper are two cards of one machine today, so one file is enough. If a helper in another machine of the same local network becomes possible, only those two machines would exchange the numbers and a key of their own, over their direct encrypted link. Everyone else would still see just the digest.

The route includes set sizes for memory checks. Timings and prices can reveal information about use. Multiple helper groups can reveal cumulative prices in steps of 64 experts even with only four allowed individual sizes. The coordinator can request up to 2,400 different splits per connection.

Keep private profiles and settings in an account-only directory as well. The list-file checks do not cover these inputs. On macOS also check inherited access rules. A saved list currently does not distinguish sets retained by automatic placement from ones entered by the operator. A later fixed route can reuse saved sets on other compatible helpers. Use separate files for automatic and fixed sessions, and limit participation to coordinators you trust with that choice.

While `MOENET_EXPERT_PRIVATE` is set, `MOENET_EXPERT_SHARE=1` alone does not send counts per expert. That needs `MOENET_EXPERT_SHARE_PRIVATE=1` as well, and gives away much of what the digest hides.

The shared run report lists every fixed split with its layer, both cards, the number of experts, the bytes, how the experts were chosen, and whether both cards use the same arithmetic. It holds no expert numbers, for shared lists either. Keep the separate coordinator output from `flash auto --out` private. Its `automaticRoute` preserves the approved assignment, including the set digests needed to reproduce it.
