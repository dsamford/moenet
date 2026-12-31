# Private expert sets

A machine can keep chosen experts of its layers on a second card without telling anyone which ones. The choice comes from the prompts of its users, so the numbers say something about them. With a private set, the route names a keyed digest instead. The other machines still check the cards, the layers, the number of experts and the memory.

This is the form to use as soon as not every machine belongs to people you trust. The [shared lists](expert-pools.md) of `exact` send the numbers to the coordinator and, with Flash, to every site. The two forms can't be combined in one route. A private route never falls back to shared numbers: if something is missing, the session does not start.

Today this works for Flash, and for Nano with one worker machine and a fixed GPU list, with sets that you choose yourself. The placement of layers is part of the route. Nothing is optimized, and no price is estimated.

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

## What each machine checks

- Every site checks the finished layout itself against the inventory that it offered: its own cards, `--vram-limit`, free memory, context and room for downloads. A layout that exceeds one of them, or names a card that wasn't offered, is refused before anything loads. The coordinator can't raise a limit.
- Memory counts as for shared lists: the bytes of the experts move from the owner to the helper, each pair takes 16 MiB at both ends, and 512 MiB stay free on every card that takes part.
- The owning machine looks up each digest in its private list. The model, the layer and the number of experts must match, and no expert may appear twice in a layer.
- It then gives the numbers to its own worker with the same approval as for shared lists. The worker compares every number before it opens a card.

## What others learn

| | owning machine | coordinator | other sites |
| --- | --- | --- | --- |
| Expert numbers and key | yes | no | no |
| Which cards share a layer, how many experts, bytes, digest | yes | yes | yes (Flash) |
| Counts per expert | yes | no | no |

The digest is HMAC-SHA256 over the model, the layer and the numbers. Without the key, guesses can't be tested. The same set under the same key gives the same digest, so others can see that a set was used again. Make a new file for a new key.

Owner and helper are two cards of one machine today, so one file is enough. If a helper in another machine of the same local network becomes possible, only those two machines would exchange the numbers and a key of their own, over their direct encrypted link. Everyone else would still see just the digest.

Two things remain visible. The number of experts is part of the route, because the memory check needs it. And the coordinator sees how long each machine takes for a batch, as in any session.

While `MOENET_EXPERT_PRIVATE` is set, `MOENET_EXPERT_SHARE=1` alone does not send counts per expert. That needs `MOENET_EXPERT_SHARE_PRIVATE=1` as well, and gives away much of what the digest hides.

The run report lists every fixed split with its layer, both cards, the number of experts, the bytes, how the experts were chosen, and whether both cards use the same arithmetic. It holds no expert numbers, for shared lists either.
