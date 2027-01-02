# Start on Linux

64-bit Intel or AMD, glibc 2.39 or later (Ubuntu 24.04). AMD cards need the ROCm 10.1 runtime, NVIDIA cards a recent driver. You need no compiler or Node.

`moenet-net` connects computers, `moenet-gpu` calculates, and `moenet-check` tests `moenet-net` on this computer without a card or model.

## 1. Check

```
sha256sum -c SHA256SUMS
./moenet-check
./moenet-gpu probe hip 0     # or: cuda 0
```

In a container on a computer with several AMD cards: AMD's runtime opens every AMD card that the kernel lists before it chooses one. Docker hides the cards that you don't pass in. Rootless Podman can't, and the probe then says `hipErrorNoDevice`. Pass in the render nodes of all AMD cards and choose one with `ROCR_VISIBLE_DEVICES=GPU-` followed by the content of `/sys/class/drm/renderD128/device/unique_id` (your card's number). `moenet-gpu` calculates only on that card.

Compare the hash of `SHA256SUMS` with the one that the sender gives you elsewhere. The check takes about a minute and ends with `ALL PASSED`.

## 2. Join a coordinator

```
./moenet-net join --state ~/.moenet --server HOST:18442 --pin PIN --name NAME --devices gpu0
```

If you already work for this coordinator with the older moenet program, skip this and use its `--state` folder below.

Compare the code that it prints with the coordinator's owner. Then write your limits into an offer and wait for sessions. No port has to be open:

```
./moenet-net work --state ~/.moenet --offer OFFER.json
```

## 3. Stop

Press Ctrl-C once and wait. A card finishes its batch first. Never end `moenet-gpu` with `kill -9` while it calculates.

More, also about the offer: `rust-port/controller/README.md` at the commit in `VERSION.txt`.
