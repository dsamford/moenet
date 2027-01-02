# Start on a Mac

> **Not tested on a Mac yet.** The code was type-checked for macOS, and parts of it ran with an emulated Metal. Stop at the first error and send it to us.

A Mac can take layers as a worker, or run the whole model alone if it has enough memory. You need:

- Apple Silicon with an M3 or newer. The engine refuses older GPUs. Kernels for the M5's matrix units need macOS 26.4.
- The Command Line Tools (`xcode-select --install`), not Xcode
- Rust 1.97.1 through [rustup](https://rustup.rs), which installs into your home folder
- About 2 GB of disk for the build, and the model file

## 1. Build and check

There are no finished programs for macOS. In Terminal, in the root of the checkout:

```sh
sh rust-port/package/build-macos.sh
cd .cache/macos
./moenet-check
```

The script writes these files and installs nothing:

| File | Purpose |
| --- | --- |
| `moenet-net` | Connects computers |
| `moenet-gpu` | Calculates |
| `moenet-check` | Tests `moenet-net` on this Mac, without a GPU or model |
| `VERSION.txt`, `SHA256SUMS` | What was built, and from which commit |

Its last line describes your GPU, with the `product` that you need below. The check takes about a minute and ends with `ALL PASSED`. Programs that you built yourself start without a question from macOS. Don't switch off Gatekeeper or System Integrity Protection.

**A longer test** of the GPU is [`first-session-macos.sh`](first-session-macos.sh). Part 1 tests the driver and single products, part 2 two layers of the model, with their speed. Its first lines say which files it needs and where. It writes one log to send us. To run it on a Mac without Rust, build on another one with `sh rust-port/package/build-macos.sh --tests` and copy the folder `.cache/macos` to `~/moenet-test/bin` with `scp`. A browser would mark the programs, and macOS would then refuse them.

## 2. Join a coordinator

```sh
./moenet-net join --state ~/.moenet --server HOST:18442 --pin PIN --name NAME --devices gpu0
```

Compare the code that it prints with the coordinator's owner. Then write `offer.json`:

```json
{"engine":{"file":"/Users/ME/moenet/.cache/macos/moenet-gpu","sha256":"..."},
 "model":{"file":"/Users/ME/models/nano.gguf","sha256":"..."},
 "device":{"backend":"metal","index":0,"product":"Apple M4","pci":"metal:0","budget_mib":14000},
 "capacity":32768,"available_mib":1024,"states_mib":512,"chats_mib":512}
```

`index` and `pci` are the same on every Mac. `shasum -a 256 FILE` prints the SHA-256. Then wait for sessions. No port has to be open:

```sh
./moenet-net work --state ~/.moenet --offer offer.json
```

It first tests your GPU against the processor, which takes a while. It repeats this only after an update of macOS, the programs or the model.

## 3. Memory

The GPU shares the memory with macOS and your programs. Before each session, moenet takes the smallest of these for the GPU:

- what Metal recommends, less what the program already uses
- what macOS can give at that moment, less 1/16 of the Mac's memory and at least 4 GiB. `available_mib`, `states_mib` and `chats_mib` also come off, because they use the same memory
- your limit, `budget_mib`

Close large programs first. If too little is left, the Mac gets fewer layers or none. For Nano, count about 1.8 GB per layer.

## 4. Sleep and power

Connect mains power and leave the lid open. During a session, moenet asks macOS not to fall asleep by itself. A closed lid, the Apple menu or a low battery still ends the session. The Mac can sleep while `work` only waits. It connects again after it wakes.

To keep the GPU fast, moenet gives it a tiny task in short pauses. That uses a few more watts, so it is off on battery, in Low Power Mode and when the Mac is hot. `MOENET_GPU_KEEP_AWAKE=0` turns it off everywhere.

## 5. The whole model on one Mac

`./moenet-gpu serve CONFIG.json` needs no second computer. [SERVICE.md](../SERVICE.md) describes the file. Its `device` has the same `backend`, `index`, `product` and `pci` as above. Nano needs about 60 GB for the GPU, so this works with 96 GB of memory or more.

## 6. Stop

Press Ctrl-C once and wait. The GPU finishes its batch first. Don't use `kill -9` or Force Quit while it calculates.

More, also about the offer: [the controller's README](../controller/README.md).
