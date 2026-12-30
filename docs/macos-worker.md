# A worker on a Mac

A Mac with Apple Silicon can run routed layers on its GPU with Metal. It is a **worker only**: it dials out to the coordinator, so it needs no open port. The decoder and the draft model need another machine.

> **Never run on a Mac.** The launcher was tested with stand-ins for the Mac's programs. The CPU reference and the self-test ran as arm64 Linux code in an emulator, and the same code compiles for macOS with a cross compiler. Everything below still has to prove itself on real hardware. Stop at the first error and send its text.

## What you need

| | |
|---|---|
| Mac | Apple Silicon, macOS 14 or newer. Not an Intel Mac |
| Tools | The Command Line Tools (`xcode-select --install`). Xcode is not needed |
| Node.js | 22 or newer for arm64. The build script can fetch the official one into the source folder, without sudo |
| Disk | A few GB for source and build, then about 1.8 to 1.9 GB for each Nano layer and 0.3 GB for the tail. A Flash layer has about 6 GB |
| Memory | Shared with everything else on the Mac, see [below](#how-much-memory-moenet-uses) |

On a laptop, connect mains power and leave the lid open. `--join`, `--worker` and `flash run` start `caffeinate`, which prevents idle sleep until the command ends. A closed lid or an empty battery still ends the session.

## 1. Build and test, without a network connection to anyone

Build on the Mac itself. Programs that were built locally carry no quarantine mark, so macOS runs them without questions. In Terminal:

~~~sh
git clone https://github.com/dsamford/moenet.git
cd moenet
NODE=1 bash runtime/backend/build-macos.sh
export PATH="$PWD/.cache/node/bin:$PATH"
node tools/gpu-cli.mjs inventory
~~~

* `NODE=1` downloads Node.js 22.23.2 from nodejs.org into `.cache/node` and stops if its SHA-256 is wrong. Leave it out if `node --version` already shows 22 or newer. The `export` line is for this Terminal window only.
* The programs go to `.cache/macos-native`. Metal compiles the kernels when a program opens the GPU, which can take a moment the first time.
* The script ends with a small self-test against the CPU reference. It must print `PASSED: 0 of ... checks failed`.

Then test all three kernel paths, small and at full size. This needs no model files and can take several minutes:

~~~sh
sh runtime/backend/metal/check-mac.sh "$PWD/.cache/macos-check"
~~~

It builds the programs again in that other folder and packs its output. Please send us the archive that it names and the output of `inventory`. Neither contains a serial number or an address.

## 2. Join with a few layers

Check the free space with `df -h .` first. The example takes the last four Nano layers, about 7.8 GB with the tail. The coordinator must use this release too, because an older one does not know the Metal worker, and it needs [layer files](layer-files.md).

~~~sh
node tools/gpu-cli.mjs --join HOST --pin SERVER_PIN --profile mxfp4 --layers 25-28 --sync-only
node tools/gpu-cli.mjs --worker --profile mxfp4 --cache-only --allow-inference --resident --tail
~~~

* Compare the approval code with the coordinator's owner over another channel before they approve it.
* `--backend` is not needed, a Mac always uses Metal. The GPU is called `Vulkan0` in all options and messages. That is only the name of the slot in the protocol.
* Before the first connection the worker runs the self-test at full size and remembers the result for this macOS version and this build. A failure keeps the GPU out.
* The transfer is refused at the start if the assigned files do not fit on the disk. An interrupted one continues with the same command.
* State goes to `~/.local/share/moenet`. It contains the worker's private key: do not share that folder.
* End the worker with Ctrl-C.

## 3. Flash

Flash uses the same connection. Test its kernels first, with a private `local.json` such as `{"site":"mac","coordinator":false,"devices":["Vulkan0"],"bin":"/absolute/path/to/moenet/.cache/macos-native"}`:

~~~sh
node tools/gpu-cli.mjs flash qualify local.json --state "$HOME/.local/share/moenet/trial" --pci metal:0
~~~

`metal:0` is the number of the GPU, because it has no PCI address. The rest is as in the [Flash guide](mistral-5-flash.md). The worker does not move single experts between GPUs.

## How much memory moenet uses

GPU and processor share one memory. The free memory that the Mac announces is the smallest of:

1. what Metal recommends as the limit for the GPU,
2. what macOS can free at once (unused pages, cached files and discardable memory from `vm_stat`), less a reserve of 1/16 of the memory and at least 4 GiB,
3. your own limit, for example `--vram-limit Vulkan0=40GiB`.

It is read again before each session. Close large programs first, and set a limit if you want to keep working on the Mac.

## A package from someone else

`node tools/package-macos.mjs` packs a finished build with Node.js for other Macs. It prints the SHA-256 of the archive. The programs have only a local signature, not one from a registered Apple developer, so a copy that came through a browser or a chat program is quarantined and macOS refuses to start it. Building it yourself avoids that. Otherwise:

1. Get the SHA-256 from the sender over another channel and compare it with `shasum -a 256 FILE`. Stop if it differs.
2. Unpack the archive and remove the mark from this one folder: `xattr -dr com.apple.quarantine FOLDER`.
3. Run `./moenet verify` in the folder, then `./moenet inventory`.

Do not switch off Gatekeeper or System Integrity Protection. Moenet needs neither.

## What is missing on a Mac

* No Vulkan worker and no `iq2` profile. Metal workers use `mxfp4` or `mxfp4-q8` with 8-bit inputs.
* The run report has no GPU temperature, clock, power or load, because macOS shows them only to an administrator. It names the platform `other`, which older sites accept.
* The report has no TCP counters and not the processor share of moenet alone.
