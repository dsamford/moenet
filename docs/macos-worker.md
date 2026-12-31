# A worker on a Mac

A Mac with Apple Silicon can run routed layers on its GPU with Metal. It is a **worker only**: it dials out to the coordinator, so it needs no open port. The decoder and the draft model need another machine.

> **Experimental.** The self-test passes on an M5 Max and an M4 with all three paths. One Flash session with an M5 Max as one of four homes has run. Stop at the first error. Review the log for private details before sharing it.

## What you need

| | |
|---|---|
| Mac | Apple Silicon, macOS 14 or newer. Not an Intel Mac. Tested on macOS 26.6 and 27.0 |
| Tools | The Command Line Tools (`xcode-select --install`). Xcode is not needed. The oldest SDK tested is 15.2 |
| Node.js | 22 or newer for arm64. The build script can fetch the official one into the source folder, without sudo |
| Disk | A few GB for source and build, then about 1.8 to 1.9 GB for each Nano layer and 0.3 GB for the tail. A Flash layer has about 6 GB |
| Memory | Shared with everything else on the Mac, see [below](#how-much-memory-moenet-uses) |

On a laptop, connect mains power and leave the lid open. `--join`, `--worker`, `flash connect` and `flash run` start `caffeinate`, which prevents idle sleep until the command ends. A closed lid or an empty battery still ends the session.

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

The worker reports its opening path when connecting. During warm-up it times the paths that passed the bitwise check on its own layers. The local `MOENET_GPU_KERNELS` line shows the selection for each batch width or the reason for a fixed fallback. Placement measures generated layers under the same policy and keeps separate cached timings for fixed and automatic mode. To keep one path throughout, set `MOENET_GPU_FIXED_PATH=1` before starting the worker.

Then test every advertised kernel path on small and full-size synthetic Nano layers. This needs no model files and can take several minutes.

~~~sh
sh runtime/backend/metal/check-mac.sh "$PWD/.cache/macos-check"
~~~

The script builds in a separate directory. If a path is missing, the script prints the reason. Check the individual path results in `metal-small.txt` and `metal-full.txt` inside `metal-check.tar.gz`. Inspect the archive and inventory for private details before sharing. Flash requires the separate check below.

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

For a Flash trial, skip the Nano enrollment and layer download in section 2. Check out the coordinator's exact commit from main before building and run section 1 first. Use a separate state directory and an empty or reusable model cache. These commands create local settings and test the installed worker on generated Nano and Flash layers.

~~~sh
set -eu
umask 077
STATE="$HOME/.local/share/moenet/flash-mac"
MODEL="$HOME/.cache/moenet/flash-mac"
mkdir -p "$STATE" "$MODEL"
df -h "$MODEL"
node -e 'console.log(JSON.stringify({site:"mac",coordinator:false,devices:["Vulkan0"],bin:require("node:path").resolve(".cache/macos-native")}))' > "$STATE/local.json"
node tools/gpu-cli.mjs flash qualify "$STATE/local.json" --state "$STATE" --pci metal:0
~~~

Wait for `passed: true` with both profiles. A Mac uses `metal:0` as the hardware identity for the `Vulkan0` protocol slot and hosts whole routed groups. The worker rechecks its memory and cached qualification before joining. A driver or binary change requires requalification.

### Four-site trial

Set `HOST` and `PIN` from the coordinator's private invitation. Run the command below once after successful qualification. For an existing Flash enrollment omit `--join`, `--pin`, `--port` and `--hostname`. No inbound forwarding or manual route file is required.

~~~sh
node tools/gpu-cli.mjs flash connect --site mac --state "$STATE" --model-dir "$MODEL" \
  --devices Vulkan0 --peer-links --fetch-layers --join "$HOST" --port 18442 --hostname mac --pin "$PIN"
~~~

Confirm the hostname and approval code independently with the operator. Leave the worker connected. The Windows coordinator uses [automatic placement](flash-packages.md#automatic-placement) with `"include":["p620","mac","lab"]`. This requires both intermediates and keeps the complete model at the last site. Group counts follow available memory and cache space. Budget at least 7 GiB of free disk after building for one new group. Only missing assigned files are fetched from the pinned public source and all files are verified before use.

With `--peer-links`, all consenting participants can learn each other's addresses. Only consecutive layer owners forward activations. A failed introduction uses the coordinator relay. To inspect the shared timing report after the request, run `node tools/gpu-cli.mjs report --state "$STATE"`. Keep the state directory and local results private.

## How much memory moenet uses

GPU and processor share one memory. The free memory that the Mac announces is the smallest of:

1. what Metal recommends as the limit for the GPU,
2. what macOS can free at once (unused pages, cached files and discardable memory from `vm_stat`), less a reserve of 1/16 of the memory and at least 4 GiB,
3. your own limit, for example `--vram-limit Vulkan0=40GiB`.

It is read again before each session. Close large programs first, and set a limit if you want to keep working on the Mac.

## Speed and power

After loading, the worker times its kernels for a few seconds and takes the fastest for each batch size. While a request runs it also keeps the GPU
busy with a tiny task between batches, until 0.9 seconds after the last one. Otherwise macOS lowers the GPU's clock and every short batch takes up to three times as long.
That costs some power: about 3 W on an M4 MacBook Air and 20 to 23 W on an M5 Max. The worker leaves it out on battery power, in Low Power Mode and when the Mac is hot,
also if you unplug the Mac during a request. `MOENET_GPU_KEEP_AWAKE=0` turns it off everywhere, `1` keeps it on with battery power too, and `MOENET_GPU_FIXED_PATH=1` skips the timing. Set them before `moenet` starts. See [Metal backend](native-backends.md#metal-backend).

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
