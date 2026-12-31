# One file per routed layer

The model used to be cut into four segment files of seven routed layers. That made seven a hidden rule for placement. Now each of the 28 routed layers can have its own GGUF file. The [planner](hierarchical-placement.md) chooses consecutive cuts across the selected GPUs, limited by memory and speed. Layers on one GPU, and on one site, are always consecutive.

The four segment files keep working. Sessions with releases up to alpha.12 use them unchanged.

## The files

| File | Contents |
|---|---|
| `layer-01.gguf` to `layer-28.gguf` | One routed layer each, with the dense block that follows it, if any |
| `spine.gguf` | Coordinator only: blocks 0–2, 38 and 39, embeddings and output. Unchanged |
| `nano-tail-….gguf` | Blocks 38 and 39 for `--return head`. Unchanged. MXFP4 profiles only |
| `layers.json` | Names, sizes, blocks and SHA-256 of the files above |

A dense block belongs to the routed layer before it: 5 with 6, 10 with 11, 15 with 16, 20 with 21, 25 with 26, 30 with 31 and 34 with 35. The other 21 files hold one block. A cut is therefore always between two files, and the GPU that takes a routed layer also takes the dense block behind it, as before.

| File | Blocks | File | Blocks | File | Blocks | File | Blocks |
|---|---|---|---|---|---|---|---|
| 01 | 3 | 08 | 12 | 15 | 20, 21 | 22 | 29 |
| 02 | 4 | 09 | 13 | 16 | 22 | 23 | 30, 31 |
| 03 | 5, 6 | 10 | 14 | 17 | 23 | 24 | 32 |
| 04 | 7 | 11 | 15, 16 | 18 | 24 | 25 | 33 |
| 05 | 8 | 12 | 17 | 19 | 25, 26 | 26 | 34, 35 |
| 06 | 9 | 13 | 18 | 20 | 27 | 27 | 36 |
| 07 | 10, 11 | 14 | 19 | 21 | 28 | 28 | 37 |

Splitting copies bytes. No tensor is converted or rounded. Each file repeats the metadata of its segment file, about 19 MB with the tokenizer, so a set is about 0.46 GB larger than the four segments.

| Profile | 28 layer files, bytes | One file, bytes |
|---|---:|---:|
| `iq2` | 25,902,076,480 | 798,404,000–1,110,274,016 |
| `mxfp4`, `mxfp4-q8` | 51,539,466,336 | 1,799,095,744–1,900,091,456 |

## Make them from the segment files

You need the four segment files of one profile and free space for the set. The command names the space it needs before it starts. It uses little memory and does not change the segment files.

~~~sh
./moenet layers split --profile mxfp4 --from DIR
./moenet layers verify --profile mxfp4 --dir DIR
~~~

On Windows use `.\moenet.cmd` instead of `./moenet`. The files go into the same folder, or into another one with `--dir`. That other folder also gets the spine, the tail and the license.

* Every segment file is hashed before use, and every layer file against a hash that is part of the release. Linux and Windows write the same bytes.
* A file gets its final name only when it is complete and correct. After an interruption run the same command again. It removes the unfinished file, checks the finished ones and writes the missing ones. Do not run it twice at once in the same folder.
* An existing file with other contents stops the command. Nothing is overwritten.

After `layers verify` you may delete `segment-0.gguf` to `segment-3.gguf` **if both sites use a release with layer files**. Keep them for sessions with older releases.

## Give each site only its layers

Once the coordinator has all 28 files, a new worker needs none. It registers as usual and gets the layers assigned to it, plus the tail for the MXFP4 profiles.

~~~sh
./moenet --join HOST --pin SHA256 --profile mxfp4 --linux-devices Vulkan0,Vulkan1,Vulkan2 --sync-only
~~~

| Option on `--join` or `--worker --sync-only` | The worker keeps |
|---|---|
| none | What the planner assigns from the free memory and speed of all GPUs, for 16,384 prompt and 4,096 output tokens |
| `--layers 15-28` | This range. It has to end at 28 unless the coordinator supports [more machines](more-machines.md) |
| `--full-cache`, after enrollment only | All 28, like `--layers 1-28`. The split can then move anywhere |

Files that are already there are checked and not sent again. More layers than the plan needs let the planner move the split between requests without another transfer. It only chooses splits that the files on both sites allow. A `--cache-only` start looks for the files by name and size and hashes a layer when a split first uses it.

### Steer the split

The planner rechecks free memory and uses available layer timings. On this branch [fully native sites](elastic-host.md) measure costs automatically, even when the enrolled GPU list is fixed. To move layers away from a GPU, lower its cap with `--vram-limit` on that site, for example `Vulkan0=28.5GB`. The coordinator logs the result as `Placement` and the worker as `Routed layers 12/16`.

### GPUs of different makes in one box

One worker site can use AMD, NVIDIA and Intel cards together. Select native workers for all of them. moenet matches each card's native device by PCI address, so the numbers in `Vulkan0,Vulkan1,...` may differ from those of HIP, CUDA or SYCL. The order in `--linux-devices` is the order in the chain. The last card also runs the tail.

~~~sh
./moenet inventory
./moenet --join HOST --pin SHA256 --profile mxfp4 --linux-devices Vulkan3,Vulkan2,Vulkan1 --vram-limit Vulkan1=29GB --sync-only
./moenet --worker --profile mxfp4 --backend native --cache-only --allow-inference --resident --tail
~~~

* A fixed GPU list is part of the signed registration. Give each fixed selection its own `--state` folder. For changes between requests on one Linux host, see [automatic discovery](elastic-host.md).
* Fully native sites measure layer times on both hosts. Use `--layer-ms` on the server or a fixed worker only to override its own measurements. For older peers without measurements, see the [first-prompt calibration procedure](elastic-host.md).
* The planner evens out the time per stage, which suits long prompts. Every extra card also adds a fixed time per round to the output. Leave out slow cards when output speed matters more.
* Different makes round differently in the last digits. Tokens can agree while the logit hashes differ.

### More GPUs on the coordinator

`--windows-device Vulkan0,Vulkan1` on `--server` gives the coordinator several GPUs. The first one also runs the decoder and the draft head. Manual site files use `"layerFiles": true` and `"windowsWorkers": ["Vulkan1"]`, with a `layerCounts` array that names every GPU in order. Both sites need the same settings.

The coordinator's site always runs the first layers. The last ones run on the worker's site, or on the last of [several machines](more-machines.md).

## All layers on one computer

`run --alone` keeps a Nano session on the GPUs of the computer that runs the server. No other machine takes part, not even a connected one, and the session itself opens no network connection. It needs at least two GPUs and all 28 layer files with their spine in the server's model folder. The first card also holds the decoder and the draft model.

```sh
./moenet --server --bind 127.0.0.1 --port 18442 --profile mxfp4 --model-dir MODELS \
  --backend native --coordinator-device Vulkan0,Vulkan1,Vulkan2
./moenet run --alone --tokens 16384 --output-tokens 1024 --out report.json
./moenet release alone
```

* The planner places whole layers by the same measured times and memory as for two sites. The layers stay loaded between requests, until `release alone` or five idle minutes. Rows, drafting, pipeline depth and `--return` work as usual.
* On Linux, neighbouring native workers use [shared memory](mistral-5-flash.md#hand-over-between-local-cards) as in every other session. Elsewhere they use pipes.
* You have to ask for it. Without `--alone` the server chooses among the connected machines as before.
* The placement isn't changed between requests, and layers with [experts on a second card](resident-experts.md) aren't supported yet. The command refuses to start on a server with `--resident-experts` or a private placement.
* The run report has one site and no links.

## Optional download

`layers fetch` gets files from an HTTPS address that you choose. It is never used on its own. The names and hashes come from the release, so a file with other contents is refused wherever it came from.

~~~sh
./moenet layers fetch --profile mxfp4 --dir DIR --url https://example.org/files/ --layers 15-28
~~~

## Older releases

| Coordinator | Worker | Session |
|---|---|---|
| New, segment files | Any | Four segment files, as before |
| New, all 28 layer files | New, layer files or an empty folder | Layer files |
| New, both sets | alpha.11 or alpha.12 | Four segment files |
| New, only layer files | alpha.11 or alpha.12 | Refused. The older worker prints `Unexpected coordinator or GPU assignment`. The reason is in the coordinator's log and in `list` |
| alpha.11 or alpha.12 | New, segment files | Four segment files |
| alpha.11 or alpha.12 | New, only layer files or more than two GPUs | Refused with the reason |

The log says which kind of file a session uses. The two sites compare the hash of the file index, the split and the site of every GPU before any model work starts.
