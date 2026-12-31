# Sessions with several machines

Nano and Flash share worker enrollment, the ordered relay, VRAM and machine selection rules, and the pipeline cost model. For Flash use [the outbound relay guide](mistral-5-flash.md#outbound-only-flash-relay). The commands, eight-card host limit, Nano file sync and optional direct links below apply to Nano.

Each active GPU must own a routed layer. The [hierarchical planner](hierarchical-placement.md) allows up to 28 active stages for Nano or 36 for Flash, including the coordinator. The coordinator runs the first layers and every other machine one consecutive range. A batch visits each machine once per round.

All machines connect to the coordinator, as before. It passes each machine's result on to the next one. No machine but the coordinator needs an open port. With [`--peer-links`](#direct-links-between-workers) neighbouring workers send their results to each other directly instead.

**Status.** The whole path, from joining to the lost connection of a machine, ran with the real model in three containers with one R9700 each, over simulated links. The coordinator was a Linux lab build there. Three separate computers and a Windows coordinator have not been tested yet.

## Start one

Every machine needs this version and [one file per layer](layer-files.md). Enroll each one in its own `--state` directory, approve it, and start it as a worker.

~~~sh
./moenet --worker --allow-inference --profile mxfp4
~~~

A worker started this way waits until the planner selects it before receiving any missing layers. To keep those layers resident, use `--cache-only --resident` on the next start. To enable shorter replies, first fetch the tail with `./moenet --worker --profile mxfp4 --sync-only --tail`, then add `--tail` alongside `--cache-only --resident` on the last machine. The replies of the last machine are then much smaller, but the planner can use only the layers that are already there.

Then start a run on the coordinator **without** a worker code. On Windows use `.\moenet.cmd`.

~~~sh
./moenet run --tokens 16384 --output-tokens 256 --out report.json
~~~

| Command | Meaning |
|---|---|
| `run` | Plans over all ready machines |
| `run --with CODE` | This machine has to take part. Repeat it for more machines |
| `run --without CODE` | This machine stays out. Repeatable |
| `run CODE` | A session with this machine alone, as before |

A worker with `--auto-gpus` cannot join a session of three or more. It works as the only other machine.

The first lines of the answer name the chain, the layers of each machine and the estimated speed. The estimate is rough until every card has a `--layer-ms` cost.

## How the machines are chosen

The planner asks each ready machine for its free memory right before the run. It uses the measured round trip and speed of each connection, and the link format of each. Up to five candidates, it tries every order. Nano uses subset search for six to eight candidates without peer samples. With larger rosters or six or more candidates with peer samples it retains a bounded selection of promising orders and layer cuts. It may miss a feasible order or a faster one. Each retained order uses the same detailed memory and layer timing checks.

* **A machine that only slows the output stays unused.** The answer says so in one line. Each further machine adds a full round trip to every round, because the coordinator passes the data on. A direct link makes that shorter. If one other machine can hold all remaining layers, that is usually faster.
* `--with` overrides this, but not the memory limit. If the layers do not fit, the run is refused and the message names the missing bytes of each GPU. Every machine stays ready.
* With relaying, the coordinator uploads each batch once per worker machine. This can limit prompt speed. Compatible MXFP4 internet links default to INT8. BF16 and INT8 both reduce bytes and round values. See [link formats](gpu-quickstart.md#local-networks-and-link-formats).

Use `--without` to exclude machines from an automatic run. Excluded machines receive no placement probes. A worker started with an explicit `--layers` range can only use the files it already has and that initial range.

A worker with a small GPU gets as many layers as its free memory allows. Limit it with `--vram-limit`. It only ever receives layers of its own range. Only the last machine needs the tail file for `--return head`.

## Direct links between workers

Without them, a result travels from one worker to the coordinator and from there to the next worker. With `--peer-links` it goes straight to the next worker. That saves up to one trip through the coordinator per round, and the coordinator's upload. Both paths preserve frame order. Rounding can change if the links negotiate different formats. The switch is off by default and has to be set by all three owners.

~~~sh
./moenet --server --peer-links ...                          # coordinator
./moenet --worker --allow-inference --profile mxfp4 --peer-links   # each enrolled worker
~~~

For a resident session with all required files already cached, add `--cache-only --resident` on each worker. Every direct link negotiates a format supported by both ends. Compatible internet links default to INT8. Local links, IQ2 and peers without INT8 support default to float32. Use `--lan-format float32 --wan-format float32` for a comparison without transport rounding.

The planner first chooses the machines and their order using the relay costs. Only adjacent workers in that order receive introductions. Before any layers load, they try the following paths and compare the measured direct connection with the relay. A failed warm-up falls back to the relay. If a named address can't be reached in either direction, each direction gets one more try, because a busy computer can miss the few seconds.

1. **IPv6**, if both have a public address.
2. **IPv4 through home routers.** Each worker opens a fresh port. The coordinator verifies the reported endpoint against a connection it observed from the enrolled worker for this attempt. Both workers then dial at the same moment. This can work without router changes. If they miss each other, for example because one computer was busy, they get one more try. Workers seen behind the same public IP, or both beside the coordinator on private addresses, may use their private addresses.
3. **An address that an owner named**: `--peer-address HOST:PORT` on a worker whose router forwards that port to it. `--peer-listen HOST:PORT` is the local side, if it differs. The port is open only while the machines are being connected, for a few seconds. Private destinations are restricted to peers seen on the same public IP or both on private addresses.
4. **The coordinator passes the data on**, as without the switch. If one router uses a new public port for every destination, only way 3 or the relay remains.

The answer of `run` and the run report name the path of each hop, and the reason if it is the relay. The path does not change during a session. If a direct link is lost, the session ends like after any lost connection.

**What the other owner learns.** A neighbour can learn your public address, your private one on a shared network, and what you put into `--peer-address`, even if the relay wins. A shared public IP can represent several homes. The coordinator receives the private address during the IPv4 check. Reports omit the addresses.

**Security.** Each worker makes a new key and certificate for every session. The coordinator hands over only the certificates on the enrolled connections. Private keys stay on their owners' machines. Each side accepts only the introduced certificate for this session. A direct link carries results between layers and nothing else: no commands, files or tokens. Enable this with a coordinator and workers you trust. The coordinator chooses whom each worker dials. Neighbours receive the intermediate model values in plaintext after TLS decryption.

**Status.** Tested with stand-in GPUs across simulated home routers, and with the real model in three containers on one computer without routers. Windows loopback tests also cover direct links, relay fallback and disconnects with simulated GPUs. Separate homes, physical routers and a Windows coordinator driving multiple remote GPU hosts remain unverified.

### Check two computers first

`tools/link-check.mjs` finds out in about two minutes whether two computers can connect directly. It needs Node 22 or newer (moenet's own `bin` folder has it), but no model and no GPU.

1. Where a TCP port is open, for example on the coordinator's computer while moenet is stopped:

       .\bin\node.exe tools\link-check.mjs meet 18442

   It prints a one-time phrase. On Linux use `./bin/node tools/link-check.mjs meet 18442`.
2. On **both** computers, with the public address of step 1:

       .\bin\node.exe tools\link-check.mjs go HOST 18442 PHRASE

   If Windows asks about network access for Node, allow it for the network you are on. Note whether it asked.
3. Each computer prints lines between two `----` marks. They contain no address and no name. Send both blocks back, and nothing outside the marks.

The two computers must be in different homes. Step 1 may run on neither of them, or the results say little about the routers.

## During a session

* Resident machines keep their weights for the next request. To change the machines, `release` one of them, which releases all.
* If one machine fails, disconnects or is silent for 15 seconds, the request ends for all of them. The others get the run report, which names the site that failed. Start the workers again for the next run.
* The run report has a part for every site and the same content everywhere.
* Two connected machines that offer the same GPU are refused on Linux, for example two containers that share a card.

A worker from an earlier release, or one with the four segment files, can still be the single other machine of a session. It cannot join a longer chain.
