# Sessions with several machines

A session can use the coordinator and up to eight other machines, each with one to eight GPUs. The coordinator runs the first layers and every other machine one consecutive range. A batch visits each machine once per round.

All machines connect to the coordinator, as before. It passes each machine's result on to the next one. The machines never connect to each other and need no open port.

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

The planner asks each ready machine for its free memory right before the run. It uses the measured round trip and speed of each connection, and the link format of each. Up to five candidates, it tries every order. With six to eight candidates, it tracks which layers each subset can cover and keeps promising orders ending at each machine. This preserves feasible splits while bounding planning time. It may miss a faster order. Each retained order uses the same detailed memory and layer timing checks.

* **A machine that only slows the output stays unused.** The answer says so in one line. Each further machine adds a full round trip to every round, because the coordinator passes the data on. If one other machine can hold all remaining layers, that is usually faster.
* `--with` overrides this, but not the memory limit. If the layers do not fit, the run is refused and the message names the missing bytes of each GPU. Every machine stays ready.
* The coordinator sends each prompt batch once per machine, so its upload speed limits long prompts sooner. `--wan-format bf16` or `--wan-format int8` sends less. Both change values slightly. See [link formats](gpu-quickstart.md#local-networks-and-link-formats).

Use `--without` to narrow the candidate list to eight machines if more are ready. Excluded machines receive no placement probes. A worker started with an explicit `--layers` range can only use the files it already has and that initial range.

A worker with a small GPU gets as many layers as its free memory allows. Limit it with `--vram-limit`. It only ever receives layers of its own range. Only the last machine needs the tail file for `--return head`.

## During a session

* Resident machines keep their weights for the next request. To change the machines, `release` one of them, which releases all.
* If one machine fails, disconnects or is silent for 15 seconds, the request ends for all of them. The others get the run report, which names the site that failed. Start the workers again for the next run.
* The run report has a part for every site and the same content everywhere.
* Two connected machines that offer the same GPU are refused on Linux, for example two containers that share a card.

A worker from an earlier release, or one with the four segment files, can still be the single other machine of a session. It cannot join a longer chain.
