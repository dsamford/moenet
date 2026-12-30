# Fetch model files from a worker

Moenet normally sends model files from the coordinator to its workers. `fetch` goes the other way: the coordinator gets files that only an enrolled worker has. Both owners take part. The worker's owner shares one folder, and the coordinator's owner asks for the files.

On the worker, already enrolled with this coordinator:

```sh
./moenet --worker --share-model DIR
```

On the coordinator, with its server running, in a second terminal:

```powershell
.\moenet.cmd fetch CODE --model flash --parts all --model-dir D:\models\flash
```

`CODE` is the 16-character worker code that `list` shows. `list` also names what each worker shares.

| Option | Meaning |
| --- | --- |
| `--model` | `flash`, `iq2`, `mxfp4` or `mxfp4-q8`. The Nano models need [one file per layer](layer-files.md) on the worker. |
| `--parts` | `all` (default), or a list such as `spine,mtp,1-12,tail`. Layers count from 1. The license and the layout file always come along. |
| `--model-dir` | Destination on the coordinator. It needs a file system with hard links, such as NTFS. |
| `--max-mbps N` | Speed limit in Mbit/s. Each site can set its own, the lower one applies. |
| `--layout-sha256 HEX` | Another Flash split than the one pinned in this release. Give the same digest on both sites. |
| `--cancel` | `fetch CODE --cancel` stops the transfer and keeps what arrived. |

Files arrive in the order spine, MTP head, layers from the first one up, tail. The complete Flash model is 243 GB, about 2 hours at 265 Mbit/s. The command shows the speed and the remaining time. Ctrl+C ends only this display, because the transfer belongs to the server.

One connection fills a home link if the sender's TCP buffer is large enough. Linux allows 4 MB by default. On a simulated link with 42 ms and 265 Mbit/s that gave 208 Mbit/s with BBR and 228 with CUBIC, and 16 MB gave 246 with either, close to all the link can carry. The worker's owner can raise the limit until the next restart:

```sh
sudo sysctl -w net.ipv4.tcp_wmem="4096 16384 16777216"
```

## Interruptions

- A lost connection, or a restart of either side, continues the same file. The worker dials again by itself, and the server keeps the unfinished job in its state directory. After a crash up to 512 MiB are fetched again, because the end of a partial file may not have reached the disk.
- A session has priority. The transfer pauses as soon as a run starts, with at most 16 MiB still on the way, and goes on once the session is idle or released.
- Every file is read back from disk and compared with its pinned SHA-256 before it gets its final name. Until then it is called `FILE.partial`. Verified files keep a receipt in the state directory, so a later `fetch` doesn't hash them again unless they changed.
- The space for everything that is still missing, plus 1 GiB, must be free at the start.

## What each side can and cannot do

The transfer uses the certificates and the port of the enrollment, on a connection of its own, so the worker can serve inference at the same time from another terminal. Sharing is off by default and ends with the program.

The coordinator can only ask for ranges of files in a layout whose digest both sites know. It never sends a path, and the worker refuses everything else in the folder, links included. The worker cannot start a transfer or choose a name or place on the coordinator. Names that mean something special on Windows are refused.

## Messages

The connection has its own TLS protocol name, `moenet-share/1`. Messages have a 4-byte big-endian length and JSON, like the registration. After the offer `{id,share:1,models}` and the answer `{accepted:true}`, the receiver asks and the sender answers in order:

| Question | Answer |
| --- | --- |
| `{open:SHA256}` selects a layout | `{layout:TEXT,have:[INDEX,...]}`, without `layout` for a Nano model |
| `{file:INDEX,from:OFFSET,bytes:N}`, N at most 1 MiB, up to 16 at a time | exactly N raw bytes of that file in the open layout |
| `{beat:1}`, every 20 s while nothing else is asked | `{beat:1}` |
| `{done:1}` ends the exchange cleanly | `{done:1}`, after which either side may close or reuse the connection |

`open`, `beat` and `done` are sent only when no bytes are outstanding. Either side gives up after 3 minutes of silence. The exchange itself works in both directions, whichever end opened the TLS connection.

A coordinator without this feature refuses the connection. Ordinary sessions between old and new releases don't change.
