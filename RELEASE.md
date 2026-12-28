# Moenet v0.1.0-alpha.3

Download **moenet-v0.1.0-alpha.3-windows-x64.zip** for the RTX 5090 machine and **moenet-v0.1.0-alpha.3-linux-x64.tar.gz** for one or two Radeon AI PRO R9700 GPUs. Check each download against `SHA256SUMS` and follow the [quickstart](docs/gpu-quickstart.md). Node.js is included. No local compilation is required.

## Registration

* Run `.\moenet.cmd --server --bind 0.0.0.0 --port 18442` on Windows. Only this host needs an inbound TCP port. Linux initiates both enrollment and subsequent connections.
* Pass the worker operator the server hostname and certificate pin. Join with `./moenet --join HOST --port 18442 --pin SERVER_PIN --sync-only`.
* Watch requests with `.\moenet.cmd watch`. Compare the displayed code with the operator, then run `.\moenet.cmd approve CODE`. Denial and revocation are supported. Private keys stay on the owning host.
* Approved workers automatically retrieve the V4 manifest, required notice and two Linux GGUF segments. Interrupted downloads resume. Matching local shards are reused. Registration and sync require no idle GPU.
* Both builds include the registration server. The strict inference experiment still uses the Windows decoder. The original manual deployment and offline enrollment remain available.

## Verification and limits

Both prebuilt packages passed extraction and inventory checks. In a Windows and WSL test, registration, operator approval, reuse of 12,111,876,352 bytes of cached model files and revocation succeeded. Smaller synthetic transfers exercised resume, corruption checks and the handoff to an inference session. These checks used one physical machine. The remote Radeon, public WAN route, live mixed-GPU parity and million-token run remain unverified.

Treat both operators as trusted. They can see intermediate activations. Approve transfers only to authorized recipients. The public archives include no weights, site identities or drivers. See the [model and dependency notices](THIRD_PARTY_NOTICES.md). The project is MIT licensed.
