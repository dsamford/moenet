# Moenet v0.1.0-alpha.2

The Mistral 5 Nano GPU trial now uses **one TCP port on Linux and one bidirectional mTLS connection**. Windows initiates the session. Workers on the same host use local pipes for all residual transfers.

## Deployment changes

* One Windows RTX 5090 worker loads segments 0 and 1. The coordinator runs separately on that GPU. One Linux R9700 worker can load segments 2 and 3, or two R9700 workers can each load one. Both layouts cover all 28 routed layers with the original V4 files.
* Set `network.linux.bind` to the local listener IP and port. Set `network.linux.advertise` to the hostname or IP and port reachable from Windows. Optional `network.windows.bind` controls the outbound source. Adding a second Linux GPU needs no new listener.
* Rebuild both native targets. Replace alpha.1 configurations and per-worker credentials with the paired examples and two site certificates in the [deployment guide](docs/gpu-sites.md). See the [Linux build instructions](docs/linux-vulkan.md) for the dual-card inventory check.
* Preview the configuration with `node tools/gpu-sites.mjs --describe --config examples/gpu-windows.json --tokens 16384`. The planner estimates memory per GPU. The handshake rejects inconsistent assignments, stages and model hashes.

## Validation

Loopback tests exercised both worker layouts with simulated GPU computation, local IPC, DNS, port forwarding and a single authenticated session. The Windows build, RTX 5090 inventory and WSL Linux CPU build passed. A native Windows pipe client exchanged three eight-row frames with a WSL Linux listener for each layout using simulated layer outputs. The [16,384-token parity evidence](results/native-stages.md) covers the earlier CPU route. Live Linux Vulkan execution, mixed-GPU parity and full-window memory fit remain unverified.

The full-window target is 1,048,560 input tokens and 16 generated positions. Estimated raw prefill traffic is 72.00 GiB across both directions. Both operators see plaintext residuals. Use trusted hosts and public test prompts.

## Packages

The ZIP and tar.gz archives contain the same tagged source. Verify your download against `SHA256SUMS`. The packages exclude model weights, compiled binaries, drivers and credentials. Project code is under MIT. The [model and dependency notices](THIRD_PARTY_NOTICES.md) apply separately.

Use Node 22.21.1 or a newer compatible 22.x release. Run `npm run native:stage:check` and `npm run gpu:plan` offline. Maintainers can reproduce both archives from the checked-out tag with `node tools/package-release.mjs v0.1.0-alpha.2`.
