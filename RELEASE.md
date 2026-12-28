# Moenet v0.1.0-alpha.1

Experimental source release for a two-site Mistral 5 Nano trial. The target topology is a Windows GeForce RTX 5090 with a Linux Radeon AI PRO R9700. The direct chain assigns 14 routed layers to each card. Both operators must be trusted. The host stages residuals for mutually authenticated TLS connections.

## Included

* Windows and Linux build scripts, a Vulkan inventory utility, role configurations and a memory and traffic planner.
* A strict mode that rejects CPU model operations during graph scheduling, with host-side I/O, orchestration and token decisions.
* The [two-site runbook](docs/gpu-sites.md), [Linux build guide](docs/linux-vulkan.md), [native CPU evidence](results/native-stages.md) and offline regression tests.

## Validation boundary

Full-model CPU inference matched the native Windows and WSL2 chain on 16,384 input tokens, all 256 prefix checks and all 16 generated token and logit comparisons. The Windows build and GPU inventory ran locally. Linux Vulkan configuration passed in Ubuntu. The Linux Vulkan build has not been linked on the target system. The live two-GPU route, full-window memory fit and million-token parity are unverified.

The full-window target is 1,048,560 input tokens plus 16 output positions. Tokenization passed for this fixture and for exactly 1,000,000 input tokens. A full-window prefill is estimated to transfer 72.01 GiB of raw application traffic across both directions. No performance claims are made.

## Packages

Both source archives contain the same revision. Use the ZIP on Windows or the compressed tar archive on Linux. Check the selected file against `SHA256SUMS`. The archives exclude GGUF files, binaries, drivers and TLS secrets. Project code is under MIT. The [model and dependency notices](THIRD_PARTY_NOTICES.md) apply separately.

Run `npm run native:stage:check` and `npm run gpu:plan` from the extracted source with Node 22.21.1 or newer compatible 22.x. No model load or listener is required. For maintainers, `node tools/package-release.mjs v0.1.0-alpha.1` creates both packages and the checksum file under a new local `dist` directory from the Git tag.
