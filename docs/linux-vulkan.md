# Linux workers for one or two Radeon AI PRO R9700 GPUs

For a prebuilt Linux worker use the [registration quickstart](gpu-quickstart.md). No build toolchain is required. The Linux package also supports `--server` for enrollment and layer distribution.

## Building from source

Use this on the remote Linux host with the same Moenet source revision as the Windows RTX 5090 coordinator. The segment worker uses the GGML Vulkan backend. No model weights or TLS credentials are bundled with the source. This procedure builds the Linux worker only.

## Host prerequisites

* x86-64 Linux with AVX2, FMA, F16C and BMI2. The pinned build includes CPU code for host-side work even when model operations target Vulkan.
* A Linux Vulkan driver for the Radeon and permission for the worker account to use that device. Check `vulkaninfo --summary` under the same account and environment that will run the workers. Confirm the physical card, a discrete GPU, Vulkan 1.2 or newer, and the intended driver. A software renderer cannot validate this trial.
* Node.js 22 or newer, Bash, GNU utilities, curl, Git, Python 3, CMake 3.22.1 or newer, Ninja, a C++17 compiler with OpenMP and Vulkan development headers including `vulkan/vulkan.hpp` and the Vulkan loader library.

On Ubuntu, an administrator can install the build tools with the following command. Install a GPU driver appropriate for the actual distribution and card separately.

~~~bash
sudo apt-get install build-essential cmake ninja-build git curl ca-certificates python3 libvulkan-dev vulkan-tools
node --version
vulkaninfo --summary
~~~

## Build from the repository root

If `.cache/llama-src-b13735.tar.gz` is absent, either copy the pinned archive from the Windows build or fetch it directly. The following commands create a new file only when the archive is missing.

~~~bash
set -eu
mkdir -p .cache
archive=.cache/llama-src-b13735.tar.gz
if [ ! -f "$archive" ]; then
    curl -fL --retry 2 -o "$archive.partial" https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13735
    echo "cd90709e82c94df2d7499e7fd6fec15b5f4e5025eda783f79bbd0e739aa78430  $archive.partial" | sha256sum -c -
    mv "$archive.partial" "$archive"
fi
JOBS=1 bash runtime/wan/build-wsl.sh --vulkan --configure-only
~~~

The [build script](../runtime/wan/build-wsl.sh) verifies the archive checksum on every invocation. It applies the same pinned graph, loader and memory patches as Windows, then adapts the local copy for Linux pipes and Linux build targets. Configuration checks CMake dependencies without compiling the worker or running inference.

The full build needs network access on a fresh machine for the Shaderc, glslang, SPIRV-Tools and SPIRV-Headers source archives. The pinned GGML tree supplies their URLs and SHA-256 hashes in `ggml/src/ggml-vulkan/cmake/shaderc/sources.json`. Keep `JOBS=1` to limit parallel compilation. Run the following as the worker account.

~~~bash
JOBS=1 bash runtime/wan/build-wsl.sh --vulkan
root="$HOME/.cache/moenet-phase0-vulkan"
grep -Fx 'GGML_VULKAN:BOOL=ON' "$root/build/CMakeCache.txt"
test -x "$root/build/bin/moenet-segment"
"$root/build/bin/moenet-vulkan-info"
~~~

Repeat the build script after updating Moenet. It manages the patched CMake target list during the build. Omitting `--vulkan` builds the existing CPU worker under `$HOME/.cache/moenet-phase0` instead. The [Linux launcher](../runtime/wan/transport.mjs) uses these distinct locations. A service with a different home directory must build under its own account.

## Preparing a Linux worker for binary packaging

Adaptive drafting requires a segment binary that can roll back seven proposals. Head returns require a new worker even when upgrading from alpha.10. After the Vulkan build, stage the two executables in the packaging checkout. Run these commands from its repository root on Linux or WSL.

~~~bash
root="$HOME/.cache/moenet-phase0-vulkan/build/bin"
out=.cache/linux-bundle-return
mkdir -p "$out"
for f in moenet-segment moenet-vulkan-info; do
    # Package the exact binaries produced by CMake. Stripping changes the pins.
    cp "$root/$f" "$out/$f"
    sha256sum "$out/$f"
done
~~~

The native HIP worker has [its own container build](native-backends.md#release-files), which needs no GPU and gives the same bytes on every machine.

The release packager checks both files against the reviewed digests in [package-binaries.py](../tools/package-binaries.py). A different toolchain can produce different bytes. Rebuild the Windows decoder, worker and `llama.dll` together with `runtime/wan/build.ps1`. Verify the staged tree with `python tools/package-binaries.py --preview` on Windows before tagging a release.

## Before a remote session

1. Identify the Radeon in the [inventory helper](../runtime/wan/vulkan-info.cpp) output. The helper loads no model. Its JSON lists GGML device IDs, descriptions, device types, optional PCI addresses and memory estimates in bytes. Exit code 2 means GGML enumerated no discrete Vulkan GPU. Confirm a hardware device whose name contains `R9700` and whose type is `GPU`. A driver without memory budget support may report all device memory as free. Confirm actual headroom separately.
2. Select the [one-GPU config](../examples/gpu-linux.json) or [two-GPU config](../examples/gpu-linux-2gpu.json) and its matching Windows example from the [two-site runbook](gpu-sites.md). Use `linuxDevices` in execution order. For two GPUs, confirm the driver supports `VK_EXT_pci_bus_info` and the inventory lists distinct physical device IDs as well as distinct Vulkan indices. Clear unintended `GGML_DISABLE_VULKAN` or `GGML_VK_VISIBLE_DEVICES` overrides before inventory and launch.
3. Place the original V4 manifest, `segment-2.gguf` and `segment-3.gguf` in `dir`. W1 owns both files with one card. With two cards W1 owns segment 2 and W2 owns segment 3. Set `network.linux.bind` to the local private IP and port. Put the hostname or IP and port reachable from Windows in `network.linux.advertise`. Only the site process needs a certificate and listener. It connects to the workers through local pipes. Follow the [certificate and launch instructions](gpu-sites.md#private-network-and-certificates). Run one Linux command for either layout.
4. Treat backend discovery, successful loading, GPU placement of every model operation, and end-to-end parity as separate checks. Vulkan support alone cannot establish any given model's operator placement or memory fit. The chain transports residuals through host buffers and authenticated sockets. Trusted operators can see these residuals.
5. A full window of 1,048,576 positions allows 1,048,560 prompt tokens and 16 generated tokens. A successful configure or short session provides no evidence of full-window inference. Check weights, state, compute buffers and driver overhead for each GPU separately before attempting that history.
