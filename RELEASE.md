# Moenet v0.1.0-alpha.12

Alpha.12 adds native CUDA workers on Windows and HIP workers on Linux. Each host selects its own backend. Vulkan remains the default. Native int8 uses the existing MXFP4 expert files. The Windows CUDA build includes an optional hardware NVFP4 path for RTX 50 cards. Keep both sites on the same model profile. IQ2 requires Vulkan.

[Windows x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.12/moenet-v0.1.0-alpha.12-windows-x64.zip) · [Linux x64](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.12/moenet-v0.1.0-alpha.12-linux-x64.tar.gz) · [SHA256SUMS](https://github.com/dsamford/moenet/releases/download/v0.1.0-alpha.12/SHA256SUMS) · [Setup and trial instructions](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-quickstart.md#start-a-native-session)

## Upgrade an enrolled two-card Linux site

Check the archive against SHA256SUMS. Extract into a new directory and use the same account, enrollment, cache and VRAM settings. Keep custom path options if present. The R9700s need the Vulkan driver, ROCm 10.1 runtime and access to the render devices and `/dev/kfd`. Check that both GPU PCI addresses match across the Vulkan and HIP inventories and that each HIP device offers `matrix`.

~~~sh
./moenet verify && ./moenet inventory
~~~

With both the public MXFP4 cache and the tail already present, leave one worker process running for the entire trial. The Windows coordinator selects the draft policy.

~~~sh
MOENET_GPU_TIMING=1 MOENET_GPU_REMOTE_TIMING=1 ./moenet --worker \
  --profile mxfp4 --backend native --experts int8 \
  --allow-inference --cache-only --resident --tail 2>"alpha12-hip-$(date +%s).log"
~~~

Use `--draft fixed-3` and `--draft adaptive` to share the same seven-slot rollback window. Warm the route first, hold placement and workload constant, then repeat the pair in reverse order. See the [Windows sequence and quality checks](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.12/docs/gpu-quickstart.md#compare-fixed-three-with-adaptive).

## Comparison and validation

The return-mode comparison tool checks model and head hashes, GPU placement and reported worker identities across trials. It rejects mixed native paths, expert formats, drivers or binary hashes and inconsistent reporting. Earlier reports without worker identities can still be compared together. Treat legacy worker identity as unknown.

All 505 repository tests passed. The Windows RTX 5090 passed all 1,461 standalone CUDA and hardware FP4 checks. A local two-block test with real MXFP4 weights verified byte-identical recovery within each path after rejecting one to seven rows. See [small-case results](https://github.com/dsamford/moenet/pull/7#issuecomment-8205364281) and [full-case results](https://github.com/dsamford/moenet/pull/7#issuecomment-8205365052). These tests do not establish mixed-site throughput or model quality. The new live trial is still required.

Packages exclude model files and credentials. Workers process plaintext activations, so use trusted sites. The separate `mxfp4-q8` profile requires matching files on both hosts.
