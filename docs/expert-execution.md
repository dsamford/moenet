# Native expert profiling and concurrent execution

Nano and Flash can instrument native CUDA and HIP routed segments. Each process can enable timing and demand counters, concurrent execution, or both. All switches default off. Local profiling and overlap preserve the existing activation format, model files, top-k selection, placement, MTP decisions and peer credentials. A peer cannot enable the switches remotely. Profiled peers can negotiate a prompt length hint and [coordinator totals](expert-coordinator.md) on the report channel. The decoder and MTP head keep their usual implementations.

## Try an isolated build

Build the native host, checker and library from the same checkout in a new directory. Follow the [Windows guide](windows-build.md) for CUDA. For Linux build the host with `bash runtime/backend/build.sh OUT` and the appropriate library with `bash runtime/backend/hip/build.sh OUT` or `bash runtime/backend/cuda/build.sh OUT` using your normal toolchain. Keep the active service and its build separate. Confirm the native device ordinal, available VRAM and GPU availability before testing.

Run one of these from the repository root on an idle, qualified GPU. Use the path reported for that card.

```sh
node tools/check-expert-overlap.mjs OUT --backend cuda --path matrix --device 0
node tools/check-expert-overlap.mjs OUT --backend hip --path matrix --device 0
node tools/check-expert-overlap.mjs OUT --backend hip --path dot --device 0
```

The checker generates small four-block Nano and Flash fixtures. It compares serial and concurrent outputs byte for byte, checks rollbacks, replays with observation enabled, verifies counters and timing fields and requires a stream join on the selected path. Each fixture uses 128 rows plus a four-row replay. `--full` uses larger synthetic tensors and needs additional resources. These checks need no weights or network. Logs and synthetic residuals stay under `results/local/`. A stream join confirms the submitted dependency. Use a GPU timeline to measure actual kernel overlap.

### Check one real group

With approved, verified first-group files on the same host, run the isolated native worker check. Supply either weight file or both. The backend, path and device flags match the synthetic checker. The device index is the native ordinal for the current visibility settings. The test maps that one device to a private worker slot.

```sh
node tools/check-expert-layer.mjs OUT --nano /nano/layer-01.gguf --flash /flash/flash-layer-01.gguf
```

This loads one group at a time. A 16-row input, two five-row windows with a three-row rollback, and a position reset exercise the real worker pipe. It compares every output byte across serial and concurrent execution with profiling on and off. It also compares the two profiles' activation and pair counts. Inputs are deterministic synthetic residuals. End-to-end quality still needs a separate generation test.

Add `--timing-repeats 8` for a separate timing pass. It starts four workers in sequence, serial, concurrent, concurrent and serial, with expert profiling disabled. Each process discards one warm-up cycle and records 1–16 further cycles. The seven windows include eight- and sixteen-row prefill, four- and five-row verification and two three-row rollbacks. The checker verifies the entire binary response against the other three runs and checks that reset restores the same output every cycle. Read the raw per-process samples and the median and p95 by window in `comparison.json`. Each interval covers local worker processing including input checks, reset or rollback, backend decode and output validation. Loading weights, pipes and network transit are excluded. Compare ordinary and rollback windows separately.

## Configure a local segment process

Set the following in the shell that launches a new worker or coordinator with matching native binaries and launcher. Choose a new private directory on a local disk. The operator should be its only reader. Use the normal launch command for the chosen model. Nano requires `--backend native`. For an existing resident process the setting takes effect on the next launch.

| Local setting | Behavior |
| --- | --- |
| `MOENET_EXPERT_PROFILE` | Directory for one cumulative JSON snapshot per native worker. A fresh random filename is chosen locally. Leave unset to omit the observer, pinned ID storage, timing events and writer thread. |
| `MOENET_EXPERT_PROMPT_TOKENS` | Nano uses its fixed session prompt length when available and rejects conflicting overrides. For Flash, set the known prompt length including special tokens only when it matches every request on a resident worker. Leave it unset for variable lengths to aggregate as `inference`. |
| `MOENET_EXPERT_OVERLAP=1` | Submit the routed calculation alongside the mixer and shared expert. Leave unset or use `0` for serial execution. |

```powershell
$env:MOENET_EXPERT_PROFILE = Join-Path $PWD 'results/local/experiment-a'
$env:MOENET_EXPERT_PROMPT_TOKENS = '16384'
$env:MOENET_EXPERT_OVERLAP = '1'
```

```sh
export MOENET_EXPERT_PROFILE="$PWD/results/local/experiment-a"
export MOENET_EXPERT_PROMPT_TOKENS=16384
export MOENET_EXPERT_OVERLAP=1
```

The host checks for the optional `mnb_expert_read_v2` symbol and verifies temporary file creation before announcing profile readiness. The launcher checks the startup confirmation before forwarding frames. On a clean shutdown, a profiled worker has up to 30 seconds to publish its final snapshot. Treat a worker exit warning or a missing file as incomplete data.

Mixer overlap applies to native CUDA and HIP segments. The [resident expert pool](resident-experts.md#native-backend-pairs) scopes it per supported worker on a mixed host. Intel SYCL runs its own queue. SYCL and Metal workers can still record demand. Vulkan and qualification processes retain their existing behavior. The [profile format and offline tools](expert-stats-format.md) explain the available counters. The shared run reports continue to carry per-card service timings. Expert IDs and pair statistics stay local. They can disclose workload characteristics even in aggregate.

For source-only trials, keep the host executable, corresponding backend library and launcher at the same revision. The offline checkers take an explicit build directory. The ordinary launcher resolves the Windows binaries under the checkout's `.cache/wan-engine` and Linux binaries under `$HOME/.cache/moenet-phase0-vulkan/build/bin`. Use a separate checkout and an isolated Linux home for experiments, keeping the required inventory tools alongside the new binaries. A packaged launcher always resolves its own `bin` directory. Existing published packages and their native pins are unchanged. Do not replace files inside a signed-off package.

## Interpret a comparison

* Hold the model, input, layer assignment, native path, GPU clocks, row sizes and draft settings constant. Compare output and rollback behavior first. Repeat in reversed order. Use the existing run report with profiling **off** for the timing comparison. For a demand study, use fresh processes and enable profiling on both runs.
* The observer captures selected IDs on the GPU before grouped jobs reuse them. It reads a bounded pinned buffer after the normal segment synchronization. Counts include speculative rows that are later discarded. Native backend warm-up is excluded. Nano long-prefix warm-up is tagged through its position reset. For short Nano workload profiles use `--no-warm-up` since the short warm-up has no distinct worker signal. Flash warms its decoder locally.
* `routedMs` measures an event interval around routing and expert products. It includes ID copying, scheduling contention and any wait for a HIP helper. CUDA serial execution includes a shared projection. Concurrent execution includes latent projection work that serial execution can fuse into the mixer. Use the intervals to compare similar stages with the same execution mode. They are neither per-expert times nor additive across streams.
* In profiled concurrent runs, `mainMs` spans the mixer and shared expert. `overlapMs` records the time shared by the routed and main intervals on the owner GPU. Both use device events relative to a common input event and are read after the normal decode synchronization. A positive value can include device waits or idle time. It cannot prove simultaneous kernel occupancy or a speedup. Use the profile-off timing pass to check latency.
* The concurrent path reads the same pre-mixer residual on two streams, uses independent scratch and joins before writing the next residual. On an existing same-host HIP split it submits nonempty owner and helper work before waiting, then restores original slot order for reduction. It does not move weights between sites or create new replicas. Recheck memory headroom for HIP scratch and stream resources.
* Profile generation consumes host memory and copy bandwidth. The writer queue holds at most 32 completed batches. A slow disk can apply backpressure. End a worker cleanly for a final snapshot. Unset the three variables and start a fresh process to return to normal operation.
