# Sharded target state and native CPU parity

[How to reproduce](../docs/native.md) · [Direct and rollback evidence](native-direct.json) · [Compact evidence](native-compact.json) · [Offline assertions](../test/native-state.test.mjs)

**Both segmented layouts matched the updated local greedy model at every tested token and every FP32 logit fingerprint.** The coordinator and four workers together allocated one full model's target state. These were short functional checks with one compute thread. No performance benchmarks were run.

## Cache ownership

Each process reports the bytes assigned to context buffers by the pinned engine. The controls used a 4,096-position window. Each worker owns two full attention layers, including the indexer. The coordinator retains recurrent state for its own layers and positional bookkeeping for the offloaded attention layers.

| Target allocation | Compact V3 | Direct V4 |
|---|---:|---:|
| Coordinator | 14,059,008 B | 11,715,840 B |
| W0, Windows | 24,544,768 B | 26,887,936 B |
| W1, Linux | 24,544,768 B | 24,544,768 B |
| W2, Windows | 26,887,936 B | 26,887,936 B |
| W3, Linux | 26,887,936 B | 26,887,936 B |
| **Distributed total** | **116,924,416 B** | **116,924,416 B** |
| **Local full target** | **116,924,416 B** | **116,924,416 B** |

The separate MTP head occupied 5,242,880 bytes of state in every configuration. In V3 the coordinator executes block 11. In V4 W0 executes it. The corresponding 2,343,168 bytes move with the block.

The earlier compact loader allocated the full trunk's state in each of five target contexts. One copy across the graph removes four of the five allocations. The **80% reduction** is relative to that replicated design. These figures exclude weights, process memory, position maps and compute scratch.

At 1,048,576 positions, the FP16 target KV and indexer payload is projected to occupy **10 GiB total**, down from 50 GiB. Each of the eight attention layers stores 256 key, 256 value and 128 index values per position. That gives 2.5 GiB on each worker and zero target attention payload on the coordinator. The MTP head, recurrent tensors and workspace are separate. Full-window capacity and a filled history were not tested in this change.

## Numerical diagnosis

The [earlier native check](paired-arithmetic.json) produced different values for every component on a three-row synthetic W1 fixture. The [earlier mixed inference](paired.md#native-linux-arithmetic) also changed two generated tokens per request. To isolate the remaining discrepancy after aligning the CPU build, both workers received the same synthetic input and the same W1 weights.

- [With platform tanh](native-ops-before.json), the first 30 recorded operations agreed. The next operation, the hyperbolic tangent after the scaled expert projection at layer 12, differed. The input to that operation matched. In total, 536 of 619 traced operations differed.
- [With the shared implementation](native-ops.json), all 619 operation fingerprints matched. SHA-256 of the full 27,648-component FP32 output matched as well. The operation fingerprints are diagnostic checksums. The full residual and logit comparisons use SHA-256.
- The [scalar fixture](../tools/cpu-math-test.cpp) checked 138,762 values against double-precision references on each build. Both produced the checksum `b8dcda8c7ccd0362`.

This isolates a reproducible source of divergence. Multiple changes went into the CPU profile, including SIMD width, scalar nonlinearities and expert tie-breaking. The experiment does not attribute the historical long-prompt differences to one function alone.

## Full-model correctness

The local reference was greedy decoding with the same new CPU arithmetic profile as the workers. The two Linux workers used the native WSL binary. Windows hosted the coordinator and the other two workers. All 28 routed layers were offloaded. The harness ran local and distributed execution sequentially, using process pipes and trusted cached files. It checked the pinned manifest and file sizes without rehashing the full model.

| Check | Prompt tokens | Matched token IDs | Matched FP32 logit hashes |
|---|---:|---:|---:|
| Compact MTP | 5 | 4/4 | 4/4 |
| Direct MTP | 11 | 14/14 | 14/14 |
| Direct forced recovery | 11 | 14/14 | 14/14 |

Direct MTP accepted all nine proposed tokens on the counting prompt. The separate recovery check forced acceptance lengths of zero, one, two and three in successive width-three batches. The model discarded six uncommitted rows. The retained prefix, text, stop condition, tokens and logit hashes matched the local control. The compact check rejected all three proposals and recovered through the separate coordinator path containing block 11.

These short CPU checks were followed by a [2,174-token direct regression](native-long.md) that crossed the indexer threshold and matched all 48 tokens and target logit fingerprints. Other CPU families, GPU arithmetic, throughput and residential WAN behavior remain unverified for this build. The AMD device stayed disabled.
