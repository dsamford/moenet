# Long-context parity on native Windows and WSL2

[Full evidence](native-long.json) · [Public handover](../tools/paired-long.json) · [Reproduce](../docs/native.md#long-context-regression) · [Offline checks](../test/native-long.test.mjs)

**The distributed Mistral 5 Nano target matched local greedy inference on all 48 generated tokens and all 48 SHA-256 fingerprints of the full FP32 target logits.** The decoded text and stop reason also matched. The [earlier native run](paired-linux-direct.json) differed from its [local control](paired-local.json) at output positions 25 and 38 (one-based). The new runs both emitted “recorded” (token 26509) at those positions.

## What ran

One Windows full-model greedy request was followed by one direct V4 request with a Windows coordinator and a depth-three MTP head. The full model closed before the four workers started. Both paths used the pinned UD-IQ2_XXS GGUF weights, the `nano-avx2-v1` CPU profile and two low-priority compute threads per active process. The harness checked the existing trusted split manifest and file sizes. It did not reread the full weights for hashing.

The fictional transit handover contains 2,174 tokens. In a 4,096-position context, prefill used 32 batches of 64 tokens through position 2,047. The next two batches began at offsets 2,048 and 2,112 and contained 64 and 62 tokens respectively. Those batches and every subsequent decode step exceeded the model's 2,048-key indexer threshold. The first generated token came from the last prefill row.

| Worker | Native CPU process | Routed block IDs | Prefill batches | Verification batches |
|---|---|---|---:|---:|
| W0 | Windows | 3, 4, 5, 7, 8, 9, 10 | 34 | 15 |
| W1 | Linux in WSL2 | 12, 13, 14, 15, 17, 18, 19 | 34 | 15 |
| W2 | Windows | 20, 22, 23, 24, 25, 27, 28 | 34 | 15 |
| W3 | Linux in WSL2 | 29, 30, 32, 33, 34, 36, 37 | 34 | 15 |

The 28 routed blocks appear once each. The distributed target allocated 116,924,416 bytes of context state in total, equal to the local target. The separate MTP context allocated 5,242,880 bytes in each run. These figures exclude mapped weights, scratch space and other process memory.

## Rejection and recovery

The verifier accepted 32 of 43 proposed tokens. Seven mismatches caused the target to discard 11 speculative rows, including unused suffixes. The next batch after each rollback began at the committed position. For example, the batch at offset 2,178 had four rows. One draft token matched, the target supplied the correction and two rows were discarded. The next batch began at 2,180. The offline checker reconstructs the accepted prefix from local tokens and verifies every batch offset.

Both runs returned `ORCHID, LANTERN, COPPER` in order. The 48-token regression cap ends partway through the handover note. The new local tokens also matched the older Windows control, although the logit fingerprints differed across builds at all 48 positions. The comparison above uses the fresh local reference.

## Scope

This was one correctness check on a single physical host with serial process pipes and native Linux executables in Ubuntu-D. No GPU, WAN simulation or performance benchmark was involved. This covers the direct layout at the tested length. The [later stages](native-stages.md) extend this check through 16,384 prompt tokens. Full-window inference, long-context compact execution, GPU parity and independent machines remain unverified.

Run `npm run native:long:check` to audit the saved report without a model load.
