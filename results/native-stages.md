# Mistral 5 Nano parity through 16,384 prompt tokens

[16,384-token evidence](native-stage-16384.json) · [8,192-token evidence](native-stage-8192.json) · [4,096-token evidence](native-stage-4096.json) · [Reproduce](../docs/native.md#progressive-context-checks) · [Offline tests](../test/native-stages.test.mjs)

**At 16,384 prompt tokens, all 256 prefill predictions and all 16 generated tokens matched the local greedy reference.** SHA-256 fingerprints of the complete FP32 target logits matched at every checked position. Both runs returned the same text and reached the 16-token cap.

## What ran

Each stage used one Windows full-model greedy request followed by one direct V4 request. The full model closed before the distributed request began. W0 and W2 ran on Windows. W1 and W3 ran as native Linux processes in WSL2. Each owned seven of the 28 routed expert layers. A Windows coordinator used the depth-three MTP head during distributed generation.

The runs used pinned UD-IQ2_XXS weights, the `nano-avx2-v1` CPU profile and two low-priority compute threads per active process. The harness checked the trusted cache's manifest and file sizes and mapped the weights on demand. All processes ran on one physical machine over serial process pipes. No performance benchmark, WAN simulation or GPU inference was performed.

| Check | 4,096 tokens | 8,192 tokens | 16,384 tokens |
|---|---:|---:|---:|
| Context capacity including output | 8,192 | 16,384 | 32,768 |
| Prefill predictions and full-logit hashes matched | 64/64 | 128/128 | 256/256 |
| Generated tokens and full-logit hashes matched | 16/16 | 16/16 | 16/16 |
| Prefill batches per worker | 64 | 128 | 256 |
| Verification batches per worker | 5 | 4 | 5 |
| Drafts accepted | 10/12 | 11/12 | 10/12 |
| Rows discarded in one rollback | 2 | 1 | 2 |
| Target state, identical locally and summed across coordinator and workers | 158,867,456 B | 242,753,536 B | 410,525,696 B |
| Separate MTP state in each run | 10,485,760 B | 20,971,520 B | 41,943,040 B |

Each checkpoint uses the last row of a 64-token prefill batch. It compares the next-token decision and logits for that prefix without changing the cache. The last prefill prediction is the first generated token, giving 79, 143 and 271 distinct decisions respectively.

The [public handover](../tools/paired-long.json) included 87, 273 and 645 extra numbered inspection records respectively. All stages retrieved “ORCHID, LANTERN, COPPER” in order. These are regression checks on one document.

## Rejection and recovery

At 16,384 tokens each worker completed 261 batches. The final prefill batch began at 16,320. Verification began at offsets 16,384, 16,388, 16,390, 16,394 and 16,398. At 16,388 the target accepted one of three drafts, supplied a correction and discarded two rows. Generation resumed at 16,390. The remaining decisions matched local greedy inference.

At 8,192 tokens the verifier accepted two of three drafts at 8,196 and resumed at 8,199. At 4,096 tokens it accepted one of three drafts at 4,100 and resumed at 4,102.

Run `npm run native:stage:check` to audit all three saved records without model weights. The checker reconstructs batch offsets and committed prefixes from local output and the recorded draft proposals.

## Progress toward 1,048,576 positions

The [earlier 2,174-token regression](native-long.md) matched all 48 generated tokens and their logit hashes. The longest prompt verified end to end is 16,384 tokens.

The [vocabulary counts](native-stage-vocab.json) cover the nine original fixtures through 1,048,560 input tokens with 16 positions reserved for output. An additional exact 1,000,000-token input was checked separately with the same tokenizer. These counts do not establish inference at those lengths. See the [two-site GPU plan](../docs/gpu-sites.md) for separate release gates.
