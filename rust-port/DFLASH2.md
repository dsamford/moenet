# Native DFlash2 and MTP

The independent Rust worker selects the drafter once when it opens a session. In [draft.rs](device/src/draft.rs), `strategy` defaults to `auto`. It prefers the configured DFlash2 model on Nano. When no DFlash2 configuration is supplied, or the family is Flash, it selects MTP using `checkpoint`. Explicit `mtp` forces MTP even if both are available. Explicit `dflash2` requires Nano and the DFlash2 configuration. A digest mismatch, unsupported device path, missing file, insufficient memory or execution fault stops the run. Never change drafter or reuse a different draft cache partway through a request.

## Checkpoints and graph

The supported drafter is [tlwu Nano DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6) at revision `9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6`. Supply its original `model.safetensors`, 1,119,685,744 bytes, SHA-256 `928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53`. [The loader](device/src/dflash.rs) checks the file, all 81 BF16 tensor names and shapes, and the single 40-block Nano target GGUF. It uses the target's Q8_0 or BF16 embedding and vocabulary matrices. The draft device holds its own copies. Allocate space for both sessions when they share a GPU. The Q8_0 test reported a draft allocation bound of 2,892,077,172 bytes before driver overhead.

The [R9700 lab container](https://huggingface.co/NeuralNotwerk/NemoChonk-Nano-95B-A7B-Heretic-Radiance-IQ8R-IQ4R-IQ3R-MTP-DFlash2-R9700) uses an INT8 GPTQ conversion of this drafter. The original BF16 pin cannot reproduce those weight bytes. Keep the lab's acceptance and performance figures [separate](R9700-HANDOFF.md). A different drafter needs its own pin, feature contract and validation. In particular, Flash uses its [pinned MTP GGUF](device/src/draft_weights.rs) until a compatible DFlash2 checkpoint and target readouts are qualified.

1. For each confirmed token concatenate five normalized 3,072-element readouts in [training order](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/blob/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6/config.json). Flattened sublayers 5, 21, 39 and 57 map to the **inputs** of the mixers at zero-based target blocks 3, 12, 22 and 32. Sublayer 72 is the final normalized readout before the vocabulary projection. A block with a feed-forward module counts twice. [The coordinator](device/src/speculate.rs) assembles rows across stages, checks coverage and discards rejected suffixes.
2. Project the 15,360 features to 3,072, normalize and inject K/V into each layer. Each K and V uses a 2,048-position confirmed ring and 16 separate proposal slots. The context setting governs absolute positions up to 1,048,576. The draft attention window stays at 2,048. Speculative writes cannot overwrite committed keys.
3. Embed the pending anchor followed by one mask token (999) per guess. Each of the five causal layers has 16 query heads and two KV heads of width 128, Q/K RMS normalization, RoPE with base 10,000 and a 6,144-wide SwiGLU. [Two-tap dynamic convolutions](device/src/dflash_mix.rs) surround attention and MLP operations. A group of 16 channels shares a delta. The first position has no input from a previous proposal.
4. Score only masked rows. [The selector](device/src/dflash_selector.rs) finds the best 32 logits among 262,144 tokens and walks one conditional path. Starting with the anchor, add the rank-256 predecessor, hidden-projection and successor product sum to each candidate logit. Choose the largest corrected score, resolving ties by lower ID. This follows the [Radiance greedy selector](https://github.com/elestril/radiance/blob/main/docs/OPS.md#dflash2). The returned gap is the corrected top-two difference capped at 100 and rounded to thousandths.

The shared Rust device kernels compile for CUDA, HIP, Intel GPU OpenCL and Apple Metal. `path: "auto"` uses the available native matrix path, otherwise direct GPU execution. Forced `matrix` fails on unsupported devices. [BF16 projections](device/src/dflash_project.rs) reuse input rows in groups of up to four with FP32 accumulation. Matrix selection does not imply BF16 tensor instructions for these projections. The quantized head uses the existing hardware-specific projection dispatch. DFlash2 uses one draft device and disallows MTP helpers, `ggml` and `fork_native_q8`. [MTP](PEER-DRAFT.md) retains its own attention and routed expert graph. The local coordinator still moves target readouts through host memory. [Distributed Nano DFlash2](DISTRIBUTED-DFLASH2.md) returns intermediate target readouts from pinned peers. Whole-model GPU equivalence and real WAN performance require separate testing.

## Standalone template

Replace paths with absolute local paths and match the product and ordinal from `probe`. The target digest below is for the public Nano MXFP4 GGUF with Q8_0 input and output. Save this template as `draft.json` in a private directory.

```json
{
  "family": "nano",
  "strategy": "auto",
  "capacity": 4096,
  "state_digest": true,
  "device": {"backend":"cuda","index":0,"product":"NVIDIA GeForce RTX 5090","budget_mib":4800,"path":"auto"},
  "checkpoint": "/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
  "dflash2": {
    "checkpoint": "/models/tlwu/model.safetensors",
    "target": [{"file":"/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf","sha256":"ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347"}]
  }
}
```

`draft-serve draft.json` reads one JSON request per line. A confirmed request supplies `tokens`, flat row-major `states`, `pending` and `depth`. Use 15,360 finite floats per token for DFlash2, 3,072 for Nano MTP and 5,632 for Flash MTP. Depth zero commits without proposing. DFlash2 permits 1–15 guesses plus the anchor. MTP permits 1–7 guesses. For file execution put a nonempty array of confirmed requests in `rounds` and use `draft draft.json NEW_OUTPUT.json`. Keep `rounds` absent or empty for streaming.

A streamed verification supplies `position` equal to the returned cursor, `target` with one decision per evaluated input, corresponding `states` and the next `depth`. Evaluate the anchor followed by up to the proposed tokens. Emit only the returned `emitted` prefix, including its correction or bonus. Rewind the target to the returned cursor. The final emitted token becomes the new pending anchor. [Verus checks](exchange_bounds.rs) cover commit bounds and ring separation. [Prefix proofs](pipeline.rs) cover retained rows. These proofs do not certify floating-point kernels.

## Embedded qualification generation

Use `generate generation.json NEW_REPORT.json` with the `qualification` feature. The [generator](device/src/generate.rs) gets its target artifacts from `plan.shards`, so `draft.dflash2` is a file path here. Omit `draft` for the target-only control. Use `strategy: "mtp"` and a family-specific `checkpoint` for the alternate run. Embedded depth is 1–7 because every target stage must support rollback. It can shrink to zero at the generation cap. Keep the target frame at 16 and use [coordinator settings](WIDE-COORDINATOR.md) for wider Nano prompt processing.

```json
{
  "prompt": "How many minutes are in three hours?",
  "cap": 64,
  "pipeline": 16,
  "plan": {
    "family":"nano","tile":16,"capacity":4096,"tokens":[],"logits":true,
    "shards":[{"file":"/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf","sha256":"ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347"}],
    "stages":[{"first":0,"end":40,"expert_slots":128,"device":{"backend":"cuda","index":0,"product":"NVIDIA GeForce RTX 5090","budget_mib":23000,"path":"auto"}}]
  },
  "draft": {
    "strategy":"auto","depth":3,
    "dflash2":"/models/tlwu/model.safetensors",
    "checkpoint":"/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    "device":{"backend":"cuda","index":0,"product":"NVIDIA GeForce RTX 5090","budget_mib":4800,"path":"auto"}
  }
}
```

## Reproduce the checks

Record source, patch and worker digests, compiler, driver and CPU load. Check the physical device is available before running. Follow the [worker build prerequisites](DEVICE.md) and [Windows guide](../docs/windows-build.md). From the checkout root use a fresh build directory and a new results ID. This shell example assumes the CUDA SDK and pinned Rust nightly are configured. For other targets change both the feature and backend to `hip`, `intel` or `metal` and use the matching hardware. For HIP set [the architecture and SDK](R9700-HANDOFF.md). Leave `MOENET_COORDINATOR_ROWS` unset for the baseline.

```sh
export CARGO_TARGET_DIR="$PWD/.cache/df2-qual"
cargo +1.97.1 build --release --locked --manifest-path rust-port/device/Cargo.toml --bin moenet-gpu --features cuda,qualification
worker="$CARGO_TARGET_DIR/release/moenet-gpu"
"$worker" probe cuda 0
node rust-port/tests/native/dflash2.mjs --self-test
node rust-port/tests/native/dflash2.mjs --runner "$worker" --template draft.json --id df2-check
"$worker" generate generation.json results/local/df2-check/generation.json
```

The [Node 22+ fixture](tests/native/dflash2.mjs) requires direct and matrix capabilities. It starts from tokens `[1,42,99]`, anchor 123 and synthetic target readouts with value `(((i*17+23)%2039)-1019)/512` at flat index `i`. It checks 15 proposals, forces correction at the third, then compares the next proposal against a fresh replay after retaining six inputs. Confirm exact same-card decisions, scores and state digests. Check the target's output digest separately against the same target with drafting disabled.

In a separate local RTX 5090 qualification run, six proposal rounds at depths 3, 7, 15, 1, 2 and 4 plus a commit-only round covered 39 synthetic confirmed rows. An independent CPU calculation with NumPy 2.4.6 recomputed all confirmed features at every round using the original BF16 drafter, Q8_0 target matrices and integer activation dots. **All 32 proposal IDs matched** CUDA direct and matrix. The learned selector changed 15 of the 32 raw argmax decisions. The largest CPU-to-GPU difference in the rounded confidence gap was 0.002. The CPU calculation uses different FP32 reductions. This is a proposal check, separate from same-device bit equality, whole-answer quality, and the calibrated R9700 experiment.
