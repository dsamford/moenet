# Native inference optimization agreement

The unit of selection is a measured device, operator, shape and numerical profile. Treat optimizer proposals as inputs to the [architecture's checked plan](ARCHITECTURE.md). A fast projection can still increase first-token latency by displacing an expert page or reducing the admissible prompt width. Compare the complete request before promoting a change.

## Work split

| Work | Implementation | Independent verification |
|---|---|---|
| NVIDIA CUDA | CUDA team owns attention, indexing, recurrence, dense and router products, packing, experts, output, drafts, residency, transfer and scheduling | RTX 5090 here. Lab runs 4090, including the 150 W control, and reports differences. |
| AMD HIP | CUDA team owns routed expert products and the ordered pre-norm sum. Lab owns other HIP products, attention, recurrence, router, multi-card scheduling and exchanges. | Lab runs the exact candidate on R9700. Keep the read-ahead comparison separate. |
| Intel | Lab owns the shared Q8 and expert product implementation, packing and Xe2 tuning. | B50, B60 and B70 get separate qualifications. |
| Common graph and tests | Coordinate changes in the graph, admission, weight loader and kernel argument layouts before landing. Keep backend changes independently switchable. | Run the same artifacts and replay protocol on each card. Publish backend-specific defaults with evidence. |

The AMD work on `amd_dense.cl`, `amd_attention.cl`, `amd_router.cl` and `split.rs` stays with the lab. Share a source revision, exact launch geometry, recorded inputs and a profile for comparison. Test unpublished library variants under their own revisions. Keep the existing production engine available as the oracle.

## Contracts shared by every backend

1. **Weights and packing.** Authenticate the same source bytes. A packed bank identifies its source, tensor, quantization, K32 block, scale convention, panel layout version, architecture and logical expert range. Permute codes and scale bits losslessly at upload or page fill. Record extra physical bytes and scratch in admission. Reuse an activation pack only with the same input generation, shape, quantization and stream dependency. A different checkpoint or precision gets a separate comparison.
2. **Physical kernels.** Use a backend's own tensor instructions and actual memory layouts. CUDA can reuse one weight fragment across two 8-row MMA groups. HIP can exchange a 16-by-64 activation tile within four waves before packing. Intel can co-design the one-time Q8/MX weight layout with XMX DPAS reads. Benchmark input and output reuse together. Tune one to four rows, verification batches and long prompts separately. Check generated code, spill count, dispatch dimensions and a positive execution marker. Never claim the requested kernel ran from a flag alone.
3. **Experts.** Keep latent rows, global router IDs and probabilities immutable. For each of ten slots the job is `10 * row + slot`. Restore products to that job regardless of record sort, bank, spill or paging wave. Pack each K32 from only its own activated values, with the same scale, threshold, rounding and increasing K accumulation. No reduction across different input rows. Verify a fixed row surrounded by different neighbors, including a partial last tile and a change from eight to sixteen grouped jobs.
4. **Split contract.** A channel cut gives each card the matching up columns and down inputs of every expert. Nano uses 768 latent columns and 4,096 or 2,048 hidden channels. Flash uses 1,536 and 7,168 or 3,584. Cut whole encoded blocks. Form each local FP32 sum from zero by ten ordered FMAs. Add card 0 then card 1 before the norm. This changes reduction order relative to the unsplit product. Keep it a distinct quality profile. Whole-expert sharding still merges the original slot products. Keep the mixer's live scratch disjoint from expert computation and page staging until the final consumer event.
5. **State and execution.** A logical batch can span many physical tiles. Preserve attention partition order, equal-score tie breaking, recurrent state positions, draft tap order, confirmed cache length and rollback. The network frame stays at 16 rows. Local prefill, worker joining and verification depth are separate controls. Count all owners, helpers, draft reservations, staging, history and rollback at the chosen capacity. Recheck live memory and log every refusal. A failed copy or cancelled request cannot publish stale output.
6. **Numerical boundaries.** For a same-card exact candidate, stop on a repeat mismatch, source digest mismatch, device error or divergent retained logit. Capture the first differing layer and row privately. Report cross-vendor numerical differences separately. FP8 inputs, split K or channel sums, and different checkpoints such as IQ8R need their own deterministic repeats, per-block error and quality study. The lab's 840-question acceptance gate uses a paired 95% lower bound above −2 percentage points. A pass on another engine cannot qualify Rust.

## Measurement protocol

- First test operators with guards, empty experts, all rows selecting one expert, multiple banks, masked jobs and boundary widths. Rotate at least twelve routing sets and two weight banks. Report the median of eleven timings, and keep per-launch synchronization separate from asynchronous wall time.
- Replay Nano blocks 3–9 on fixed activations. Use the same 4,096 consecutive input positions, no intermediate reset, full fusion, and widths 1, 4, 16, 64, 128, 256 and 512. Label a shorter width-one run. Include reset and forced rollback. Preserve raw per-batch timings. Report warm medians and second-half means separately. A kernel-only timer excludes sorting and transfer. A worker timer includes returned residuals. Compare only like timers. Overlapping categories cannot be added as independent savings.
- For the full session freeze the target and draft digests, tokenizer and actual input IDs, card placement, capacity, expert slots, cache state, sampling and output cap. Alternate order across fresh starts. Record GPU, compiler, driver, power cap, CPU before/during/after, memory headroom, exact source and any patch. Apply the same load exclusions to each arm. Report setup, TTFT, prefill, output after the first token, total latency, accepted proposals, uploads, misses, device bytes, peak memory and staged/peer traffic. Include a run without drafting.
- For the 128K trial use the same 131,072 input IDs and reserve the whole output cap. Disable prefix caching. If admission fails, report the requested capacity, first rejecting check and exact reason. Distinguish a rejected request from an executed slow request. Record elapsed time and rows in each 16,384-position window and the final window separately. Inspect selection around 2,048, 4,096 and the 65,536 frame transition. Compare IQ8R in its own weight column. Verify that the engine actually used the requested positions and completed the cap without truncation.

## Replaying local evidence

Use one exact control per backend and placement. Run `generate` twice per arm with the same request, `return_completion:true` and a fixed cap. Set `MOENET_PREFIX_CHECK` to the exact prompt length for the audited run only. Use `MOENET_GPU_TIMING=1` for a tile trace on builds that emit one. Capture stderr for both runs. Repeat the six arguments per arm, for example

```sh
node rust-port/tests/native/local-prefill.mjs \
  "$control" "$audit" "$audit_log" "$control" "$timed" "$timed_log" \
  "$candidate" "$wide_audit" "$wide_audit_log" "$candidate" "$wide_timed" "$wide_timed_log"
```

The comparison enforces the same plan apart from tile width, exact prompt checkpoints, retained logits, output IDs, draft decisions and per-arm paging counters. The timing run must omit the logit audit. Tile rates count time inside complete prefill tiles and exclude gaps between them. A missing trace is reported as unavailable. The tool cannot certify background load, clock state, checkpoint provenance outside the supplied requests or a different engine's log format. Use the [CUDA-specific verifier](WIDE-COORDINATOR.md) for the matrix of draft strategies. Do not pool open-loop microbenchmarks with whole-session throughput.
