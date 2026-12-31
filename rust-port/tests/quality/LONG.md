# Nano normal-chat review

**Nano earned 22 of 24 points. Four of six answers met every criterion.** All six ended at EOG. The questions that previously ran out of room now have complete answers. The probability answer gives the correct 56.6% consistently. Remaining deductions cover the scheduling response length and an unnecessary rejected track number in the handover.

This run gives each of the six [original questions](cases.mjs) a 2,048-token allowance. The ordinary low-effort Nano prompt ends at the instruction marker. Responses use greedy decoding with a reset between questions. The [earlier short run](RESULTS.md) used smaller caps and supplied an empty reasoning block. Two conditions changed, so differences cannot be attributed solely to the cap.

Generated counts include every output token. Retained counts include only the final answer and any EOG token. Only the visible answer is graded. The [rubric](RUBRIC.md) assigns four points per question and counts all whitespace-delimited words in the visible response. Only completed captures appear below.

| Question | Input | Generated | Retained | Stop | Words | Passed criteria | Assessment |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| Dependency scheduling | 94 | 889 | 163 | EOG | 82 | 1, 2, 3 | Correct 12-minute A–C–E and 14-minute B–D–E paths, with the controlling join moving from 9 to 11. The overlap paragraph alone fits the word limit. The full answer exceeds it. |
| Constrained packing | 102 | 590 | 102 | EOG | 51 | 1, 2, 3, 4 | One large box and nine small boxes give 75 filters at 32 kg. Lists all five minimum weights and rules out the equal-weight 76-filter option on excess. |
| Base rates | 92 | 323 | 104 | EOG | 51 | 1, 2, 3, 4 | Correctly computes 600 of 1,060 padded parcels, or 56.6%, with 460 from the other group. Explains why 75% answers the reversed question. |
| Python closures | 86 | 207 | 75 | EOG | 41 | 1, 2, 3, 4 | Correct lists and default argument fix. The shared name ending at 3 explains the behavior. The wording about a closure is loose for this module-level snippet, where Python looks up a global name. |
| Concurrent reservation | 93 | 356 | 102 | EOG | 61 | 1, 2, 3, 4 | Gives the stale-read interleaving, two successes and a final zero. Uses an atomic guarded decrement on the selected ID and checks for zero affected rows. |
| Dispatch handover | 116 | 243 | 62 | EOG | 41 | 1, 2, 4 | Two sentences give train 47, track 5, arrival 21:35, inspection by Kai at 21:20 and the signed order's precedence. Repeating the rejected track 3 costs the omission point. |

Across the six independent requests, 583 prompt tokens produced 2,608 generated tokens, including 608 retained final tokens and EOGs. Per-answer generation ranged from 207 to 889 tokens. The model never reached the cap. This provides no measurement of forced 2,048-token continuation.

## Run details

The [launcher](README.md) used the complete Nano MXFP4 target verified against SHA-256 `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`, one mapped model and eight CPU threads on a Ryzen 9 9950X3D. The standalone Rust 1.97.1 capture used the same release library as the short run. Its binary SHA-256 was `51a19826b035308d6f2e0126f9c80dfa88d25a9de0cc1ca3cd854e258d28f5b9` and its fixture hash was `44a9fa8c926d9eca6fc2d6a00f49c68510d0a0d8cc274bc3c1398cba3af20aae`.

Host CPU utilization was 100% before the run, with 34,994 MiB available, and 99.9–100% during the cases. Per-case measurements and visible answers are under `results/local/rust-pt17/quality/normal/`. The visible transcript SHA-256 is `6080eb9aeda16acb9e478f2f1d428b6d5c501db7e4a1a01358d9de068e9a17c9`. These observations concern answer quality only. The 4,096-position CPU context, absence of a draft and early termination at EOG limit the conclusions about long-context capacity and GPU generation.
