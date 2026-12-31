# Nano answer checks

The six fixed prompts in [cases.mjs](cases.mjs) all use the fork's single-user template and low reasoning effort. They test free generation with no answer prefix or examples. Scores use four independently reviewable criteria per prompt. A criterion earns one point only if every part holds. The final criterion always includes instruction following. Count words by whitespace within the visible response. A response that reaches the generation cap without EOG loses the final point. Display truncation separately from content errors.

| Case | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| dependency | Initial finish 12 via A-C-E | Revised finish 14 via B-D-E | Identifies the parallel branches and controlling join | Under 65 words, complete |
| python | Initial list [9, 9, 9, 9] | Correct one-line replacement using a bound value, such as `fs.append(lambda i=i: i*i)` | Explains late lookup versus per-iteration capture | Under 60 words, complete |
| packing | 1 box of 12 and 9 of 7 | 75 filters at 32 kg | Minimum weights for 0 through 4 large boxes are 33, 32, 34, 33, 32 kg with the excess tie resolved | Under 75 words, complete |
| routing | 600 labeled fragile need padding | 460 others need padding for 1,060 total | 56.6% and explains the reversal of the conditional | Under 75 words, complete |
| race | Both read 1 before writing 0, both succeed and the final count is 0 | A single conditional decrement updates the intended row only while free > 0 | Checks zero affected rows (or equivalent RETURNING result) for failure | Under 80 words, complete |
| handover | Train 47, track 5, 21:35 | Kai inspects at 21:20 | Distinguishes signed order from unconfirmed passenger guess, omits obsolete data | Exactly two sentences, complete |

This is a small hand-graded diagnostic suite. It cannot estimate general accuracy, measure a million-token context, or establish parity with an independent execution. No generated code or statements are executed.
