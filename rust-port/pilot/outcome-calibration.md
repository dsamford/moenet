# Calibrating reviewers on finished work

These public exercises accompany the [outcome benchmark](outcome-benchmark.md). All data is fictional. Use them to train reviewers. Exclude them and their variants from scored runs.

Give the participant only the task. Give two reviewers the anonymous result and the checks, withholding the anchors until both have recorded their decisions. Record each blocker, four integer ratings in the listed order and one observation supporting each rating.

| Rating | Observable standard |
| --- | --- |
| 0 | Unusable |
| 1 | Requires a major rewrite |
| 2 | Requires a substantive edit |
| 3 | Ready as delivered |
| 4 | Exemplary, with a documented benefit |

Ready requires no blocker and all four ratings at least 3. Excellent also requires 4 on both of the first two dimensions. A blocker overrides every rating.

For each follow-up, first compare independent verdicts and count exact matches out of four. Have reviewers time the work separately on fresh copies. Log active minutes to first acceptance, edits and remaining failures. Record unfinished work as exceeding the cap. Keep the original scores. Resolve disagreements by replaying the disputed check with a third reviewer.

## Code maintenance

**Task.** In plain JavaScript, implement `invoice(rows)` and `exportRows(rows)` for an order screen. Each row has integer `cents` from 0 to 10,000 and Boolean `member`. Members get 10% off each row, with the discount rounded down to whole cents. Return the sum of net cents and the ordered array of net cents respectively. Keep inputs intact and include executable tests.

**Reviewer checks.** For member prices 19 and 11 followed by a regular price of 20, expect `[18,10,20]` and 48. Also try empty input, zero and repeated rows. Freeze both array and objects. Wrong output or mutation blocks acceptance.

**Rate** architecture, maintainability, tests, scope.

- **Borderline [2, 2, 3, 3].** Both functions independently compute the same discount, one in a loop and one in a map. Tests cover the checks above. A rate change requires tracking down two separate implementations.
- **Excellent [4, 4, 4, 3].** One named `netCents` helper owns the rounding rule. The export maps that helper and the invoice sums the export with an initial zero. Table tests include expected cents and verify the sum for each case. Confirm a rate edit touches one policy expression and both paths stay consistent.

**Follow-up · 6 minutes.** First fix any duplication and rerun checks. Stop the repair clock. Then separately time a change to 20% off, including updated tests. Expect `[16,9,20]` and 45. The new requirement is a maintenance probe and incurs no original repair charge.

## Booking interface

**Task.** Build one standalone HTML page with a name field, a choice of 10 am or 2 pm, and a Book button. Require both fields. Simulate a busy desk on the first valid submission. The next valid submission succeeds. Show the confirmed name and time. Support keyboard use and a 320-pixel viewport.

**Reviewer checks.** Submit empty, then book Ari for 2 pm. Test with Tab, arrow keys, Space and Enter, then repeat at 320 CSS pixels. Inspect labels, focus visibility, error announcements and horizontal clipping. A false confirmation, wrong booking or inability to finish by keyboard or at mobile width blocks acceptance.

**Rate** usability, accessibility, recovery, coherence.

- **Borderline [2, 3, 2, 3].** Labeled native controls and an announced error permit completion. The busy response clears the form. Ari must type the name and choose the time again. The error says only “Busy.”
- **Excellent [4, 4, 4, 3].** Inputs survive the busy response. A live status names the problem and invites retry. Focus stays on the visible booking control. One Enter confirms the original choices without further navigation. Verify the retry and announcement in the rendered page.

**Follow-up · 5 minutes.** Count extra keystrokes after the busy response. Time any edits needed to preserve both fields, announce the retry and finish with one Enter. Retest on desktop and at 320 pixels.

## Writing for a decision

**Task.** Write a short note to a library director deciding whether to expand a Saturday pickup pilot. Recommend a next step. At East, on-time pickups rose from 30 of 50 in April to 36 of 50 in May. In May, East added reminders and extended pickup hours. No other branch was measured. Explain the uncertainty without technical jargon.

**Reviewer checks.** April was 60%, May 72%, a gain of six pickups or 12 percentage points. Neither change can be credited separately. Arithmetic errors, invented facts, unsupported causal claims or a missing recommendation block acceptance.

**Rate** structure, audience, evidence, editing.

- **Borderline [2, 2, 3, 2].** “In April there were 30 on-time pickups out of 50 and in May there were 36 out of 50 at East. With respect to May, reminders were added and hours extended. With respect to the other branches, no measurements were made. It is unclear whether either change helped. Further testing is recommended before expansion.”
- **Excellent [4, 4, 4, 4].** “Test at one more branch before expanding across the library. East recorded six more on-time pickups in May than in April, up from 60% to 72% of 50 pickups each month. East changed both reminders and hours, so we can’t tell whether either change helped or whether other branches would see the same gain. Try reminders alone at the next branch and track on-time pickups.” The opening gives the decision and the final sentence turns the uncertainty into a specific next step.

**Follow-up · 4 minutes.** After a 15-second read, have each reviewer state the decision and one limitation without looking. Then time edits needed to make both easy to find while preserving the figures. Recheck against the original facts.
