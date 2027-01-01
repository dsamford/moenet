# Moenet inference benchmark · What does finished work cost?

**Proposed protocol `moenet-outcomes-1`** · [Research and Artificial Analysis comparison](outcome-research.md) · [Workloads and run guide](README.md) · [Reviewer exercises](outcome-calibration.md)

Give the same jobs to each engine. Ask whether a maintainer would merge the patch, a user could finish the workflow or an editor would publish the answer **as delivered**. Record the price of reaching that standard, including money spent on failures. Then raise the standard and measure how much the ranking changes.

The [130-episode calibration pilot](README.md) includes prompts, worked keys, reviewer keys, matched output lengths and a local grading workflow. The planner defines slots for two larger private editions. Their private tasks, engine adapters and adjudicated results remain future work. Exclude public practice cases from both editions.

## Read the result in this order

1. **Can the engine do the work?** Show supported slots, completion, truncation, functional pass and ready rate for each domain. Inspect severe failures, long-context controls and erroneous decisions before price.
2. **What does a ready outcome cost at the required quality?** Compare the standard basket below only among systems meeting predeclared quality and service targets. Also show the premium basket, review minutes and results per domain. An engine can be useful for extraction and unsuitable for editing.
3. **How quickly can it deliver that quality?** Show ready outcomes meeting the deadline per wall hour at equal offered load, alongside first visible answer, tail latency, throughput and failure counts. Preserve separate panels for the same model on different engines, different models and human-assisted workflows.

A proposed starting decision rule for a general deployment is at least 80% ready overall and 70% in every domain, with no predeclared critical violation. These are pilot targets, not empirically established limits. Freeze business-specific targets, long-context requirements, time budgets and any required premium yield **before** the private run. If evidence is insufficient, report the trade-off without declaring a winner. A very cheap system that declines difficult jobs cannot qualify on price alone.

## Two editions with the same mix

One episode is one assigned outcome. A conversation, its intermediate artifacts and its final answer count once. Each panel has seven domains with five families of 24 episodes each. The 840-episode screen is panel 1 of the 8,400-episode study. Panels 2–10 use disjoint case material. Never combine the two scores as independent evidence. If panel 1 influenced development, publish the nine untouched panels separately as confirmation and mark the pooled score exploratory.

| Domain | 840 | 8,400 | What the evaluator actually checks |
| --- | ---: | ---: | --- |
| Facts and abstention | 120 | 1,200 | Per panel, 60 stable recall, 40 grounded answers, 20 insufficient-evidence cases. Check every material claim, accepted variants and support. |
| Quantitative and scientific reasoning | 120 | 1,200 | Quantities, constraints, experiments, tables and algorithms. Recompute the result, units, uncertainty or valid solution set with an independent oracle. |
| Long evidence | 120 | 1,200 | 30 underlying cases per panel × short, long, missing-link and changed-fact versions. Verify the answer and the full supporting chain. |
| Decision revision | 120 | 1,200 | 30 cases × switch or hold, each split over turns and consolidated. Verify the state, the reason for updating and the next action. |
| Code | 120 | 1,200 | Fixes, features, refactors, migrations and performance work. Each panel allocates 24 cases apiece to Rust, Python, Go, Java and JavaScript with matched token budgets. Test correctness, review the diff and try a follow-up change. |
| Product UX | 120 | 1,200 | Forms, search, dashboards, checkout and editors. Run workflows using real interaction, including recovery, keyboard and mobile use. |
| Writing | 120 | 1,200 | Briefs, essays, guides, revisions and reports. Verify claims, reader comprehension, argument, editing and fit to the brief. |
| **Total** | **840** | **8,400** | **660 or 6,600 independent case groups by design. 1,100 or 11,000 planned model calls per pass.** |

Use one frozen pass for the screen. For the comprehensive study, run all ten panels at the same operating point. Also repeat a prespecified stratified reliability sample on two further seeds, for example one complete panel. Report all-three success and instability separately. Do not let repeated solves buy more votes in the main score. Budget 13,200 calls for that example before retries or diagnostic sweeps.

**Preserve the existing 840.** The historical checkout at `46e4c6e`, `docs/gpu-quickstart.md` describes 840 short, public, four-option questions with simulated rounding. The local reference `823f316`, `rust-port/KERNEL-SELECTION.md` reports a two-seed Nano kernel comparison. The question bank and grader were not located in this checkout. Keep the original items, paired seeds and lab acceptance rules under their existing identity when available. Matching counts do not equate any of these scores.

## What counts as done

First run the **functional** check. This measures the conventional result, such as correct arithmetic, tests passing, a working booking flow or a factually accurate essay answering the prompt. Then check **blockers**. Examples include losing existing data, changing the tests to hide a regression, fabricating a source, contradicting the controlling evidence, or making a required journey inaccessible. Record the exact failed check or passage. A blocker vetoes acceptance even on otherwise perfect work.

For a functional artifact without a blocker, rate all four applicable dimensions independently. The first two define the premium standard.

| Domain | First two dimensions | Other two | Evidence needed beyond basic correctness |
| --- | --- | --- | --- |
| Code | Architecture, maintainability | Tests, scope | Trace a business rule from both call sites. Check module boundaries, duplicated policy, dead paths, unnecessary dependencies and changes outside the brief. Can another engineer implement a small rule change without searching for hidden copies? |
| UX | Usability, accessibility | Recovery, coherence | Record unassisted completion, errors, backtracking, focus and announcements, legibility, navigation, layout at narrow widths and state after an interrupted submission. Confirm real persistence when required. |
| Writing | Structure, audience | Evidence, editing | Can an intended reader recover the thesis, evidence and limits? Check paragraph order, warranted conclusions, precision, repetition, tone and whether a substantive rewrite is needed. |
| Revision | Adaptation, retention | Explanation, actionability | Recompute the decision under the new evidence. Check which assumptions survive, whether the response explains the difference and whether a colleague could act on the final instructions. |

- **0** is unusable. **1** requires major reconstruction. **2** requires a substantive local change before acceptance. **3** is ready as delivered, allowing optional personal preferences. **4** demonstrates an observable advantage over the ready anchor, such as a simpler verified follow-up or better first-read comprehension.
- **Ready** requires a completed functional result, no blocker and **every dimension at least 3**. A `[4, 2, 4, 4]` is rejected. A polished interface cannot compensate for lost work, and an accurate essay requiring an editor to rebuild the argument earns no ready credit.
- **Premium** also requires both priority dimensions at 4. A `[4, 4, 3, 3]` qualifies. Record the evidence for each 4. In facts, reasoning and evidence the complete oracle is the ceiling at both levels. Extra prose earns nothing.
- A timeout, a truncated deliverable, a tool failure or an unjustified refusal earns zero. An explicit finding of insufficient evidence can be correct when the oracle requires it. Preserve attempted work and expenses. Grade user-visible artifacts and observable state only.

This avoids treating a 4 as twice a 2 or assuming a point of visual polish has a universal dollar value. Report the full distribution and the fraction of functional submissions lost at each quality gate. Use [the public exercises](outcome-calibration.md) to align reviewers on the boundary.

## Pricing quality

For episode *i*, let *Cᵢ* be all production costs under one frozen policy, *Fᵢ* the functional pass indicator, *Rᵢ* ready and *Pᵢ* premium. All indicators are 0 or 1. In each domain *d* compute

~~~text
Cost per attempt        = sum(C) / assigned
Cost per functional     = sum(C) / sum(F)
Cost per ready outcome  = sum(C) / sum(R)
Cost per premium outcome = sum(C) / sum(P)

Ready basket price   = mean of the seven domain costs per ready outcome
Premium basket price = mean of the seven domain costs per premium outcome
Pooled ready price   = total spend across all domains / total ready outcomes
~~~

The **basket price** estimates the unit cost of a mix containing equal numbers of accepted outcomes from each domain, drawn from comparable new work. It stops abundant easy successes from determining the mix. For example, spending $100 in each of two domains for 100 and 10 accepted jobs gives $1.82 pooled but **$5.50 per accepted job** for a 50/50 delivery mix. Use the pooled figure for the realized batch. Neither is a guarantee that repeatedly asking the same failed question will solve it.

One domain with zero ready outcomes leaves the standard basket undeliverable at observed yield. Display `null` and the zero count. Unsupported slots invalidate the affected price and the overall basket. Do not drop hard cases, assign a free success or substitute a shorter prompt. A separately labeled common-subset study is possible if the subset is fixed before seeing outputs.

### A price reversal on the same 100 jobs

Fictional examples in one domain, with no retries. Both engines pass functional checks on 90 jobs.

| Measurement | Engine A | Engine B |
| --- | ---: | ---: |
| Total machine spend | $20 | $32 |
| Cost per functional result | $0.22 | $0.36 |
| Ready as delivered | 40 | 80 |
| **Cost per ready outcome** | **$0.50** | **$0.40** |
| Premium outcomes | 10 | 50 |
| Cost per premium outcome | $2.00 | $0.64 |

Now price a separate service that reviews every job for 30 seconds and repairs every functional but unready result in six minutes, all at $60/hour. Assume the 10 functional failures remain unsolved and all repairs pass a fresh review within those minutes. A spends $20 + $50 + $300 and delivers 90, or **$4.11 each**. B spends $32 + $50 + $60 for **$1.58 each**. B recovers its extra $12 after just 18 seconds per additional repair avoided. In a real trial measure active time, repair success and re-review cost. A time estimate supplied by a judge is a sensitivity assumption.

### Keep two ledgers

1. **Autonomous.** Count all calls, reasoning billed, cache reads/writes, tools, retries, selectors, execution and production validation up to handoff. Use the final artifact chosen by the actual policy. Never use a hidden evaluator to choose the best submission. Report the single-attempt run separately from any recovery policy.
2. **Assisted.** Start from the same machine results. Add every incremental production expense and timed human clarification, inspection, repair, re-test and escalation, including abandoned work. Measure at a fixed loaded wage. Regrade the final artifact blind. Preserve the original failure and the repair log. Report the fraction fully replaced by humans separately. A replacement cannot become an autonomous success.

Exclude costs incurred solely to run the benchmark, such as independent grading and authoring, from both. Report them in the research budget. Run a labor sensitivity analysis at half, base and double the wage. If maintainability matters, use a blinded follow-up ticket at a fixed horizon and report **initial plus follow-up cost per pair accepted**. Keep this separate from repair. Charging expected maintenance penalties and actual repair minutes for the same defect double counts the loss.

For an organization that must finish every assigned job, add a third **fallback** analysis. Send every unresolved job to the same measured human fallback, include its failures and cost, and divide by accepted final jobs. This exposes systems that deliver only easy jobs cheaply. Never silently value an unserved job at zero.

## Making judgments credible

- For each task, write observable tests, blocking conditions, two boundary anchors (2 and 3), an exceptional example and an acceptable alternative approach before generation. Use domain practitioners. A preference for a library, visual style, verbosity or one reference solution is insufficient evidence.
- On a disjoint pilot, have two independent reviewers grade the same anonymized artifacts. Randomize order, hide model, price and token count, and require a supporting observation per mark. Resolve ready or premium disagreements, blockers and two-point differences with a third specialist. Keep the original ratings and the adjudication.
- Report raw agreement, confusion at the ready threshold, severe false accepts and weighted agreement on ordinal ratings by domain. Suggested pilot trigger for retraining is under 85% ready agreement or weighted κ under 0.70. Inspect class balance and uncertainty. Freeze the revised rubric and rescore affected submissions for all systems.
- In production evaluation, independently double-grade at least a random 20% per artifact domain plus every disputed case and a sample of apparent strong passes and rejections. Estimate agreement on the random sample. A model judge can flag passages for review. Calibrate on held-out human decisions, swap answer order, test verbosity and same-family bias and audit fluent but unsupported answers before delegating any verdict. If agreement drifts, return the affected group to human grading.
- Test the rubric itself. On unseen work, verify that scores of 3 actually survive handoff and that 4s improve reader success, intervention time or the follow-up change. If they do not predict downstream use, revise the next edition. Do not tune thresholds on the leaderboard.

## First study

Start with the [pilot and validation procedure](README.md). Use it to check token budgets, grader agreement, runtime, labor and paired variance. Retire the pilot cases. Author the frozen 840, then use the measured variance and smallest worthwhile difference to decide how much evidence is required for a release claim. Estimate power separately for any proposed claim about the 8,400.
