# Multi-site placement experiment

Use matched source builds for a trial with four to six sites, including the coordinator. Keep the enrolled workers' normal outbound connections. See [Nano multi-machine operation](more-machines.md) and [automatic Flash sessions](mistral-5-flash.md). Host approvals, cache permissions, hardware qualification and VRAM limits still apply.

| Model | Candidate inventory | Active chain |
| --- | --- | --- |
| Nano layer files | Up to 128 candidate machines and 28 GPUs per host | Up to 28 GPUs including the coordinator, hence at most 27 remote sites |
| Flash | Up to 35 worker sites and 128 remote GPUs total, at most 35 per worker | One coordinator GPU and up to 35 remote GPUs |

These are admission bounds. Each active stage owns at least one routed layer. Each active host owns one consecutive interval. Inventory and calibrated price data must also fit the relevant control messages. Backend, device and driver limits may be lower. There is no support for 128 active Flash stages. A single host registration has one connection for its GPU group.

## What changes

1. Nano compares machine orders and retains candidate interval cuts. It considers every order through five candidates. Above eight candidates, or starting at six with measured peer links, it keeps a bounded set of promising partial chains and a separate set that prioritizes reaching required sites. A fixed machine order bypasses that search.
2. The planner tries every GPU subset through eight remote cards on an elastic Nano host and twelve across Flash sites. Flash retains the earlier enumeration order so workers can replay these assignments. For larger inventories the planner groups candidates by site, compares speed, capacity and combined rankings, and keeps up to four alternatives per active GPU count plus the prior roster. A bounded search can miss a feasible or faster placement. Keep forced sites, explicit expert sets and safety checks in the detailed planner. Use a known feasible roster if the automatic search falls short.
3. A Flash relay can price different orders of intermediate sites from the preceding connection measurements. The first and last sites stay fixed. Through six total sites all intermediate orders are scored. Longer routes keep up to 24 partial orders. Only the best predicted order is preflighted against memory and layer availability. An infeasible reorder leaves the original order intact. Explicit site lists and fixed expert layouts retain their order.
4. Prior peer RTT and available rate samples expire after 15 minutes in coordinator memory. They identify enrolled peers and inform the next placement. Missing measurements use the relay estimate. Fresh negotiation still decides which links carry activations. Workers reproduce a Flash route from the approved inventory and order. There are no changes to token routing, arithmetic or speculative rollback. No expert weights move during inference.

Nano computes a separate relay route over the full eligible roster before introducing peers. Prior observations influence whom to introduce. If a link is missing or warm-up fails, the planner can drop entire machines and use the independent relay choice. It closes peer sockets that the final plan doesn't use.

An offline Flash experiment may supply `peerCosts` on the trial object, for example `[{"ids":["a","b"],"directed":true,"link":"internet","rttMs":20,"mbps":500}]`. Omit `directed` for a symmetric observation. Use the IDs in the probes. The coordinator keeps this evidence out of the assignment.

### HIP helper queues

Flash exact placement uses planner version 3. Every worker must confirm the same version on refresh. If any worker uses an older planner, the coordinator falls back to compatible automatic placement. A fixed expert map instead requires all workers to agree before assignment.

Automatic exact placement first tries one distinct owner per HIP helper. A second owner's process can add enough queues to slow the helper's own worker. Several layers from the same owner reuse the relationship. A failed capacity search may retry with sharing for mandatory relief. Explicit maps still take precedence. This is a provisional scheduling preference based on the lab's R9700 observations. The two-owner queue count and slowdown remain unmeasured. No timing penalty is fabricated.

During a capacity retry, an owner uses an unshared or already assigned helper first. If that strands another owner the planner retries without that preference. To inspect the tradeoff in a local planner test, call `exactLayout` with `diagnostics: true`. Its `hipDiagnostics` reports the number of owners blocked from an optional gain and the largest single estimated saving in microseconds. The candidates may compete for the same memory. Their gains cannot be added together or treated as measured throughput.

## Transport and review boundaries

Normal registration frames remain at 65,536 bytes. An enrolled Flash offer and acknowledgment can negotiate one assignment up to 1,048,576 bytes on the same socket. Older peers keep the small limit. Large meshes introduce peers in waves under the existing deadline. An idle standby link is available for a later boundary without receiving that batch's activations. Compare the saved reports for per-site queues, device times, directed links, probe rates and bytes. The two-site Nano timing export remains a two-site diagnostic.

Two offline interfaces prepare for the lab's private pricing and border work. Neither enables cross-host expert splits.

* `private-price-cost.mjs` and the private placement provider use the same version 1 wire validator. Use `privatePriceSession({model,modelSha256,cards})` once per enrolled connection. Pass each whole-layer reply to the returned function before selecting from split-only replies. Discard the function when the roster changes or the connection ends. Each phase's shares must sum to one. Only legacy untagged inference can have unknown width (`rows: 0`). GPU service on a shared helper accumulates across owners. Generation counts owner elapsed time once. The provider handles discovery, permission, transport and connection quotas.
* `border-cost.mjs` counts proposed MBL1 application bytes beside one activation. The default relay estimate uses 16-product buckets, including the empty case, capped at all jobs for the row count. A full bucket policy always sends all slots. Split messages pay a second header and authentication tag. Average padded sizes locally before quoting, because rounding a mean job count first can hide a bucket transition. Count each physical relay leg when estimating link load. This estimate excludes outer transport overhead.

## Trial sequence

1. Keep the previous small-run build and reports. Use the same model and split digest, prompt, generation limit, rows, pipeline, MTP settings and link formats. Start with a short greedy run and a forced rejection. Confirm the fingerprint, exact layer coverage, expected device PCI identities, available VRAM, rollback and output quality. For mixed hardware record the first differing token and compare a forced prefix.
2. Run four, then five, then six sites. Record cold and warm runs separately. Use the same roster for relay-only and peer-enabled controls. Check actual direct versus relay paths, startup and final bandwidth, queue and GPU times, bytes, prefill and generation rates and peak usage at each site. Count idle links separately from links carrying activations. Log missing samples as unknown.
3. Between requests add or withdraw a spare, then remove an active site and re-admit. Check for stable residency on an unchanged plan and a fresh approved fingerprint after any change. Do not change weights or reassign an in-flight request.
4. Synthetic checks run with Node 22 or newer. Use `node --test test/nano-hierarchy.test.mjs test/flash-hierarchy.test.mjs test/placement-topology.test.mjs test/flash-assignment.test.mjs test/private-price-cost.test.mjs test/border-cost.test.mjs test/gpu-report-multisite.test.mjs`. They establish planner behavior on the fixtures. Measure hardware feasibility and throughput separately.
