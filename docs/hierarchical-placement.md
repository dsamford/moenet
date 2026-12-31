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

### Measured phases in Automatic

Run `moenet report` after a request. The placement table shows median service, the number of batches at each row width, estimated final work and the number of owners each GPU helped. A dash means the value cannot be isolated or does not apply. A single report can show observations below the threshold for changing a layout.

The coordinator learns from complete joined reports while it runs. No new flag is required. Use the normal layer-file path for MXFP4 Nano with automatically timed workers, or enrolled Flash Automatic with matching planner versions. Keep reporting enabled. The coordinator keeps a bounded history in memory and never scans the report directory. A restart clears the history. A manual layer time, a private route or a resident pricing configuration keeps its own cost policy.

* Prefill uses the configured width. Verification uses the actual row count of each verified batch, including rejected proposals. Discarded send-ahead work and partial prefill batches are excluded. A Nano fixed-4 verification has five rows. Flash currently verifies four.
* The measurement is median worker service in milliseconds. It excludes network transit, queue wait and idle time. With a shared handoff, native execution can already be underway when the receiver starts timing, so native time is a lower bound.
* Reports must agree on the batch positions, widths, chain and layer coverage. Missing or truncated data, a changed device binding or a different model cannot supply a calibration. A split owner and its helpers do not train whole-layer rates. The coordinator requires two consistent requests with at least eight samples at each required width. The rate and stage estimates must agree within 10% of the larger value. With incomplete coverage Automatic retains its previous planning method.
* A head-return worker also runs the last two blocks. Its extra cost is the positive difference between measured service and the predicted time for its routed layers alone. The control is the same GPU previously running without the tail, or at least two comparable unsplit workers at that site. The scheduler charges the residual once at the last layer. For a different terminal GPU it uses a matching local peer estimate, or scales by the relative phase rate when only unlike cards have measurements. This is an estimate of extra stage work. It can include differences in clock speed and layer mix.
* Full-return measurements alone cannot price a switch to head return. Automatic keeps its previous method until both phases have measured the final blocks on a worker. In particular, two identical worker cards without an earlier measurement of the last card running plain layers have too few controls. The estimated extra can include fixed handoff time.
* The ordinary Nano resident review can use confirmed measurements between requests. A chain and a loaded Flash route keep their placement until the next admission. To exercise a new cut, complete two equivalent requests, release the resident session, then reconnect the measured roster to the same coordinator process. On systems without stable GPU marks, Nano limits reuse to the current connection. Look for the log line containing `Automatic using confirmed prefill and generation measurements`. Verify the chosen stages on a fresh request.

### HIP helper queues

Flash exact placement uses planner version 4. Every worker must confirm the same version on refresh. If any worker uses an older planner, the coordinator falls back to compatible automatic placement. A fixed expert map requires all workers to agree before assignment.

Automatic exact placement first tries one distinct owner per HIP helper. Several layers from the same owner reuse the relationship. A failed capacity search may retry with sharing for mandatory relief. Explicit maps still take precedence. With overlap enabled, the lab observed 4, 7 and 10 queues on an R9700 with zero, one and two owners respectively on #60. The proposed library change reduced them to 3, 5 and 7. These counts do not determine the latency penalty on another device.

With the proposed library, the [lab's paused-batch measurements](../test/fixtures/automatic-lab.json) on three R9700s showed that adding a second owner increased the helper's own layer time from 1.08 to 1.57 ms for Nano at five rows and from 1.80 to 2.22 ms for Flash at four rows. A second layer from the same owner took the figures to 1.06 and 1.81 ms respectively. These were two starts per setting with overlap enabled. They support limiting distinct owners. They do not establish a whole-round speedup.

During a capacity retry, an owner uses an unshared or already assigned helper first. If that strands another owner the planner retries without that preference. Each optional split must fit the current prefill bottleneck. The helper's own work and all incoming jobs share its service budget. Generation pays for each owner's elapsed time once, including its wait. On public exact plans the coordinator logs the number of owners held back by the HIP rule and the largest single estimated saving still feasible in the final layout. This estimate omits new queue overhead. The candidates can compete for the same memory, so their gains cannot be added.

### Replay checks

Run `node --test test/phase-costs.test.mjs test/phase-samples.test.mjs test/resident-contention.test.mjs`. The saved fixtures contain aggregate service times only. The first two 16K fixed-4 Nano runs on a 5090 and four R9700s calibrate the model. Three later runs test it across two layouts. Mean absolute stage error was 0.453 ms for prefill and 0.199 ms for generation. Reusing the measured prefill rate for generation gave 2.475 ms. Removing the final-block term from the same rate model raised terminal generation error from 0.038 to 0.838 ms.

The [separate Nano lab comparison](https://github.com/dsamford/moenet/pull/35#issuecomment-8246559786) used a 4090 and four R9700s. Adding the median terminal residual from the 5090 runs to the original generation predictions yields 4.488 ms for layout A and 3.788 ms for W. Both are inside the lab's ranges with queues isolated. The ranges cannot establish per-card accuracy. The same correction alone leaves W prefill 0.813 ms below the observed range. Measure the routed layers separately at the prompt width.

On the short four-site Flash report, the final R9700 exceeded matched peers by 0.862 ms for prefill and 1.634 ms for four-row generation. Only two full prompt batches were recorded. This is a diagnostic observation below the calibration threshold. None of these comparisons measures a throughput gain from deploying this change.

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
