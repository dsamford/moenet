# Expert planning and admission

The Rust crate can price, select and check proposed placements from supplied observations. Approved maps become pools for the [stateful reference](CPU.md). Each lane can retain CPU execution or use a [CUDA or stream executor](CUDA.md). Planner outputs still require trusted worker selection, local grants and an authenticated transport. The deployed service uses the original fork. No timing in the [CPU comparison](CONTROLLED.md) measures distributed planning or hardware acceleration.

## Source boundaries

| Source revision | Rust implementation |
| --- | --- |
| `280e070`, `2130a36`, `f449929` and `571579a8a38e363b9396d4f136a0dea6c4c7e51d` | [Resident demand and pricing](src/pricing.rs), [explicit sets](src/exact.rs), [suffix matching](src/placement.rs), [topology and device subsets](src/hierarchy.rs) |
| `2ed8765`, `cfdedf3` and `1b5bce2` | [Same-layout memory estimates and HIP visibility](src/roster.rs) |
| `e655737` and `a4b7a1c7745e5eda6daf3b6cbe68374d6ad31cd9` from the private-prices review | [Owner pricing](src/owner_prices.rs), [quote validation](src/private_price.rs), [per-connection cache](src/private_quotes.rs), [Nano](src/nano_search.rs) and [Flash](src/private_search.rs) admission, [private route and list checks](src/private.rs) |

The revisions belong to distinct development branches. The Rust port combines selected policies. Treat the older [experiment inventory](EXPERTS.md) as historical. The [hardware audit](HARDWARE-PARITY.md) describes what is missing from execution. Device probes, memory figures and topology in Rust tests are synthetic.

## Local and cross-site decisions

1. **Inventory.** Preserve the visible device identity, backend ordinal, PCI address, kernel and architecture. Supply direction-specific link samples. `hierarchy::History` expires samples after 15 minutes and remaps only current members. Topology prices local relay, observed direct links and shared internet bandwidth. Flash reordering preserves the tail. Measured reachability never authorizes a connection.
2. **Select a chain.** `Topology::choose_nano` searches bounded site orders and contiguous assignments. `rank_gpu_subsets` shortlists local card subsets. Timing reports negotiate 35 slots or the legacy eight. A measured value remains associated with the original worker index. Larger rosters use bounded search, with no global optimality guarantee.
3. **Price the work.** Whole, suffix and explicit prices use local counts, calibrated device rates and measured transfer costs. The explicit planner ranks 32-expert tiles with per-record weighting and deterministic ID ties. It distinguishes elapsed decode, prompt and per-device service time, including shared helpers. Pool branches overlap. Legacy Flash prices branches in series. Nano requires eligible branch overlap. The cost model can be wrong even when route selection is numerically exact.
4. **Check placement.** `exact::Catalog::fixed_costs` produces constraints before choosing a partition. `Catalog::choose` rechecks actual ownership, capacity, moves and IPC. `placement::Catalog::new_mixed` prices the applicable transfer paths. Matching uses exhaustive small-site search through eight Nano or twelve Flash slots, then bounded matching with mandatory memory relief. Matching HIP devices prefer a supported pool. The planner favors distinct HIP helpers when feasible.
5. **Bind locally.** `binding::Site::bind_exact` checks the selected moves against approved local evidence. `ExactBinding::check_report` checks native placement and aggregate memory reports before dispatch. Preserve the 16 MiB per directed pair on each endpoint, participating-device reserve and helper allocation bounds. Validate each edge with differing arithmetic separately. `roster::own_cards` computes Linux HIP visibility and remaps ordinals without changing the environment. `ResidentMemory::unloaded` limits credit for released memory to the estimate or the previous same-layout observation.
6. **Execute CPU work.** `Plan::pools` and the private resolvers produce maps indexed by native block. Selection, original slot order and sum order remain with the model. The pool maps schedule logical lanes on the host. They do not transfer weights or launch device kernels.

## Private quotes

The same APIs support an in-memory test and a caller that owns authenticated connections. Keep owner state, local lists, cache and signing material out of public reports. The standalone library makes no network calls.

* Compile an `OwnerPrices` for one consenting site from complete, model-bound profiles. Use `enroll` against the local inventory. Supply the owner's private 32-byte key. The caller manages identity, key lifetime, file creation, consent and transport. Keep the owner object local. Its `answer` callback returns timings and keyed set digests. A site without price consent needs measured whole-layer timings and receives no split requests.
* Use one `private_quotes::Cache` per set of live connections. Call `disconnect` on each teardown or drop the cache. It checks model, site, device roster and shape consistency, stores raw vectors and negative answers, and selects phase widths locally. Do not reuse a disconnected cache. The session limit is 2,400 distinct split questions per site.
* `nano_search::Search::choose` takes a caller-approved chain of up to eight remote sites and 28 total cards. Pass an estimator returning whole-stage bytes and required fetch count for a zero-based, half-open interval, or `None` if the files, device or download policy prevent it. The budget must cover every resident MXFP4 expert in that interval. The search retains up to 32 best prefixes per cut plus a whole candidate, asks about short owners first, and prices ordered helper groups jointly. It retries without optional cushion while preserving IPC reserves. Set the pipeline shape and head location from the approved model policy. File planning, sizing, draft policy and head eligibility remain caller responsibilities.
* `private_search::Search::choose_cached` for Flash accepts a per-interval budget callback. `Budget::stage` includes pinned weight sizes, MTP and head selection, recurrent and attention state, reserve, scratch and download limits. The default allows twelve remote offers. The hierarchical setting admits up to 128 offers and 35 active remote GPUs. The Rust implementation uses the hierarchical subset ranking for its seed. The coordinator compares whole and split candidates, reprices any incumbent and applies the 3% change threshold. Search uses synchronous callbacks. Its candidate order can differ from JS.
* Reparse the output with `private::Route::parse` against the trusted model hash. Supply the actual active roster in route order to `admit`. Keep exact admission as the default. `admit_with_policy` requires both a local grant and an explicit route grant when kernel arithmetic differs. Recheck site identities, base memory, contiguous layer ownership and physical devices before execution. The caller must bind the approved devices to a live session.
* Resolve only the local site's moves with `Admitted::offered_pools` or the matching private document. Live resolution checks the entire ordered helper group and rejects unoffered combinations. `local_file` uses the isolated [private-file reader](private-file/src/lib.rs), with a 16 MiB limit, one regular file, a trusted containing directory, no final symlink and owner-only access. On Windows it checks a protected one-entry user ACL on the open handle. The key and the actual IDs stay local. A private route with no moves requires no file. List writing and rotation are outside the port. Private counters need separate opt-in.

## Evidence and limits

[Integration fixtures](src/private_integration.rs) force two Nano helpers to take 128 experts each when one cannot fit the entire group. Replaying the incumbent uses zero further requests. A whole-only chain asks no one for a price. The Flash test runs the actual owner pricer, coordinator search, route parsing, memory admission and site-local ID resolution. Both paths reject stale or invalid evidence in targeted tests. No live transport or hardware is implied by these fixtures.

[Verus](admission.rs) checks local arithmetic contracts for routed interval growth, retaining at least 32 of 512 experts, payload conservation under incoming and outgoing allocations, IPC and reserve fit, scratch limits and bounded free-memory credit. The [executable harness](check.rs) checks the same functions against widened arithmetic. The full graph search, cost calibration, HMAC implementation, ACL boundary, GEMM arithmetic and cross-machine protocol are outside those proofs.

The Windows validation used Rust 1.97.1, Node 22.23.2 and the [pinned verifier](README.md#reproduce-from-the-project-root). The private-prices branch passed 50 focused JavaScript tests including the quote cache, list, Nano and Flash changes. These upstream tests and independent Rust fixtures do not establish equality on every possible placement. The shared runtime still needs a live differential test with the same profiles, actual kernel selections and recorded routes before replacement.

### Windows checks

| Run | Observed result |
| --- | --- |
| Rust release with all features, CPU-native flags, real local fixtures and `--include-ignored` | 153 passed, none ignored. All 40 Nano MXFP4 blocks reproduced 737,280 native residual values and 560 expert IDs. Both tokenizers matched 1,100 native cases each. |
| Rust release library with default features and no native flags | 131 passed. Three tests needing private inputs were skipped in this configuration and ran in the full suite above. |
| `cargo fmt` and release Clippy with `-D warnings`, both feature sets | Passed |
| `verus --no-cheating --compile rust-port/check.rs` and the compiled harness | 113 verified, zero errors. Executable checks passed. |
| `node --test rust-port/tests/contention.test.mjs` | Three passed |
| Standalone private-file release tests and Clippy | Two tests passed on the host, covering the owner ACL, overbroad grants, links, oversize and redacted errors. Unix untested. |
| Root `npm.cmd test` | 756 passed. The Linux-only import-marker check was skipped on Windows. |

An early Windows file fixture failed because identical allow entries were combined into one. The test now constructs distinct entries. The sandbox did not retain the protected ACL, so the reader rejected its file. A real host run passed without relaxing the reader. A Cargo build also encountered an open Windows executable during a model replay. The full suite passed on retry after that process exited.

Fixture inputs, hashes, local patches and raw outputs remain local under `results/local/rust-pt6` and `results/local/pt6-*`. Checkpoint files and machine-specific paths are excluded from this report. Reproduction uses the [native fixture instructions](tests/native/README.md) and [controlled runner](CONTROLLED.md#reproduce-a-quiet-comparison).
