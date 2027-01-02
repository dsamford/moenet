//! Limit how much of each Flash shard a live CUDA worker keeps mapped
//! after demand reads. The backing file, not copied host weights, remains
//! authoritative. This is independent of GPU slot admission.
use super::{ahead, upload_bounds, DeviceBank, Result, Scores, Source};

type Job = (usize, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    Reuse,
    Decode,
    Overlap,
}

#[derive(Clone, Copy)]
pub(in crate::stage) struct Config {
    share: u64,
    policy: Policy,
}

fn layer_share(bytes: u64, layers: usize) -> Result<u64> {
    let routed = moenet_reference::Family::Flash.routed().len();
    upload_bounds::flash_window_share(bytes, layers, routed)
        .ok_or("invalid Flash layer count".into())
}

fn automatic_budget(layers: usize, total: u64, free: u64, staged: bool) -> Result<Config> {
    let bytes = upload_bounds::flash_host_cap(total, free);
    let share = layer_share(bytes, layers)?;
    let policy = if staged {
        Policy::Overlap
    } else {
        Policy::Decode
    };
    Ok(Config { share, policy })
}

pub(in crate::stage) fn stage_budget(
    layers: usize,
    store: u64,
    automatic: bool,
) -> Result<Option<Config>> {
    let raw = crate::driver::selection::explicit("MOENET_CUDA_WINDOW_MIB")?;
    if automatic
        && raw.is_none()
        && crate::driver::selection::explicit("MOENET_CUDA_WINDOW_POLICY")?.is_none()
    {
        let (_, total, free) = moenet_reference::memory().unwrap_or_default();
        let config = automatic_budget(layers, total, free, super::staging_enabled(true)?)?;
        eprintln!(
            "flash_host_window,automatic,layers,{layers},share,{}",
            config.share
        );
        eprintln!("flash_host_policy,{:?}", config.policy);
        return Ok(Some(config));
    }
    let policy = match crate::driver::selection::explicit("MOENET_CUDA_WINDOW_POLICY")?.as_deref() {
        None | Some("reuse") => Policy::Reuse,
        Some("decode") => Policy::Decode,
        Some("overlap") => Policy::Overlap,
        _ => return Err("MOENET_CUDA_WINDOW_POLICY must be auto, reuse, decode or overlap".into()),
    };
    let Some(raw) = raw else {
        if policy != Policy::Reuse {
            return Err("decode host admission requires MOENET_CUDA_WINDOW_MIB".into());
        }
        return Ok(None);
    };
    if policy == Policy::Overlap && !super::staging_enabled(automatic)? {
        return Err("overlapping Flash reads require MOENET_CUDA_STAGING=1".into());
    }
    let bytes = raw
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .ok_or("invalid MOENET_CUDA_WINDOW_MIB")?;
    if store != 0 {
        return Err("host windows cannot also pin an expert_store_mib prefix".into());
    }
    let share = layer_share(bytes, layers)?;
    eprintln!("flash_host_window,limit,{bytes},layers,{layers},share,{share}");
    eprintln!("flash_host_policy,{policy:?}");
    Ok(Some(Config { share, policy }))
}

struct Admission {
    left: u64,
    limit: u64,
    held: [bool; 512],
    seen: [bool; 512],
}

impl Admission {
    fn new(limit: u64) -> Self {
        Self {
            left: limit,
            limit,
            held: [false; 512],
            seen: [false; 512],
        }
    }

    fn classify(&mut self, id: usize, cost: u64, allow: bool) -> Result<bool> {
        let entry = self.held.get_mut(id).ok_or("invalid mapped expert")?;
        // A one-off miss should not take space away from repeat reads.
        (*entry, self.left) =
            upload_bounds::host_admit(self.left, cost, *entry, allow && self.seen[id]);
        self.seen[id] = true;
        Ok(*entry)
    }

    fn release(&mut self) {
        self.held.fill(false);
        self.left = self.limit;
    }
}

pub(super) struct Windows {
    policy: Policy,
    sweep: bool,
    admission: Admission,
    views: Option<[DeviceBank; 2]>,
    ranked: Vec<Job>,
    retained: Vec<Job>,
    streamed: Vec<Job>,
    splits: u64,
    kept_reads: u64,
    stream_reads: u64,
    trims: u64,
    sweep_reads: [u64; 2],
}

impl Windows {
    pub(super) fn new(config: Config) -> Self {
        Self {
            policy: config.policy,
            sweep: false,
            admission: Admission::new(config.share),
            ranked: vec![],
            views: None,
            retained: vec![],
            streamed: vec![],
            splits: 0,
            kept_reads: 0,
            stream_reads: 0,
            trims: 0,
            sweep_reads: [0; 2],
        }
    }

    pub(super) fn prepare(
        &mut self,
        sources: [&Source; 2],
        jobs: &[Job],
        sweep: bool,
        heat: Option<&Scores>,
    ) -> Result<()> {
        let (page, physical, free) = moenet_reference::memory().unwrap_or((4096, 0, 0));
        let floor = (physical / 16).max(2 << 30);
        if free <= floor && self.views.take().is_some() {
            self.admission.release();
            self.trims += 1;
        }
        let allow = free > floor + (4 << 30);
        let cost =
            upload_bounds::host_pair_charge(sources[0].size as u64, sources[1].size as u64, page)
                .ok_or("invalid mapped expert pair size")?;
        self.schedule(jobs, cost, allow, sweep, heat)?;
        if !self.retained.is_empty() && self.views.is_none() {
            // Only mapping creation is optional. Never retry a failed copy.
            match (sources[0].file.try_window()?, sources[1].file.try_window()?) {
                (Some(a), Some(b)) => self.views = Some([a, b]),
                _ => {
                    self.admission.release();
                    self.retained.clear();
                    self.streamed.clear();
                    self.streamed.extend_from_slice(jobs);
                    self.trims += 1;
                }
            }
        }
        self.splits += 1;
        self.kept_reads += self.retained.len() as u64;
        self.stream_reads += self.streamed.len() as u64;
        if sweep {
            self.sweep_reads[0] += self.retained.len() as u64;
            self.sweep_reads[1] += self.streamed.len() as u64;
        }
        Ok(())
    }

    // Rank competing admissions by route history in decode-aware modes.
    // Rebuild both transfer lists in the supplied file order. Neither the
    // physical slots nor the order of products in the combine changes.
    fn schedule(
        &mut self,
        jobs: &[Job],
        cost: u64,
        allow: bool,
        sweep: bool,
        heat: Option<&Scores>,
    ) -> Result<()> {
        self.retained.clear();
        self.streamed.clear();
        self.sweep = sweep;
        let reserve = self.policy != Policy::Reuse;
        let bank = &mut self.admission;
        let room = allow && upload_bounds::host_room(bank.limit, bank.left, cost, reserve && sweep);
        let admitted = if let Some(scores) = heat.filter(|_| reserve && room && jobs.len() > 1) {
            self.ranked.clear();
            self.ranked.extend_from_slice(jobs);
            self.ranked.sort_unstable_by_key(|&(id, _)| {
                (std::cmp::Reverse(scores.get(id).copied().unwrap_or(0)), id)
            });
            &self.ranked[..]
        } else {
            jobs
        };
        for &(id, _) in admitted {
            let fits =
                room && upload_bounds::host_room(bank.limit, bank.left, cost, reserve && sweep);
            bank.classify(id, cost, fits)?;
        }
        for &(id, slot) in jobs {
            if bank.held[id] {
                self.retained.push((id, slot));
            } else {
                self.streamed.push((id, slot));
            }
        }
        Ok(())
    }

    pub(super) fn visit(
        &self,
        side: usize,
        source: &DeviceBank,
        staged: bool,
        mut fill: impl FnMut(&DeviceBank, &[Job]) -> Result<()>,
    ) -> Result<()> {
        // If a temporary view cannot be created, use the original
        // authenticated bank. The fill below must still succeed exactly once.
        let transient = if self.streamed.is_empty() {
            None
        } else {
            source.try_window()?
        };
        if staged
            && self.policy == Policy::Overlap
            && transient.is_some()
            && !self.sweep
            && !self.streamed.is_empty()
            && !self.retained.is_empty()
        {
            let pair = self.views.as_ref().ok_or("missing retained mapping")?;
            let transient = transient.as_ref().unwrap_or(source);
            ahead::during_retained(transient, &self.streamed, self.retained.len(), || {
                fill(&pair[side], &self.retained)
            })?;
            return fill(transient, &self.streamed);
        }
        if !self.retained.is_empty() {
            let pair = self.views.as_ref().ok_or("missing retained mapping")?;
            fill(&pair[side], &self.retained)?;
        }
        if !self.streamed.is_empty() {
            // No CUDA pointer refers to this view. The synchronous staging
            // copy and all speculative page hints finish inside fill().
            fill(transient.as_ref().unwrap_or(source), &self.streamed)?;
        }
        Ok(())
    }

    pub(super) fn audit(&self, block: usize) {
        let [held, temp] = self.sweep_reads;
        eprintln!(
            "flash_host_phase,block,{block},sweep_kept,{held},sweep_streamed,{temp},other_kept,{},other_streamed,{}",
            self.kept_reads - held,
            self.stream_reads - temp
        );
        eprintln!(
            "flash_host_reads,block,{block},charged,{},persistent,{},streamed,{},waves,{},trims,{}",
            self.admission.limit - self.admission.left,
            self.kept_reads,
            self.stream_reads,
            self.splits,
            self.trims
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_windows_share_one_allowance_even_on_unequal_cards() -> Result<()> {
        let n = moenet_reference::Family::Flash.routed().len();
        for budget in [0, 1 << 20, 65536 << 20, u64::MAX] {
            let one = layer_share(budget, n)?;
            for a in 1..n {
                let b = n - a;
                let held = layer_share(budget, a)? * a as u64 + layer_share(budget, b)? * b as u64;
                assert_eq!(held, one * n as u64);
                assert!(held <= budget && budget - held < n as u64);
            }
        }
        assert!(layer_share(0, 0).is_err());
        assert!(layer_share(1 << 20, n + 1).is_err());
        Ok(())
    }

    #[test]
    fn automatic_windows_share_one_budget_and_respect_pressure() -> Result<()> {
        let gib = 1u64 << 30;
        let count = moenet_reference::Family::Flash.routed().len();
        let one = automatic_budget(count, 256 * gib, 240 * gib, true)?;
        let a = automatic_budget(8, 256 * gib, 240 * gib, true)?;
        let b = automatic_budget(count - 8, 256 * gib, 240 * gib, true)?;
        assert_eq!((a.share, b.share), (one.share, one.share));
        assert_eq!(one.share, 64 * gib / count as u64);
        assert_eq!(one.policy, Policy::Overlap);
        let small = automatic_budget(1, 32 * gib, 12 * gib, false)?;
        assert_eq!(small.share, 4 * gib / count as u64);
        assert_eq!(small.policy, Policy::Decode);
        assert_eq!(automatic_budget(1, 0, 0, true)?.share, 0);
        assert_eq!(automatic_budget(1, 32 * gib, 8 * gib, true)?.share, 0);
        assert_eq!(
            automatic_budget(1, 32 * gib, 30 * gib, true)?.share,
            16 * gib / count as u64
        );
        assert!(automatic_budget(0, 0, 0, true).is_err());
        assert!(automatic_budget(count + 1, 0, 0, true).is_err());
        Ok(())
    }

    #[test]
    fn pooled_prompt_reserves_room_for_decode_without_reordering_transfers() {
        let mut scores = [0; 512];
        scores[511] = 9;
        scores[71] = 6;
        let jobs = [(3, 27), (71, 12), (212, 0), (511, 4)];
        for policy in [Policy::Decode, Policy::Overlap] {
            let mut w = Windows::new(Config { share: 300, policy });
            w.schedule(&jobs, 100, true, true, Some(&scores)).unwrap();
            assert_eq!(w.streamed, jobs);
            w.schedule(&jobs, 100, true, true, Some(&scores)).unwrap();
            assert_eq!(w.retained, [(511, 4)]);
            assert_eq!(w.streamed, jobs[..3]);
            assert_eq!(w.admission.left, 200);
            w.schedule(&jobs, 100, true, false, Some(&scores)).unwrap();
            assert_eq!(w.retained, [(3, 27), (71, 12), (511, 4)]);
            assert_eq!(w.streamed, [(212, 0)]);
            assert_eq!(w.admission.left, 0);
            w.schedule(&[(71, 83), (212, 11)], 100, false, true, None)
                .unwrap();
            assert_eq!(w.retained, [(71, 83)]);
            assert_eq!(w.streamed, [(212, 11)]);
            assert_eq!(w.admission.left, 0);
            assert!(w.schedule(&[(512, 0)], 100, true, true, None).is_err());
        }
        let mut w = Windows::new(Config {
            share: 300,
            policy: Policy::Reuse,
        });
        for _ in 0..2 {
            w.schedule(&jobs, 100, true, true, Some(&scores)).unwrap();
        }
        assert_eq!(w.retained, jobs[..3]);
        assert_eq!(w.streamed, [(511, 4)]);
    }
    #[test]
    fn phase_cap_uses_whole_pairs_including_at_integer_boundaries() {
        for limit in [0, 1, 2, 3, 5, 10, usize::MAX as u64] {
            for left in [0, 1, 2, limit / 3, limit, u64::MAX] {
                for cost in [0, 1, 2, limit / 3, limit, u64::MAX] {
                    for sweep in [false, true] {
                        let feasible = cost > 0
                            && cost <= left
                            && left <= limit
                            && (!sweep
                                || (limit - left) as u128 + cost as u128 <= (limit / 3) as u128);
                        assert_eq!(upload_bounds::host_room(limit, left, cost, sweep), feasible);
                    }
                }
            }
        }
    }

    #[test]
    fn views_charge_pairs_only_once_and_release_on_pressure() {
        let mut bank = Admission::new(200);
        for id in [7, 511, 8] {
            assert!(!bank.classify(id, 100, true).unwrap());
        }
        assert!(!bank.classify(7, 100, false).unwrap());
        assert!(bank.classify(7, 100, true).unwrap());
        assert!(bank.classify(7, 100, false).unwrap());
        assert_eq!(bank.left, 100);
        assert!(bank.classify(511, 100, true).unwrap());
        assert!(!bank.classify(8, 100, true).unwrap());
        assert!(bank.classify(512, 100, true).is_err());
        bank.release();
        assert_eq!(bank.left, 200);
        assert!(!bank.classify(511, 100, false).unwrap());
        assert!(bank.classify(8, 100, true).unwrap());
        assert!(!Admission::new(0).classify(1, 100, true).unwrap());
    }
    #[test]
    fn window_share_covers_page_straddles() {
        let cost = upload_bounds::host_pair_charge(5849088, 5849088, 4096).unwrap();
        assert_eq!(cost, 11698176 + 4 * 4095);
        for n in [1, 36, 512] {
            let budget = 48u64 << 30;
            let share = upload_bounds::host_share(budget, n).unwrap();
            assert!((share / cost) * cost * n as u64 <= budget);
        }
        assert_eq!(upload_bounds::host_share(1, 0), None);
        assert_eq!(upload_bounds::host_pair_charge(u64::MAX, 1, 4096), None);
    }
}
