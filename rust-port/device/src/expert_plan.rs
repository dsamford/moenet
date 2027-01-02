//! Pages a stage's experts without settings when its blocks do not fit on
//! the card, but system memory can hold most of them. A plan that names any
//! expert setting itself stays as it is.
use super::*;

/// Rows per pass at most. Beyond that, nearly every expert is used in every
/// pass, and the work grows with the rows alone.
const PASS: usize = 16 << 10;
/// Fewer own slots than this cost decode more than a pool gains.
const SLOTS: usize = 64;
/// The first routed blocks of a model use its experts more evenly than the
/// later ones, so they gain most from slots. This many get twice as many.
pub(crate) const EARLY: usize = 3;

#[derive(Clone)]
pub(crate) enum BlockSlots {
    Auto,
    Blocks(std::collections::BTreeMap<usize, usize>),
}

/// By hand, as serde's untagged enums can't read numbers as keys.
impl<'de> serde::Deserialize<'de> for BlockSlots {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        if v == "auto" {
            return Ok(Self::Auto);
        }
        let blocks = serde_json::from_value(v).map_err(|_| {
            serde::de::Error::custom(
                "`block_slots` must be \"auto\" or a number of slots per block",
            )
        })?;
        Ok(Self::Blocks(blocks))
    }
}

/// What `page_if_needed` did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Paged {
    No,
    Yes,
    /// The stage is paged, but only without the drafter on its card.
    Alone,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    slots: usize,
    pass: Option<usize>,
}

/// The most slots within the budget, by a price that grows evenly with them.
fn slots(budget: u64, mut price: impl FnMut(usize) -> Result<u64>) -> Result<usize> {
    let (one, two) = (price(1)?, price(2)?);
    let step = two.checked_sub(one).filter(|n| *n > 0);
    let step = step.ok_or("experts without a price")?;
    let Some(left) = budget.checked_sub(one) else {
        return Ok(0);
    };
    let n = (1 + left / step).min(512) as usize;
    Ok(if price(n)? <= budget { n } else { n - 1 })
}

/// Layer by layer with the widest pass if its pool leaves enough slots.
fn search(
    budget: u64,
    pass: Option<usize>,
    mut price: impl FnMut(Fit) -> Result<u64>,
) -> Result<Option<Fit>> {
    for (pass, least) in [(pass, SLOTS), (None, 1)] {
        let slots = slots(budget, |slots| price(Fit { slots, pass }))?;
        if slots >= least {
            return Ok(Some(Fit { slots, pass }));
        }
    }
    Ok(None)
}

/// What a drafter on the same card costs the target.
fn shared(fit: Fit, alone: Fit) -> String {
    let batches = match (alone.pass, fit.pass) {
        (Some(_), None) => {
            " Long prompts also go batch by batch instead of layer by layer, which is slower."
        }
        _ => "",
    };
    format!(
        "The drafter shares this card, so {} instead of {} of 512 experts per layer stay on it on average, and the others are copied from system memory when needed.{batches} In \"draft\", a \"depth\" below 3 or \"extend\": false means fewer copies. Leaving out \"draft\" or a smaller \"budget_mib\" there leaves more room for experts.",
        fit.slots, alone.slots
    )
}

impl Stage {
    /// GPU slots of one block, if its experts are paged.
    pub(crate) fn slots_of(&self, block: usize) -> Option<usize> {
        let own = match &self.block_slots {
            Some(BlockSlots::Blocks(slots)) => slots.get(&block),
            _ => None,
        };
        self.expert_slots.map(|n| own.copied().unwrap_or(n))
    }

    /// Whether the plan asks for the automatic split.
    pub(crate) fn asks_to_favour(&self) -> bool {
        matches!(self.block_slots, Some(BlockSlots::Auto))
    }

    /// Give the model's first routed blocks up to twice the slots of the
    /// others, within the memory that the even split takes.
    pub(crate) fn favour(
        &mut self,
        early: &[usize],
        price: impl Fn(&Self) -> Result<u64>,
    ) -> Result<()> {
        let here = |b: &&usize| (self.first..self.end).contains(*b);
        let early: Vec<usize> = early.iter().filter(here).copied().collect();
        let Some(even) = self.expert_slots.filter(|n| (SLOTS..512).contains(n)) else {
            return Ok(());
        };
        if early.is_empty() || matches!(self.block_slots, Some(BlockSlots::Blocks(_))) {
            return Ok(());
        }
        let most = price(self)?;
        let at = |n: usize| {
            let mut s = self.clone();
            let twice = (2 * n).min(512);
            s.expert_slots = Some(n);
            let slots = early.iter().map(|b| (*b, twice)).collect();
            s.block_slots = Some(BlockSlots::Blocks(slots));
            s
        };
        // The price grows with n, so halve what is open.
        let (mut low, mut high) = (0, even);
        while low < high {
            let n = (low + high).div_ceil(2);
            if price(&at(n))? <= most {
                low = n;
            } else {
                high = n - 1;
            }
        }
        // Nothing to gain if the stage has hardly any other blocks.
        if 2 * low > even {
            *self = at(low);
            eprintln!(
                "expert_slots,blocks,{early:?},each,{},others,{low},even,{even}",
                (2 * low).min(512)
            );
        }
        Ok(())
    }

    /// For a price of its own. Pricing refuses whatever exceeds the budget.
    pub(crate) fn unlimited(&mut self) {
        self.device.budget_mib = 1 << 40;
    }

    /// Whether the plan itself pages experts.
    pub(crate) fn pages(&self) -> bool {
        self.expert_slots.is_some()
    }

    /// Whether to lock memory unasked. On Windows, CUDA's store also competes
    /// for commit, so the plan decides. No Intel card has run without
    /// settings yet.
    fn stores(&self) -> bool {
        let backend = self.device.backend.as_str();
        cfg!(target_os = "linux") && matches!(backend, "cuda" | "hip")
    }
    /// The most that this stage can put on its card now, if that is known.
    pub(crate) fn ceiling(&self) -> Result<Option<u64>> {
        if self.device.backend != "hip" || self.sets_experts() {
            return Ok(None);
        }
        self.device.room()
    }
    /// What the slots of paged experts take when HIP rounds them up.
    pub(super) fn rounds(&self, files: &[Gguf], layers: &[Layer]) -> u64 {
        let Some(slots) = self.expert_slots else {
            return 0;
        };
        let mut more = 0;
        for l in layers.iter().filter(|l| l.split.is_none()) {
            for name in ["ffn_up_exps", "ffn_down_exps"] {
                let name = format!("blk.{}.{name}.weight", l.block.id);
                if let Some(size) = files.iter().find_map(|f| f.tensor_bytes(&name).ok()) {
                    let size = size / 512 * slots as u64;
                    more += size.next_multiple_of(HIP_UNIT) - size;
                }
            }
        }
        more
    }
    /// Bytes of all paged experts at any number of slots.
    fn expert_bytes(&self, price: &mut impl FnMut(&Self) -> Result<u64>) -> Result<u64> {
        let mut s = self.clone();
        (s.pass_rows, s.expert_pool_slots) = (None, None);
        let mut at = |n| {
            s.expert_slots = Some(n);
            price(&s)
        };
        // All slots of every layer are all its experts.
        let (one, all) = (at(1)?, at(512)?);
        Ok(all.saturating_sub(one) / 511 * 512)
    }

    /// Lock up to `room` bytes that the plan did not ask for, and say so.
    fn lock(&mut self, room: u64, experts: u64, why: &str) {
        self.expert_store_mib = Some(room >> 20);
        let gb = |n: u64| n as f64 / 1e9;
        eprintln!(
            "Locking up to {:.1} GB of system memory for {:.1} GB of experts, because {why}. \"expert_store_mib\": 0 in the stage turns this off, a number limits it.",
            gb(room.min(experts)),
            gb(experts)
        );
    }

    fn sets_experts(&self) -> bool {
        self.expert_slots.is_some()
            || matches!(&self.block_slots, Some(BlockSlots::Blocks(m)) if !m.is_empty())
            || self.pass_rows.is_some()
            || self.expert_store_mib.is_some()
            || self.expert_pool_slots.is_some()
            || !self.expert_order.is_empty()
            || !self.helpers.is_empty()
            || !self.offloaded.is_empty()
    }

    /// Decides what the plan leaves open about experts that do not fit, and
    /// returns whether it paged them. `price` gives the bytes on the card at a
    /// tile width. Blocks that fit at `least` rows stay on the card, otherwise
    /// tiles get `tile` rows. `sweeps` is whether the session can go layer by
    /// layer. At most `room` bytes of system memory are locked unasked.
    /// `beside` is what a drafter leaves on the card. It costs the target
    /// slots, and has to go if too few would be left. `ceiling` limits the
    /// budget to what the card can hold.
    pub(crate) fn page_if_needed(
        &mut self,
        capacity: usize,
        (least, tile): (usize, usize),
        sweeps: bool,
        (room, beside, ceiling): (u64, Option<u64>, Option<u64>),
        mut price: impl FnMut(&Self, usize) -> Result<u64>,
    ) -> Result<Paged> {
        if !self.stores() {
            return Ok(Paged::No);
        }
        let mut price = |s: &Self, tile| {
            let mut s = s.clone();
            s.unlimited();
            price(&s, tile)
        };
        if self.expert_slots.is_some() && self.expert_store_mib.is_none() {
            // The price also checks the plan. Its caller reports an error.
            match self.expert_bytes(&mut |s| price(s, least)) {
                Ok(0) | Err(_) => {}
                Ok(n) => self.lock(room, n, "the plan pages them without a store"),
            }
            return Ok(Paged::No);
        }
        let mut budget = self.device.budget()?;
        if let Some(n) = ceiling {
            // Without experts that wait elsewhere, no slots are rounded up.
            let blocks = (self.end - self.first) as u64;
            budget = budget.min(n.saturating_sub(HIP_BLOCK * blocks));
        }
        if self.sets_experts() {
            return Ok(Paged::No);
        }
        let whole = price(self, least)?;
        if whole <= budget {
            return Ok(Paged::No);
        }
        let most = capacity.min(PASS) / tile * tile;
        let pass = Some(most).filter(|n| sweeps && *n > tile);
        let mut paged = self.clone();
        paged.expert_store_mib = Some(room >> 20);
        let Ok(experts) = paged.expert_bytes(&mut |s| price(s, tile)) else {
            return Ok(Paged::No);
        };
        // A budget may take all memory beside the reserve, but the runtime
        // takes some more, and rounds up the slots of both expert matrices.
        let mut beside = beside;
        if self.device.backend == "hip" {
            let blocks = (self.end - self.first) as u64;
            let share = (HIP_BLOCK_DOT + 2 * HIP_UNIT) * blocks;
            if let Some(n) = ceiling {
                budget = budget.min(n.saturating_sub(share));
            }
            // A part is in the drafter's own share already.
            beside = beside.map(|n| n.saturating_sub(share.saturating_sub(HIP_RUNTIME)));
        }
        let mut fit = |budget| {
            search(budget, pass, |fit| {
                paged.expert_slots = Some(fit.slots);
                paged.pass_rows = fit.pass;
                price(&paged, tile)
            })
        };
        // No paged layer, or not even one slot each. The caller reports what
        // the plan needs.
        let Ok(Some(alone)) = fit(budget) else {
            return Ok(Paged::No);
        };
        let both = match beside.filter(|n| *n < budget) {
            Some(n) => fit(n)?.filter(|f| f.slots >= SLOTS.min(alone.slots)),
            None => Some(alone),
        };
        let fit = both.unwrap_or(alone);
        if room < experts / 2 {
            eprintln!("experts_paged,no,system_memory,{room},experts,{experts}");
            return Ok(Paged::No);
        }
        paged.expert_slots = Some(fit.slots);
        paged.pass_rows = fit.pass;
        let why = format!(
            "the blocks need {:.1} GB and the card has room for {:.1} GB",
            whole as f64 / 1e9,
            budget as f64 / 1e9
        );
        paged.lock(room, experts, &why);
        eprintln!(
            "experts_paged,automatic,slots,{},pass_rows,{}",
            fit.slots,
            fit.pass.unwrap_or(0)
        );
        *self = paged;
        if both.is_none() {
            eprintln!(
                "Going on without the drafter: beside it, fewer than {} of 512 experts per layer fit on the card, and {} fit without it. A smaller \"budget_mib\" in \"draft\", a larger one in the stage or another card keeps it. \"depth\" and \"extend\" do not change its size.",
                SLOTS.min(alone.slots),
                alone.slots
            );
            return Ok(Paged::Alone);
        }
        if fit != alone {
            eprintln!("{}", shared(fit, alone));
        }
        Ok(Paged::Yes)
    }
}

#[cfg(test)]
impl Stage {
    pub(crate) fn local_blocks(&self) -> usize {
        self.end - self.first - self.offloaded.iter().map(|r| r.len()).sum::<usize>()
    }
    pub(crate) fn slots_or(&self, all: usize) -> usize {
        self.expert_slots.unwrap_or(all)
    }
    pub(crate) fn stores_experts(&self) -> bool {
        self.expert_store_mib.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drafter_on_the_same_card_is_explained() {
        let fit = |slots, pass| Fit { slots, pass };
        let text = shared(fit(160, Some(9216)), fit(192, Some(9216)));
        assert!(text.contains("so 160 instead of 192 of 512 experts"));
        assert!(!text.contains("batch by batch"));
        for setting in ["\"depth\"", "\"extend\"", "\"draft\"", "\"budget_mib\""] {
            assert!(text.contains(setting), "{setting}");
        }
        assert!(shared(fit(70, None), fit(100, Some(9216))).contains("batch by batch"));
    }

    // 28 layers with 3.3 MB per slot, and pools of 512 slots.
    fn nano(fit: Fit) -> Result<u64> {
        let pools = u64::from(fit.pass.is_some());
        let rows = fit.pass.map_or(0, |n| n as u64 * 36_864);
        Ok(7_900_000_000 + (28 * fit.slots as u64 + 512 * pools) * 3_342_336 + rows)
    }

    #[test]
    fn the_widest_way_that_fits_wins_and_never_exceeds_the_budget() {
        for mib in (7_000..60_000).step_by(500) {
            let budget = mib << 20;
            let Some(fit) = search(budget, Some(8192), nano).unwrap() else {
                assert!(budget < 8_000_000_000);
                continue;
            };
            assert!(nano(fit).unwrap() <= budget, "{mib} {fit:?}");
            let more = Fit {
                slots: fit.slots + 1,
                ..fit
            };
            assert!(fit.slots == 512 || nano(more).unwrap() > budget);
        }
        let on = |mib: u64| search(mib << 20, Some(8192), nano).unwrap().unwrap();
        assert!(on(28_600).pass == Some(8192) && on(28_600).slots >= 180);
        assert_eq!(on(16_000).pass, Some(8192));
        assert_eq!(on(12_000).pass, None);
    }

    /// Like the real price, this one refuses what exceeds the budget.
    fn real(s: &Stage, tile: usize) -> Result<u64> {
        let fit = Fit {
            slots: s.expert_slots.unwrap_or(512),
            pass: s.pass_rows,
        };
        let bytes = nano(fit)? + tile as u64;
        if bytes > s.device.budget()? {
            return Err("insufficient device budget".into());
        }
        Ok(bytes)
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn blocks_far_beyond_the_budget_are_paged_unless_the_plan_decides() {
        let stage = |backend: &str, more: &str| -> Stage {
            serde_json::from_str(&format!(
                r#"{{"first":0,"end":40,"device":{{"backend":"{backend}","index":0,"product":"x","budget_mib":28600}}{more}}}"#
            ))
            .unwrap()
        };
        let go = |s: &mut Stage, room: u64| {
            let rows = (16, 1024);
            let paged = s.page_if_needed(9216, rows, true, (room << 30, None, None), real);
            paged.unwrap() == Paged::Yes
        };
        let mut s = stage("hip", "");
        assert!(go(&mut s, 60));
        assert_eq!(
            (s.pass_rows, s.expert_store_mib),
            (Some(9216), Some(60 << 10))
        );
        assert!(real(&s, 1024).is_ok() && s.expert_slots > Some(180));
        let mut s = stage("intel", "");
        assert!(!go(&mut s, 60) && s.expert_slots.is_none());
        for (more, room) in [("", 20), (r#","expert_store_mib":0"#, 60)] {
            let mut s = stage("hip", more);
            assert!(!go(&mut s, room) && s.expert_slots.is_none());
        }
        // A drafter takes slots first, and goes when too few are left.
        let pair = |gib: u64| {
            let mut s = stage("hip", "");
            let all = (60 << 30, Some(gib << 30), None);
            let paged = s.page_if_needed(9216, (16, 1024), true, all, real);
            (paged.unwrap(), s.expert_slots.unwrap(), s.pass_rows)
        };
        let (paged, slots, pass) = pair(22);
        assert!(paged == Paged::Yes && (130..150).contains(&slots) && pass.is_some());
        let (paged, slots, pass) = pair(14);
        assert!(paged == Paged::Yes && (64..90).contains(&slots) && pass.is_none());
        assert!(pair(10).0 == Paged::Alone && pair(0).1 > 180);
        assert!(pair(40).0 == Paged::Yes && pair(40).1 == pair(0).1);
        // The budget is more than the card can hold beside the runtime.
        let capped = |gib: u64| {
            let mut s = stage("hip", "");
            let all = (60 << 30, None, Some(gib << 30));
            s.page_if_needed(9216, (16, 1024), true, all, real).unwrap();
            s.expert_slots
        };
        assert_eq!(capped(40), Some(pair(0).1));
        assert!((120..150).contains(&capped(22).unwrap()));
        let mut s = stage("hip", r#","expert_slots":64"#);
        assert!(!go(&mut s, 60) && s.expert_store_mib == Some(60 << 10));
    }

    #[test]
    fn early_blocks_get_more_slots_within_the_same_memory() {
        let routed = Family::Nano.routed();
        let price = |s: &Stage| {
            let here = routed.iter().filter(|b| (s.first..s.end).contains(*b));
            Ok(here.map(|b| s.slots_of(*b).unwrap() as u64).sum::<u64>())
        };
        let run = |first: usize, slots: usize, more: &str| {
            let mut s: Stage = serde_json::from_str(&format!(
                r#"{{"first":{first},"end":40,"expert_slots":{slots},"device":{{"backend":"hip","index":0,"product":"x","budget_mib":1}}{more}}}"#
            ))
            .unwrap();
            let before = price(&s).unwrap();
            s.favour(&routed[..EARLY], price).unwrap();
            let after = price(&s).unwrap();
            // Less than one slot per block may be left over.
            assert!(after <= before && before - after < 33 + 2, "{slots}");
            s
        };
        for slots in [64, 110, 172, 213, 300, 400, 511] {
            let s = run(0, slots, "");
            let (early, late) = (s.slots_of(3).unwrap(), s.slots_of(30).unwrap());
            assert_eq!(early, (2 * late).min(512));
            assert!(early > slots && late <= slots);
        }
        // Too few slots, all experts, none of these blocks, or the plan's own word.
        for (first, slots, more) in [
            (0, 63, ""),
            (0, 512, ""),
            (20, 200, ""),
            (0, 200, r#","block_slots":{}"#),
        ] {
            assert_eq!(run(first, slots, more).slots_of(30), Some(slots));
        }
        assert_eq!(
            run(0, 200, r#","block_slots":{"3":300}"#).slots_of(3),
            Some(300)
        );
    }
}
