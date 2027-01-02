//! Pages a stage's experts without settings when its blocks do not fit on
//! the card, but system memory can hold most of them. A plan that names any
//! expert setting itself stays as it is.
use super::*;

/// Rows per pass at most. Beyond that, nearly every expert is used in every
/// pass, and the work grows with the rows alone.
const PASS: usize = 16 << 10;
/// Fewer own slots than this cost decode more than a pool gains.
const SLOTS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    slots: usize,
    pass: Option<usize>,
    ahead: bool,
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

/// Layer by layer with the widest pass, loading ahead if there is room for
/// the second pool, otherwise simpler.
fn search(
    budget: u64,
    pass: Option<usize>,
    ahead: bool,
    mut price: impl FnMut(Fit) -> Result<u64>,
) -> Result<Option<Fit>> {
    let ways = [(pass, ahead), (pass, false), (None, false)];
    for (i, (pass, ahead)) in ways.into_iter().enumerate() {
        let n = slots(budget, |slots| price(Fit { slots, pass, ahead }))?;
        if n >= if i < 2 { SLOTS } else { 1 } {
            let slots = n;
            return Ok(Some(Fit { slots, pass, ahead }));
        }
    }
    Ok(None)
}

impl Stage {
    /// Whether the page-locked store works here without being sized. On
    /// Windows, CUDA's store also competes for commit, so the plan decides.
    fn stores(&self) -> bool {
        let backend = self.device.backend.as_str();
        cfg!(target_os = "linux") && matches!(backend, "cuda" | "hip" | "intel")
    }
    /// Bytes of all paged experts at any number of slots.
    fn expert_bytes(&self, price: &mut impl FnMut(&Self) -> Result<u64>) -> Result<u64> {
        let mut s = self.clone();
        (s.pass_rows, s.pass_ahead, s.expert_pool_slots) = (None, false, None);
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
            || self.pass_rows.is_some()
            || self.expert_store_mib.is_some()
            || self.expert_pool_slots.is_some()
            || !self.expert_order.is_empty()
            || !self.expert_store_cards.is_empty()
            || !self.helpers.is_empty()
            || !self.offloaded.is_empty()
    }

    /// Decides what the plan leaves open about experts that do not fit, and
    /// returns whether it paged them. `price` gives the bytes on the card at a
    /// tile width. Blocks that fit at `least` rows stay on the card, otherwise
    /// tiles get `tile` rows. `sweeps` is whether the session can go layer by
    /// layer. At most `room` bytes of system memory are locked unasked.
    pub(crate) fn page_if_needed(
        &mut self,
        capacity: usize,
        (least, tile): (usize, usize),
        sweeps: bool,
        room: u64,
        mut price: impl FnMut(&Self, usize) -> Result<u64>,
    ) -> Result<bool> {
        if !self.stores() {
            return Ok(false);
        }
        if self.expert_slots.is_some() && self.expert_store_mib.is_none() {
            // The price also checks the plan. Its caller reports an error.
            if let Ok(experts) = self.expert_bytes(&mut |s| price(s, least)) {
                self.lock(room, experts, "the plan pages them without a store");
            }
            return Ok(false);
        }
        let budget = self.device.budget()?;
        if self.sets_experts() {
            return Ok(false);
        }
        let whole = price(self, least)?;
        if whole <= budget {
            return Ok(false);
        }
        let hip = self.device.backend == "hip";
        // No Intel card has run a prompt layer by layer yet.
        let most = capacity.min(PASS) / tile * tile;
        let pass = Some(most).filter(|n| self.device.backend != "intel" && sweeps && *n > tile);
        let mut paged = self.clone();
        paged.expert_store_mib = Some(room >> 20);
        let fit = search(budget, pass, hip && pass.is_some(), |fit| {
            paged.expert_slots = Some(fit.slots);
            paged.pass_rows = fit.pass;
            paged.pass_ahead = fit.ahead;
            price(&paged, tile)
        });
        // No paged layer, or not even one slot each. The caller reports what
        // the plan needs.
        let Ok(Some(fit)) = fit else {
            return Ok(false);
        };
        let experts = paged.expert_bytes(&mut |s| price(s, tile))?;
        if room < experts / 2 {
            eprintln!("experts_paged,no,system_memory,{room},experts,{experts}");
            return Ok(false);
        }
        paged.expert_slots = Some(fit.slots);
        paged.pass_rows = fit.pass;
        paged.pass_ahead = fit.ahead;
        let why = format!(
            "the blocks need {:.1} GB and the card's budget is {:.1} GB",
            whole as f64 / 1e9,
            budget as f64 / 1e9
        );
        paged.lock(room, experts, &why);
        eprintln!(
            "experts_paged,automatic,slots,{},pass_rows,{},ahead,{}",
            fit.slots,
            fit.pass.unwrap_or(0),
            fit.ahead
        );
        *self = paged;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 28 layers with 3.3 MB per slot, and pools of 512 slots.
    fn nano(fit: Fit) -> Result<u64> {
        let pools = fit.pass.map_or(0, |_| 1 + u64::from(fit.ahead));
        let rows = fit.pass.map_or(0, |n| n as u64 * 36_864);
        Ok(7_900_000_000 + (28 * fit.slots as u64 + 512 * pools) * 3_342_336 + rows)
    }

    #[test]
    fn the_widest_way_that_fits_wins_and_never_exceeds_the_budget() {
        for mib in (7_000..60_000).step_by(500) {
            let budget = mib << 20;
            let Some(fit) = search(budget, Some(8192), true, nano).unwrap() else {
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
        let on = |mib: u64| search(mib << 20, Some(8192), true, nano).unwrap().unwrap();
        assert!(on(28_600).ahead && on(28_600).slots >= 160);
        assert_eq!((on(16_000).pass, on(16_000).ahead), (Some(8192), false));
        assert_eq!(on(12_000).pass, None);
    }
}
