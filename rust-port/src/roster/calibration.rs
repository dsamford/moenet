//! Nano fixed two-site prefill calibration from f7c78f1. One tracker per
//! connection, physical roster, return mode and row width. Supply only
//! complete successful reports from the current connection.
use super::{Backend, CardId, Pci};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct Card {
    pub id: CardId,
    pub pci: Pci,
    pub backend: Backend,
    pub layer_ms: Option<f64>,
}

#[derive(Clone, Copy)]
pub enum Timing {
    /// Every card has an automatic per-layer cost.
    Automatic,
    /// Equal-stage policy with no timing on the remote site.
    UntimedPeer,
    /// Manual overrides, expert pricing, fixed cuts or other ineligible routes.
    Fixed,
}

#[derive(Clone, Copy)]
pub struct Batch<'a> {
    pub sequence: u64,
    pub position: usize,
    pub rows: usize,
    /// One service time per device at this site in report order.
    pub service_us: &'a [u32],
}

#[derive(Clone, Copy)]
pub struct Site<'a> {
    pub devices: &'a [(CardId, u8)],
    pub prompt_tokens: usize,
    pub omitted: usize,
    pub batches: &'a [Batch<'a>],
}

struct Pending {
    generation: u64,
    layers: Vec<u8>,
    costs: Vec<f64>,
}

pub struct PromptCosts {
    mode: Timing,
    rows: usize,
    cards: Vec<Card>,
    local: usize,
    pending: Option<Pending>,
    learned: Option<Vec<f64>>,
}

impl PromptCosts {
    /// Recreate on any change to operator policy, return mode, or inventory.
    /// Reuse across a cold re-probe of this same connection after unloading.
    pub fn new(mode: Timing, rows: usize, cards: &[Card], local: usize) -> Option<Self> {
        if !matches!(rows, 8 | 16)
            || !(1..cards.len()).contains(&local)
            || cards.len() > 28
            || cards[0].id.0 == cards[local].id.0
            || matches!(mode, Timing::Fixed)
        {
            return None;
        }
        let (mut logical, mut physical) = (BTreeSet::new(), BTreeSet::new());
        for (i, c) in cards.iter().enumerate() {
            if c.backend == Backend::Vulkan
                || !logical.insert(c.id)
                || !physical.insert((c.id.0, c.pci))
                || c.id.0 != cards[if i < local { 0 } else { local }].id.0
                || c.layer_ms.is_some_and(|n| !n.is_finite() || n <= 0.)
                || match mode {
                    Timing::Automatic => c.layer_ms.is_none(),
                    Timing::UntimedPeer => i >= local && c.layer_ms.is_some(),
                    Timing::Fixed => true,
                }
            {
                return None;
            }
        }
        Some(Self {
            mode,
            rows,
            cards: cards.to_vec(),
            local,
            pending: None,
            learned: None,
        })
    }

    /// Call once per request, passing None for a failed or missing report.
    /// Consecutive observations must use the same successful load and cut.
    /// A learned vector remains fixed for every subsequent review.
    pub fn review(
        &mut self,
        generation: u64,
        layers: &[u8],
        sample: Option<[Site<'_>; 2]>,
    ) -> Option<&[f64]> {
        if self.learned.is_some() {
            return self.learned.as_deref();
        }
        let pending = self.pending.take();
        let measured = self.measure(layers, sample?)?;
        if matches!(self.mode, Timing::UntimedPeer) {
            self.learned = Some(measured);
        } else {
            if let Some(prior) =
                pending.filter(|p| p.generation == generation && p.layers == layers)
            {
                let mut changed = false;
                let mut updated = Vec::with_capacity(self.cards.len());
                for ((c, &a), &b) in self.cards.iter().zip(&prior.costs).zip(&measured) {
                    let old = c.layer_ms?;
                    let (lo, hi) = (a.min(b), a.max(b));
                    updated.push(if hi <= 1.10 * lo && (lo > 1.10 * old || hi < 0.90 * old) {
                        changed = true;
                        (a + b) / 2.
                    } else {
                        old
                    });
                }
                if changed {
                    self.learned = Some(updated);
                }
            }
            if self.learned.is_none() {
                self.pending = Some(Pending {
                    generation,
                    layers: layers.to_vec(),
                    costs: measured,
                });
            }
        }
        self.learned.as_deref()
    }

    fn measure(&self, layers: &[u8], sites: [Site<'_>; 2]) -> Option<Vec<f64>> {
        let tokens = sites[0].prompt_tokens;
        let n = tokens / self.rows;
        if n < 32
            || !tokens.is_multiple_of(self.rows)
            || layers.len() != self.cards.len()
            || layers.contains(&0)
            || layers.iter().map(|&v| usize::from(v)).sum::<usize>() != 28
        {
            return None;
        }
        let mut costs = vec![];
        for (i, site) in sites.iter().enumerate() {
            let expected = if i == 0 {
                self.local
            } else {
                self.cards.len() - self.local
            };
            if site.devices.len() != expected
                || site.prompt_tokens != tokens
                || site.omitted != 0
                || site.batches.len() < n
            {
                return None;
            }
            for (j, b) in site.batches[..n].iter().enumerate() {
                if b.position != j * self.rows
                    || b.rows != self.rows
                    || b.sequence != sites[0].batches[j].sequence
                    || b.service_us.len() != expected
                {
                    return None;
                }
            }
            for (k, &(id, width)) in site.devices.iter().enumerate() {
                if id != self.cards[costs.len()].id || width != layers[costs.len()] {
                    return None;
                }
                let mut values = Vec::with_capacity(n);
                for b in &site.batches[..n] {
                    let us = b.service_us[k];
                    if !(1..600_000_000).contains(&us) {
                        return None;
                    }
                    values.push(us);
                }
                let (lower, mid, _) = values.select_nth_unstable(n / 2);
                let median = if n.is_multiple_of(2) {
                    (*lower.iter().max()? + *mid).div_ceil(2)
                } else {
                    *mid
                };
                costs.push(median as f64 / 1000. / f64::from(width));
            }
        }
        Some(costs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cards() -> [Card; 5] {
        std::array::from_fn(|i| Card {
            id: (u32::from(i > 0), [0, 0, 3, 1, 2][i]),
            pci: Pci::parse(&format!("0000:0{i}:00.0")).unwrap(),
            backend: if i == 0 { Backend::Cuda } else { Backend::Hip },
            layer_ms: Some(1.6),
        })
    }
    const CUT: [u8; 5] = [5, 5, 6, 6, 6];
    fn series(times: &[u32]) -> Vec<Batch<'_>> {
        (0..64)
            .map(|i| Batch {
                sequence: (i + 8) as u64,
                position: i * 16,
                rows: 16,
                service_us: times,
            })
            .collect()
    }
    fn report<'a>(a: &'a [Batch<'a>], b: &'a [Batch<'a>]) -> [Site<'a>; 2] {
        [
            Site {
                devices: &[((0, 0), 5)],
                prompt_tokens: 1024,
                omitted: 0,
                batches: a,
            },
            Site {
                devices: &[((1, 0), 5), ((1, 3), 6), ((1, 1), 6), ((1, 2), 6)],
                prompt_tokens: 1024,
                omitted: 0,
                batches: b,
            },
        ]
    }
    #[test]
    fn refines_once_per_connection_ignoring_noise_and_unaligned_reports() {
        let mut a = series(&[5000]);
        a[0].service_us = &[555000];
        let b = series(&[8000, 9600, 9600, 9600]);
        let noisy = series(&[15000, 9600, 9600, 9600]);
        let mut policy = PromptCosts::new(Timing::Automatic, 16, &cards(), 1).unwrap();
        let sample = Some(report(&a, &b));
        assert!(policy.review(1, &CUT, sample).is_none());
        assert!(policy.review(2, &CUT, sample).is_none());
        assert!(policy.review(2, &CUT, None).is_none());
        assert!(policy.review(2, &CUT, sample).is_none());
        let mut bad = b.clone();
        bad[2].sequence += 1;
        assert!(policy.review(2, &CUT, Some(report(&a, &bad))).is_none());
        assert!(policy.review(2, &CUT, sample).is_none());
        let expected = [1., 1.6, 1.6, 1.6, 1.6];
        assert_eq!(
            policy.review(2, &CUT, Some(report(&a, &noisy))).unwrap(),
            expected
        );
        assert_eq!(policy.review(3, &[8, 5, 5, 5, 5], None).unwrap(), expected);
    }
    #[test]
    fn protects_operator_rates_and_rejects_short_or_partial_reports() {
        let mut c = cards();
        assert!(PromptCosts::new(Timing::Fixed, 16, &c, 1).is_none());
        assert!(PromptCosts::new(Timing::UntimedPeer, 16, &c, 1).is_none());
        for d in &mut c[1..] {
            d.layer_ms = None;
        }
        assert!(PromptCosts::new(Timing::Automatic, 16, &c, 1).is_none());
        let mut policy = PromptCosts::new(Timing::UntimedPeer, 16, &c, 1).unwrap();
        let a = series(&[5000]);
        let b = series(&[8000, 9600, 9600, 9600]);
        for i in 0..6 {
            let mut part = report(&a, &b);
            match i {
                0 => part[1].omitted = 1,
                1 => part[0].batches = &a[..63],
                2 => {
                    part[0].prompt_tokens = 16;
                    part[1].prompt_tokens = 16;
                }
                3 => part[0].devices = &[((0, 0), 4)],
                4 => part[0].devices = &[((1, 0), 5)],
                _ => part[1].prompt_tokens = 1023,
            }
            assert!(policy.review(1, &CUT, Some(part)).is_none());
        }
        assert_eq!(
            policy.review(1, &CUT, Some(report(&a, &b))).unwrap(),
            [1., 8. / 5., 9.6 / 6., 9.6 / 6., 9.6 / 6.]
        );
    }
}
