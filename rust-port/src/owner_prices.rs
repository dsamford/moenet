//! In-memory, one-site privatePricer (e655737). The caller supplies authorized
//! local measurements and a private key. Only answer() produces wire data.
//! Persistence, inventory/PCI binding, operator consent and transport remain
//! the embedding application's responsibility.
use crate::{
    exact::{build_bank, Bank, Group, Usage},
    pricing::{self, Card, Link, Load, Phase, Profile},
    private::set_digest,
    private_price::{check, compact_bytes, integer, list, record, search_card},
    Family, Result,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

impl Bank {
    fn sum(&self, start: usize, end: usize) -> Group {
        let mut p = Group {
            ids: vec![],
            by_shape: vec![Usage::default(); self.totals.len()],
        };
        for t in &self.tiles[start..end] {
            p.ids.extend(&t.ids);
            for (x, y) in p.by_shape.iter_mut().zip(&t.by_shape) {
                x.add(*y);
            }
        }
        p.ids.sort_unstable();
        p
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Question {
    pub(crate) layer: usize,
    pub(crate) from: String,
    pub(crate) helpers: Vec<(String, usize)>,
}
fn name(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| search_card(s))
        .ok_or_else(|| "invalid price card".into())
}
impl Question {
    pub(crate) fn parse(v: &Value, layers: usize) -> Result<Self> {
        record(v, &["layer", "from", "helpers"])?;
        let layer = integer(&v["layer"], 1, layers)?;
        let from = name(&v["from"])?;
        let mut used = BTreeSet::from([from]);
        let mut helpers = vec![];
        let mut total = 0;
        for pair in list(&v["helpers"], 1, 4)? {
            let a = list(pair, 2, 2)?;
            let to = name(&a[0])?;
            let n = integer(&a[1], 64, 384)?;
            total += n;
            check(
                used.insert(to) && matches!(n, 64 | 128 | 256 | 384) && total <= 480,
                "helper",
            )?;
            helpers.push((to.to_owned(), n));
        }
        Ok(Self {
            layer,
            from: from.to_owned(),
            helpers,
        })
    }
}

pub struct OwnerPrices {
    model: String,
    key: [u8; 32],
    cards: Vec<Card>,
    at: BTreeMap<String, usize>,
    links: BTreeMap<(usize, usize), Link>,
    shapes: Vec<Value>,
    base: Vec<Vec<f64>>,
    layers: Vec<Bank>,
    bytes: f64,
    latent: f64,
    offered: BTreeMap<String, (usize, Vec<u32>)>,
    questions: BTreeSet<Question>,
    quoted: BTreeMap<Question, Vec<String>>,
    enrolled: bool,
}

fn time(us: f64, min: u32) -> Result<u32> {
    check((0.0..=600_000_000.0).contains(&us), "time")?;
    Ok((us as u32).max(min))
}

impl OwnerPrices {
    /// Numeric IDs denote Vulkan ordinals. Measured milliseconds are indexed
    /// by (card id, row width). A configured base takes precedence.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        model: Family,
        profiles: &[Profile],
        digest: [u8; 32],
        key: [u8; 32],
        min: u64,
        cards: &[Card],
        links: &[Link],
        layer_ms: &BTreeMap<(u32, usize), f64>,
    ) -> Result<Self> {
        check(
            (1..=64).contains(&cards.len())
                && cards
                    .iter()
                    .all(|c| c.site == cards[0].site && c.id < 100_000),
            "site",
        )?;
        let mut validated = cards.to_vec();
        if cards.len() == 1 {
            check(links.is_empty(), "single card link")?;
            validated.push(Card {
                id: u32::MAX,
                ..cards[0]
            });
        }
        let handoffs = links
            .iter()
            .map(|l| Link { split: None, ..*l })
            .collect::<Vec<_>>();
        pricing::price(model, profiles, digest, min, &validated, &handoffs)?;
        let loads = pricing::workloads(model, profiles, digest, min)?;
        let mix = &loads[0];
        check(mix.len() <= 16, "shape count")?;
        let d = model.config();
        let bytes = (2 * d.latent * d.expert_width * 17 / 32) as f64;
        let joint = mix.len() > 1;
        let mut shapes = vec![];
        for x in mix {
            let phase = match x.phase {
                Phase::Prefill => "prefill",
                Phase::Verify => "verify",
                Phase::Inference => "inference",
                Phase::Warmup => return Err("unexpected warmup".into()),
            };
            let total = mix
                .iter()
                .filter(|s| s.phase == x.phase)
                .map(|s| s.weight)
                .sum::<f64>();
            shapes.push(if joint {
                json!({"phase":phase,"rows":x.rows,"share":(x.weight/total*1e6).round()/1e6})
            } else {
                json!({"phase":"inference","rows":0,"share":1})
            });
        }
        let mut base = vec![];
        for c in cards {
            let mut widths = vec![];
            for x in mix {
                let mut value = c.base_ms.unwrap_or_default() * 1000.;
                if c.base_ms.is_none() && joint {
                    if let Some(&seen) = layer_ms.get(&(c.id, x.rows)).filter(|&&v| v > 0.) {
                        let priority = [Phase::Prefill, Phase::Inference]
                            .into_iter()
                            .find(|p| mix.iter().any(|y| y.rows == x.rows && y.phase == *p));
                        let matches =
                            |y: &&Load| y.rows == x.rows && priority.is_none_or(|p| p == y.phase);
                        let total = mix.iter().filter(matches).map(|y| y.weight).sum::<f64>();
                        let reference = loads
                            .iter()
                            .map(|block| {
                                block
                                    .iter()
                                    .filter(matches)
                                    .map(|y| {
                                        let (jobs, reads) = y.jobs_and_reads();
                                        let ms = (bytes * reads / (c.memory_gb_per_s * 1e6)).max(
                                            bytes * (64. / 17.) * jobs / (c.compute_tops * 1e9),
                                        );
                                        ms * (y.weight / total)
                                    })
                                    .sum::<f64>()
                            })
                            .sum::<f64>()
                            / loads.len() as f64;
                        value = ((seen - reference) * 1000.).max(0.);
                    }
                }
                widths.push(value);
            }
            base.push(widths);
        }
        let layers = model
            .routed()
            .iter()
            .map(|&b| {
                build_bank(profiles, b, mix, min)
                    .ok_or_else(|| "missing price coverage".to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            model: digest.iter().map(|b| format!("{b:02x}")).collect(),
            key,
            cards: cards.to_vec(),
            at: cards
                .iter()
                .enumerate()
                .map(|(i, c)| (format!("Vulkan{}", c.id), i))
                .collect(),
            links: links
                .iter()
                .filter(|l| l.split.is_some())
                .map(|l| ((l.from, l.to), *l))
                .collect(),
            shapes,
            base,
            layers,
            bytes,
            latent: d.latent as f64,
            offered: BTreeMap::new(),
            questions: BTreeSet::new(),
            quoted: BTreeMap::new(),
            enrolled: false,
        })
    }

    fn split(
        &self,
        q: &Question,
        offers: &mut BTreeMap<String, (usize, Vec<u32>)>,
    ) -> Result<Value> {
        let Some(&a) = self.at.get(&q.from) else {
            return Ok(Value::Null);
        };
        let l = &self.layers[q.layer - 1];
        let mut start = 0;
        let mut parts = vec![];
        let mut slow = f64::INFINITY;
        for (to, n) in &q.helpers {
            let Some(link) = self.at.get(to).and_then(|&b| self.links.get(&(a, b))) else {
                return Ok(Value::Null);
            };
            slow = slow.min(link.bandwidth_gb_per_s);
            parts.push((link, l.sum(start, start + n / 32)));
            start += n / 32;
        }
        let mut rows = vec![];
        for (k, &all) in l.totals.iter().enumerate() {
            let mut copy = 4. * (all.jobs / 10.) * (self.latent + 10.) / (1000. * slow);
            let mut moved = Usage::default();
            let mut help = vec![];
            for (link, p) in &parts {
                let x = p.by_shape[k];
                moved.add(x);
                help.push(x.cost(&self.cards[link.to], self.bytes));
                copy = copy
                    + x.reads.min(1.) * link.latency_us
                    + 4. * x.jobs * (3. * self.latent + 2.) / (1000. * link.bandwidth_gb_per_s);
            }
            let own = Usage {
                jobs: (all.jobs - moved.jobs).max(0.),
                reads: (all.reads - moved.reads).max(0.),
            }
            .cost(&self.cards[a], self.bytes);
            let max = help.iter().copied().fold(own, f64::max);
            let base = self.base[a][k];
            let mut row = vec![
                time((base + max + copy).ceil(), 1)?,
                time((base + own).round(), 1)?,
            ];
            for h in help {
                row.push(time(h.round(), 0)?);
            }
            rows.push(row);
        }
        let mut sets = vec![];
        for (_, part) in parts {
            let set = set_digest(&self.key, &self.model, q.layer as u32, &part.ids)?;
            offers.insert(set.clone(), (q.layer, part.ids));
            sets.push(set);
        }
        Ok(json!({"sets":sets,"us":rows}))
    }

    /// Narrow this local pricer to an observed offer before exposing its
    /// callback. Optional identity constraints come from the local settings.
    pub fn enroll(
        mut self,
        site: u32,
        probe: &[crate::private_quotes::Probe<'_>],
        expected: &BTreeMap<u32, (Option<crate::binding::Pci>, Option<&str>)>,
    ) -> Result<Self> {
        check(
            !self.enrolled
                && self.questions.is_empty()
                && self.cards[0].site == site
                && !probe.is_empty(),
            "offer site",
        )?;
        let mut names = BTreeSet::new();
        for p in probe {
            let i = *self.at.get(p.name).ok_or("unknown enrolled card")?;
            check(names.insert(p.name), "enrolled card")?;
            if let Some(&(pci, arch)) = expected.get(&self.cards[i].id) {
                check(
                    pci.is_none_or(|v| v == p.pci) && arch.is_none_or(|v| v == p.worker.arch),
                    "enrolled binding",
                )?;
            }
        }
        self.at.retain(|name, _| names.contains(name.as_str()));
        self.enrolled = true;
        Ok(self)
    }

    pub fn answer(&mut self, request: &Value) -> Result<Value> {
        record(request, &["version", "modelSha256", "cards", "splits"])?;
        integer(&request["version"], 1, 1)?;
        check(
            request["modelSha256"].as_str() == Some(&self.model),
            "model",
        )?;
        let mut seen = BTreeSet::new();
        let mut whole = vec![];
        for card in list(&request["cards"], 0, 64)? {
            let i = *self.at.get(name(card)?).ok_or("unknown whole card")?;
            check(seen.insert(i), "duplicate card")?;
            let us = self
                .layers
                .iter()
                .map(|l| {
                    l.totals
                        .iter()
                        .enumerate()
                        .map(|(k, x)| {
                            time(
                                (self.base[i][k] + x.cost(&self.cards[i], self.bytes)).round(),
                                1,
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            whole.push(json!({"card":card,"us":us}));
        }
        let mut unique = BTreeSet::new();
        let mut questions = vec![];
        for value in list(&request["splits"], 0, 240)? {
            let q = Question::parse(value, self.layers.len())?;
            check(
                !self.enrolled
                    || (self.at.contains_key(&q.from)
                        && q.helpers.iter().all(|(name, _)| self.at.contains_key(name))),
                "unenrolled split card",
            )?;
            check(unique.insert(q.clone()), "duplicate split")?;
            questions.push(q);
        }
        check(
            self.questions.len() + unique.difference(&self.questions).count() <= 2400,
            "session limit",
        )?;
        self.questions.extend(unique);
        let mut offers = BTreeMap::new();
        let splits = questions
            .iter()
            .map(|q| self.split(q, &mut offers))
            .collect::<Result<Vec<_>>>()?;
        let answer = json!({"version":1,"modelSha256":self.model,"shapes":self.shapes,"whole":whole,"splits":splits});
        check(compact_bytes(&answer) <= 60000, "answer size")?;
        for (q, split) in questions.into_iter().zip(splits) {
            if let Some(sets) = split["sets"].as_array() {
                let ordered = sets
                    .iter()
                    .map(|s| {
                        s.as_str()
                            .map(str::to_owned)
                            .ok_or("invalid offered digest")
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                self.quoted.insert(q, ordered);
            }
        }
        self.offered.extend(offers);
        Ok(answer)
    }

    pub(crate) fn matches_model(&self, family: Family, sha: &str) -> bool {
        self.model == sha && self.layers.len() == family.routed().len()
    }

    /// A digest is insufficient on its own. Check the entire quoted split,
    /// including helper order and direction, before local pool resolution.
    pub(crate) fn check_quoted<'a>(
        &self,
        moves: impl Iterator<Item = (u32, &'a str, &'a str, u32, &'a str)>,
    ) -> Result<()> {
        let mut groups = BTreeMap::new();
        for (layer, from, to, n, set) in moves {
            let (q, sets) = groups.entry(layer).or_insert_with(|| {
                (
                    Question {
                        layer: layer as usize,
                        from: from.to_owned(),
                        helpers: vec![],
                    },
                    vec![],
                )
            });
            check(q.from == from, "split owner")?;
            q.helpers.push((to.to_owned(), n as usize));
            sets.push(set.to_owned());
        }
        check(
            !groups.is_empty()
                && groups
                    .values()
                    .all(|(q, sets)| self.quoted.get(q) == Some(sets)),
            "unoffered split",
        )
    }

    /// Owner-only resolution for an approved move on this site.
    pub fn offered_set(&self, set: &str, layer: usize, experts: usize) -> Result<&[u32]> {
        self.offered
            .get(set)
            .filter(|(l, ids)| *l == layer && ids.len() == experts)
            .map(|(_, ids)| ids.as_slice())
            .ok_or_else(|| "unoffered private set".into())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        pricing::{Execution, Record},
        private_price::{validate_private_prices, validate_search_prices},
    };
    const CARDS: [&str; 3] = ["Vulkan0", "Vulkan1", "Vulkan2"];
    pub(crate) fn example(model: Family, joint: bool) -> OwnerPrices {
        let mut records = vec![];
        let block = model.routed()[0];
        let shapes = if joint {
            vec![(Phase::Prefill, 8), (Phase::Verify, 1), (Phase::Verify, 4)]
        } else {
            vec![(Phase::Verify, 1)]
        };
        for (phase, rows) in shapes {
            let mut r = Record::new(block, phase, rows).unwrap();
            for b in 0..52 {
                let mut ids = (0..10).map(|k| (10 * b + k) % 512).collect::<Vec<u32>>();
                ids.sort_unstable();
                r.observe(&ids.repeat(rows)).unwrap();
            }
            for &id in model.routed() {
                records.push(Record::from_counts(id, phase, rows, r.counts().clone()).unwrap());
            }
        }
        let digest = [0xaa; 32];
        let p = Profile {
            model,
            digest,
            run_id: [1; 16],
            complete: true,
            dropped_batches: 0,
            records,
        };
        let cards = [(500., 60.), (180., 25.), (350., 40.)]
            .into_iter()
            .enumerate()
            .map(|(i, (memory_gb_per_s, compute_tops))| Card {
                site: 3,
                id: i as u32,
                memory_gb_per_s,
                compute_tops,
                base_ms: Some(0.4 + i as f64 / 10.),
            })
            .collect::<Vec<_>>();
        let links = [1, 2].map(|to| Link {
            from: 0,
            to,
            latency_us: 19. + to as f64,
            bandwidth_gb_per_s: 10. + to as f64,
            split: Some(Execution::Overlap),
        });
        OwnerPrices::compile(
            model,
            &[p],
            digest,
            [0x5c; 32],
            20,
            &cards,
            &links,
            &BTreeMap::new(),
        )
        .unwrap()
    }
    fn ask() -> Value {
        json!({"version":1,"modelSha256":"a".repeat(64),"cards":["Vulkan0"],
            "splits":[{"layer":1,"from":"Vulkan0","helpers":[["Vulkan1",64],["Vulkan2",128]]}]})
    }
    #[test]
    fn js_joint_prices_both_geometries_and_ordered_private_sets() {
        // e655737 privatePricer with the three rates, links and base times
        // above. Each width sees the same cyclic 52-batch activation mix.
        for (model, whole, us) in [
            (
                Family::Nano,
                467,
                json!([[509, 442, 23, 24], [487, 442, 23, 24], [496, 442, 23, 24]]),
            ),
            (
                Family::Flash,
                634,
                json!([[640, 548, 80, 82], [595, 548, 80, 82], [615, 548, 80, 82]]),
            ),
        ] {
            let mut p = example(model, true);
            let q = ask();
            let a = p.answer(&q).unwrap();
            assert_eq!(a["whole"][0]["us"][0], json!([whole, whole, whole]));
            assert_eq!(a["splits"][0]["us"], us);
            let sets = &a["splits"][0]["sets"];
            let quoted = [
                (1, "Vulkan0", "Vulkan1", 64, sets[0].as_str().unwrap()),
                (1, "Vulkan0", "Vulkan2", 128, sets[1].as_str().unwrap()),
            ];
            p.check_quoted(quoted.into_iter()).unwrap();
            assert!(p.check_quoted(quoted.into_iter().rev()).is_err());
            assert!(p.check_quoted(quoted.into_iter().take(1)).is_err());
            for (i, range) in [(0, 8..72), (1, 72..200)] {
                let set = sets[i].as_str().unwrap();
                assert_eq!(
                    p.offered_set(set, 1, range.len()).unwrap(),
                    range.collect::<Vec<u32>>()
                );
                assert!(p.offered_set(set, 2, 64).is_err());
            }
            let sha = "a".repeat(64);
            let prices = validate_search_prices(model, &sha, &CARDS, &q, &a).unwrap();
            assert_eq!(prices.whole(0, 1, true).unwrap(), whole as f64);
            assert!(prices.split_phase(0).is_err());
            validate_private_prices(model, &sha, &CARDS, &q, &a)
                .unwrap()
                .costs(&[0], None)
                .unwrap();
        }
    }

    #[test]
    fn split_only_search_fallback_and_refusals() {
        let mut p = example(Family::Flash, false);
        let mut q = ask();
        q["cards"] = json!([]);
        q["splits"] = json!([{"layer":2,"from":"Vulkan0","helpers":[["Vulkan1",64]]},
            {"layer":1,"from":"Vulkan1","helpers":[["Vulkan0",64]]}]);
        let a = p.answer(&q).unwrap();
        assert_eq!(p.answer(&q).unwrap(), a);
        assert_eq!(p.questions.len(), 2);
        assert_eq!(a["shapes"][0]["rows"], 0);
        assert!(a["splits"][1].is_null());
        let sha = "a".repeat(64);
        let validate = |a: &Value| validate_search_prices(Family::Flash, &sha, &CARDS, &q, a);
        let prices = validate(&a).unwrap();
        assert_eq!(prices.shape_count(), 1);
        let [gen, prompt, _, _] = prices.split_phase(0).unwrap();
        assert_eq!(gen, prompt);
        assert!(prices.costs(&[0], None).is_err());
        // A split-only packet is valid for a connection that already saw the
        // whole prices. The standalone adapter still refuses to charge it.
        let split_only = validate_private_prices(Family::Flash, &sha, &CARDS, &q, &a).unwrap();
        assert!(split_only.costs(&[0], None).is_err());
        let mut bad = a.clone();
        bad["shapes"][0]["share"] = json!(0.99);
        assert!(validate(&bad).is_err());
        bad = a;
        bad["splits"][0]["us"][0][1] = json!(0);
        assert!(validate(&bad).is_err());
        q["splits"][1] = q["splits"][0].clone();
        assert!(p.answer(&q).is_err());
        q["splits"] = json!([]);
        q["ids"] = json!([]);
        assert!(p.answer(&q).is_err());
    }
}
