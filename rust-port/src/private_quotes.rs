//! Connection-local reuse of validated private prices (#59 private-quotes.mjs).
//! Keep this object on the admitting machine. Drop a site's entry at
//! disconnect, even if its next probe happens to look identical.
use crate::{
    binding::{Backend, Pci, Worker},
    owner_prices::Question,
    placement::Kernel,
    private::{device, digest},
    private_price::{check, integer, list, record, validate_search_prices, Quote, Quotes, Shape},
    Family, Result,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const LIMIT: usize = 2400;

/// Aggregate only. Do not include sites, layer numbers or private set IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuoteBudget {
    pub limited_sites: usize,
    pub limit_per_site: usize,
    pub skipped_attempts: usize,
}

#[derive(Default)]
pub(crate) struct Skipped {
    sites: BTreeSet<usize>,
    attempts: usize,
}

impl Skipped {
    pub(crate) fn skip(&mut self, site: usize) {
        self.sites.insert(site);
        self.attempts += 1;
    }
    pub(crate) fn summary(&self) -> Option<QuoteBudget> {
        (self.attempts > 0).then_some(QuoteBudget {
            limited_sites: self.sites.len(),
            limit_per_site: LIMIT,
            skipped_attempts: self.attempts,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Probe<'a> {
    pub name: &'a str,
    pub worker: Worker<'a>,
    pub pci: Pci,
}
#[derive(PartialEq)]
struct Identity {
    pci: Pci,
    backend: Backend,
    arch: String,
    path: Kernel,
    int8: bool,
}
struct Session {
    model: Family,
    sha: String,
    inventory: BTreeMap<String, Identity>,
    shapes: Vec<Shape>,
    whole: BTreeMap<String, Vec<Vec<i64>>>,
    splits: BTreeMap<Question, Option<Quote>>,
    trips: usize,
}

#[derive(Default)]
pub struct Cache {
    sites: BTreeMap<String, Session>,
}

type Ask<'a> = dyn FnMut(&str, &Value) -> Result<Value> + 'a;
impl Session {
    fn send(
        &mut self,
        site: &str,
        names: &[&str],
        cards: &[&str],
        splits: &[(Question, &Value)],
        ask: &mut Ask<'_>,
    ) -> Result<()> {
        let request = json!({"version":1,"modelSha256":self.sha,"cards":cards,"splits":splits.iter().map(|(_,v)|v).collect::<Vec<_>>()});
        self.trips += 1;
        let answer = ask(site, &request)?;
        let batch = validate_search_prices(self.model, &self.sha, names, &request, &answer)?;
        check(
            self.shapes.is_empty() || self.shapes == batch.shapes,
            "inconsistent batch shapes",
        )?;
        self.shapes = batch.shapes;
        for (slot, values) in batch.whole {
            self.whole.insert(names[slot].to_owned(), values);
        }
        for ((key, _), quote) in splits.iter().zip(batch.splits) {
            self.splits.insert(key.clone(), quote);
        }
        Ok(())
    }
}
impl Cache {
    pub fn disconnect(&mut self, site: &str) {
        self.sites.remove(site);
    }
    pub fn count(&self, site: &str) -> usize {
        self.sites.get(site).map_or(0, |s| s.splits.len())
    }
    pub fn trips(&self, site: &str) -> usize {
        self.sites.get(site).map_or(0, |s| s.trips)
    }
    pub fn contains(&self, site: &str, split: &Value) -> bool {
        self.sites.get(site).is_some_and(|s| {
            Question::parse(split, s.model.routed().len())
                .is_ok_and(|key| s.splits.contains_key(&key))
        })
    }

    /// Validate every request against the current roster before reuse. The
    /// returned aggregate is local only and can exceed the 60,000 byte wire
    /// limit. Whole slots follow probe order and split slots follow request
    /// order. Repricing at another width does not contact a peer.
    #[allow(clippy::too_many_arguments)]
    pub fn quotes(
        &mut self,
        model: Family,
        sha: &str,
        site: &str,
        probe: &[Probe<'_>],
        request: &Value,
        rows: usize,
        ask: &mut Ask<'_>,
    ) -> Result<Quotes> {
        check(
            digest(sha) && (1..=64).contains(&probe.len()),
            "model or roster",
        )?;
        let mut inventory = BTreeMap::new();
        let mut slots = BTreeMap::new();
        let mut names = vec![];
        for (i, p) in probe.iter().enumerate() {
            check(
                device(p.name) && slots.insert(p.name, i).is_none(),
                "probe card",
            )?;
            inventory.insert(
                p.name.to_owned(),
                Identity {
                    pci: p.pci,
                    backend: p.worker.backend,
                    arch: p.worker.arch.to_owned(),
                    path: p.worker.path,
                    int8: p.worker.int8,
                },
            );
            names.push(p.name);
        }
        let s = match self.sites.entry(site.to_owned()) {
            std::collections::btree_map::Entry::Vacant(e) => e.insert(Session {
                model,
                sha: sha.to_owned(),
                inventory,
                shapes: vec![],
                whole: BTreeMap::new(),
                splits: BTreeMap::new(),
                trips: 0,
            }),
            std::collections::btree_map::Entry::Occupied(e) => {
                let s = e.into_mut();
                check(
                    s.model == model && s.sha == sha && s.inventory == inventory,
                    "changed connection binding",
                )?;
                s
            }
        };
        record(request, &["version", "modelSha256", "cards", "splits"])?;
        integer(&request["version"], 1, 1)?;
        check(request["modelSha256"].as_str() == Some(sha), "model")?;
        let mut cards = vec![];
        let mut seen = BTreeSet::new();
        for v in list(&request["cards"], 0, 64)? {
            let id = v.as_str().ok_or("invalid card")?;
            check(
                slots.contains_key(id) && seen.insert(id),
                "missing or repeated card",
            )?;
            cards.push(id);
        }
        let mut keys = vec![];
        let mut unique = BTreeSet::new();
        for value in list(&request["splits"], 0, LIMIT)? {
            let q = Question::parse(value, model.routed().len())?;
            check(
                slots.contains_key(q.from.as_str())
                    && q.helpers
                        .iter()
                        .all(|(n, _)| slots.contains_key(n.as_str())),
                "missing split card",
            )?;
            check(unique.insert(q.clone()), "repeated split")?;
            keys.push((q, value));
        }
        let fresh = keys
            .iter()
            .filter(|(q, _)| !s.splits.contains_key(q))
            .cloned()
            .collect::<Vec<_>>();
        check(s.splits.len() + fresh.len() <= LIMIT, "session split limit")?;
        let missing = cards
            .iter()
            .copied()
            .filter(|id| !s.whole.contains_key(*id))
            .collect::<Vec<_>>();
        for ids in missing.chunks(8) {
            s.send(site, &names, ids, &[], ask)?;
        }
        let mut start = 0;
        while start < fresh.len() {
            let n = if s.shapes.is_empty() {
                16
            } else {
                s.shapes.len()
            };
            let mut end = start;
            let mut remaining = 60000usize - 4096;
            while end < fresh.len() && end - start < 240 {
                let h = fresh[end].0.helpers.len();
                let Some(left) = remaining.checked_sub(32 + 67 * h + n * (2 + 10 * (h + 2))) else {
                    break;
                };
                remaining = left;
                end += 1;
            }
            check(end > start, "oversized split")?;
            s.send(site, &names, &[], &fresh[start..end], ask)?;
            start = end;
        }
        let mut whole = BTreeMap::new();
        for name in cards {
            whole.insert(
                slots[name],
                s.whole.get(name).ok_or("missing cached whole")?.clone(),
            );
        }
        let mut splits = Vec::with_capacity(keys.len());
        for (q, _) in keys {
            let mut quote = s.splits.get(&q).ok_or("missing cached split")?.clone();
            if let Some(x) = &mut quote {
                // A subsequent probe can enumerate the same inventory in a new order.
                x.owner = slots[q.from.as_str()];
                x.helpers = q.helpers.iter().map(|(n, _)| slots[n.as_str()]).collect();
                x.before = s
                    .whole
                    .get(&q.from)
                    .map(|w| w[x.layer - 1].clone())
                    .unwrap_or_default();
            }
            splits.push(quote);
        }
        Ok(Quotes {
            cards: probe.len(),
            shapes: s.shapes.clone(),
            whole,
            splits,
            prefill_rows: rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn probe() -> [Probe<'static>; 3] {
        let worker = Worker {
            backend: Backend::Hip,
            arch: "gfx1201",
            path: Kernel::Matrix,
            int8: true,
            expert_pool_v1: true,
            nano_split_v1: true,
            flash_ipc: true,
        };
        ["Vulkan0", "Vulkan1", "Vulkan2"].map(|name| Probe {
            name,
            worker,
            pci: Pci::parse(&format!("0000:0{}:00.0", &name[6..])).unwrap(),
        })
    }
    fn request() -> Value {
        json!({"version":1,"modelSha256":"1".repeat(64),"cards":["Vulkan0"],"splits":[
        {"layer":1,"from":"Vulkan0","helpers":[["Vulkan1",64]]},
        {"layer":2,"from":"Vulkan0","helpers":[["Vulkan1",64],["Vulkan2",128]]}
        ]})
    }
    fn answer(_: &str, q: &Value) -> Result<Value> {
        let whole = q["cards"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| json!({"card":c,"us":vec![[500,1000,4000];36]}))
            .collect::<Vec<_>>();
        let splits=q["splits"].as_array().unwrap().iter().map(|s|if s["layer"]==1 {Value::Null}else{json!({"sets":["a".repeat(64),"b".repeat(64)],"us":[[20,10,3,4],[100,50,10,20],[400,200,40,80]]})}).collect::<Vec<_>>();
        Ok(
            json!({"version":1,"modelSha256":q["modelSha256"],"shapes":[{"phase":"verify","rows":4,"share":1},{"phase":"prefill","rows":8,"share":0.5},{"phase":"prefill","rows":16,"share":0.5}],"whole":whole,"splits":splits}),
        )
    }
    #[test]
    fn local_offer_restricts_unenrolled_helpers_and_identity() {
        let p = probe();
        let owner = crate::owner_prices::tests::example(Family::Nano, true);
        let mut owner = owner
            .enroll(
                3,
                &p[..2],
                &BTreeMap::from([(0, (Some(p[0].pci), Some("gfx1201")))]),
            )
            .unwrap();
        let mut q = request();
        q["modelSha256"] = json!("a".repeat(64));
        assert!(owner.answer(&q).is_err());
        q["splits"].as_array_mut().unwrap().truncate(1);
        assert!(owner.answer(&q).is_ok());
        let owner = crate::owner_prices::tests::example(Family::Nano, true);
        assert!(owner
            .enroll(3, &p, &BTreeMap::from([(0, (Some(p[1].pci), None))]))
            .is_err());
    }
    #[test]
    fn budget_counts_attempts_and_reveals_no_site_identifiers() {
        let mut skipped = Skipped::default();
        assert_eq!(skipped.summary(), None);
        for host in [7, 7, 51] {
            skipped.skip(host);
        }
        assert_eq!(
            skipped.summary(),
            Some(QuoteBudget {
                limited_sites: 2,
                limit_per_site: 2400,
                skipped_attempts: 3
            })
        );
    }

    #[test]
    fn reuse_widths_nulls_order_and_binding() {
        let sha = "1".repeat(64);
        let mut p = probe();
        let mut cache = Cache::default();
        let mut req = request();
        let a = cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 8, &mut answer)
            .unwrap();
        assert_eq!(a.whole(0, 1, true).unwrap(), 1000.);
        assert_eq!(a.split_us(1, 0, true).unwrap(), 100.);
        assert!(a.split_sets(0).is_none());
        assert_eq!(cache.trips("s"), 2);
        p.reverse();
        req["splits"].as_array_mut().unwrap().reverse();
        let b = cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 16, &mut answer)
            .unwrap();
        assert_eq!(b.whole(2, 1, false).unwrap(), 500.);
        assert_eq!(b.whole(2, 1, true).unwrap(), 4000.);
        assert_eq!(b.split_sets(0).unwrap()[1].0, 128);
        assert_eq!(b.split_us(0, 3, true).unwrap(), 80.);
        assert!(b.split_sets(1).is_none());
        assert_eq!(cache.trips("s"), 2);
        req["cards"] = json!([]);
        let split_only = cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 16, &mut answer)
            .unwrap();
        assert_eq!(
            split_only.costs(&[0], Some(16)).unwrap(),
            b.costs(&[0], Some(16)).unwrap()
        );
        assert_eq!(cache.trips("s"), 2);
        req["cards"] = json!(["Vulkan1"]);
        let mut wrong = |site: &str, q: &Value| {
            let mut v = answer(site, q)?;
            v["shapes"].as_array_mut().unwrap().reverse();
            Ok(v)
        };
        assert!(cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 16, &mut wrong)
            .is_err());
        let c = cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 2, &mut answer)
            .unwrap();
        assert_eq!(c.whole(1, 1, true).unwrap(), 2500.);
        assert_eq!(cache.trips("s"), 4);
        p[0].worker.arch = "gfx1100";
        assert!(cache
            .quotes(Family::Flash, &sha, "s", &p, &req, 16, &mut answer)
            .is_err());
        assert_eq!(cache.trips("s"), 4);
        cache.disconnect("s");
        assert_eq!(cache.count("s"), 0);
    }
    #[test]
    fn session_bound_and_duplicate_check_before_transport() {
        let mut cache = Cache::default();
        let p = probe();
        let sha = "1".repeat(64);
        let mut q = request();
        let split = q["splits"][0].clone();
        q["splits"] = json!(vec![split; 241]);
        assert!(cache
            .quotes(Family::Nano, &sha, "s", &p, &q, 8, &mut answer)
            .is_err());
        assert_eq!(cache.trips("s"), 0);
        let mut q = request();
        q["cards"] = json!([]);
        let mut splits = vec![];
        for layer in 1..=28 {
            for from in p {
                for to in p {
                    for other in p {
                        if from.name == to.name || to.name == other.name || from.name == other.name
                        {
                            continue;
                        }
                        for n in [64, 128, 256, 384] {
                            splits.push(
                                json!({"layer":layer,"from":from.name,"helpers":[[to.name,n]]}),
                            );
                            for m in [64, 128, 256, 384] {
                                if n + m <= 480 {
                                    splits.push(json!({"layer":layer,"from":from.name,"helpers":[[to.name,n],[other.name,m]]}));
                                }
                            }
                        }
                    }
                }
            }
        }
        // Expand the roster and workload beyond two thousand distinct keys.
        let mut more = p.to_vec();
        more.push(Probe {
            name: "Vulkan3",
            pci: Pci::parse("0000:03:00.0").unwrap(),
            ..p[0]
        });
        let extra = splits
            .iter()
            .filter(|s| s["from"] == "Vulkan0")
            .map(|s| {
                let mut other = s.clone();
                other["from"] = json!("Vulkan3");
                other
            })
            .collect::<Vec<_>>();
        splits.extend(extra);
        assert!(splits.len() > 2400);
        q["splits"] = json!(&splits[..2400]);
        cache.disconnect("s");
        let mut nulls = |_: &str, q: &Value| {
            let n = q["splits"].as_array().unwrap().len();
            assert!(n <= 240);
            Ok(
                json!({"version":1,"modelSha256":sha,"whole":[],"splits":vec![Value::Null;n],"shapes":[{"phase":"inference","rows":0,"share":1}]}),
            )
        };
        cache
            .quotes(Family::Nano, &sha, "s", &more, &q, 8, &mut nulls)
            .unwrap();
        assert_eq!(cache.count("s"), 2400);
        q["splits"] = json!([splits[0]]);
        cache
            .quotes(Family::Nano, &sha, "s", &more, &q, 8, &mut nulls)
            .unwrap();
        q["splits"] = json!([splits[2400]]);
        assert!(cache
            .quotes(Family::Nano, &sha, "s", &more, &q, 8, &mut nulls)
            .is_err());
    }
}
