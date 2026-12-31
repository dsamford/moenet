//! Offline coordinator adapter for the private, same-site v1 quote exchange.
//! Mirrors 69345d1 runtime/wan/private-price-cost.mjs. No expert IDs or
//! activation counts are accepted. Approval and local binding are separate.
use crate::{
    private::{device, digest},
    Family, Result,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn check(ok: bool, problem: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(format!("invalid private price {problem}"))
    }
}
pub(crate) fn record(v: &Value, names: &[&str]) -> Result<()> {
    check(
        v.as_object()
            .is_some_and(|o| o.len() == names.len() && names.iter().all(|k| o.contains_key(*k))),
        "record",
    )
}
pub(crate) fn list(v: &Value, min: usize, max: usize) -> Result<&[Value]> {
    v.as_array()
        .filter(|a| (min..=max).contains(&a.len()))
        .map(Vec::as_slice)
        .ok_or_else(|| "invalid private price list".into())
}
pub(crate) fn integer(v: &Value, min: usize, max: usize) -> Result<usize> {
    let f = v.as_f64().ok_or("expected private price number")?;
    check(
        f.fract() == 0. && f >= min as f64 && f <= max as f64,
        "integer",
    )?;
    Ok(f as usize)
}

// After schema validation every key and string consists of unescaped ASCII.
// All numbers are in [0,600000000]. Reproduce JSON.stringify byte lengths,
// including 1.0 -> 1 and the change to scientific notation below 1e-6.
pub(crate) fn compact_bytes(v: &Value) -> usize {
    match v {
        Value::Array(a) => {
            2 + a.len().saturating_sub(1) + a.iter().map(compact_bytes).sum::<usize>()
        }
        Value::Object(o) => {
            2 + o.len().saturating_sub(1)
                + o.iter()
                    .map(|(k, v)| k.len() + 3 + compact_bytes(v))
                    .sum::<usize>()
        }
        Value::String(s) => s.len() + 2,
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or_default();
            if f == 0. {
                1
            } else if f < 1e-6 {
                format!("{f:e}").len()
            } else {
                f.to_string().len()
            }
        }
        Value::Null => 4,
        Value::Bool(b) => {
            if *b {
                4
            } else {
                5
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Verify,
    Prefill,
    Inference,
}
#[derive(Clone, PartialEq)]
pub(crate) struct Shape {
    phase: Phase,
    rows: u8,
    share: f64,
}
#[derive(Clone)]
pub(crate) struct Quote {
    pub(crate) layer: usize,
    pub(crate) owner: usize,
    pub(crate) helpers: Vec<usize>,
    sets: Vec<(usize, String)>,
    pub(crate) before: Vec<i64>,
    times: Vec<Vec<i64>>,
}

/// Fully validated quotes. Slot numbers preserve the site's supplied card order.
pub struct Quotes {
    pub(crate) cards: usize,
    pub(crate) shapes: Vec<Shape>,
    pub(crate) whole: BTreeMap<usize, Vec<Vec<i64>>>,
    pub(crate) splits: Vec<Option<Quote>>,
    pub(crate) prefill_rows: usize,
}

/// Deltas in microseconds, in the order of the complete local card roster.
#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Costs {
    pub cost_us: Vec<i64>,
    pub prefill_us: Vec<i64>,
    pub service_delta_us: Vec<i64>,
}

/// Validate every entry before selection. Missing prices remain unavailable.
/// Use the local roster and trusted model digest, never a peer's inventory.
pub fn validate_private_prices(
    family: Family,
    model_sha256: &str,
    cards: &[impl AsRef<str>],
    request: &Value,
    answer: &Value,
) -> Result<Quotes> {
    validate(family, model_sha256, cards, request, answer, false)
}

/// e655737 search batches can ask for splits without repeating whole prices.
/// They require per-phase normalization and exact whole-answer order.
pub fn validate_search_prices(
    family: Family,
    model_sha256: &str,
    cards: &[impl AsRef<str>],
    request: &Value,
    answer: &Value,
) -> Result<Quotes> {
    validate(family, model_sha256, cards, request, answer, true)
}

pub(crate) fn search_card(s: &str) -> bool {
    device(s)
}

fn validate(
    family: Family,
    model_sha256: &str,
    cards: &[impl AsRef<str>],
    request: &Value,
    answer: &Value,
    search: bool,
) -> Result<Quotes> {
    let layers = family.routed().len();
    check(
        digest(model_sha256) && (1..=128).contains(&cards.len()),
        "model or roster",
    )?;
    let mut index = BTreeMap::new();
    for (i, c) in cards.iter().enumerate() {
        let id = c.as_ref();
        check(device(id) && index.insert(id, i).is_none(), "local device")?;
    }
    let card = |v: &Value| -> Result<usize> {
        v.as_str()
            .and_then(|id| index.get(id))
            .copied()
            .ok_or_else(|| "unknown private price card".into())
    };
    record(request, &["version", "modelSha256", "cards", "splits"])?;
    record(
        answer,
        &["version", "modelSha256", "shapes", "whole", "splits"],
    )?;
    for v in [request, answer] {
        integer(&v["version"], 1, 1)?;
        check(
            v["modelSha256"].as_str() == Some(model_sha256),
            "model digest",
        )?;
    }
    let mut requested = BTreeSet::new();
    for c in list(&request["cards"], 0, 64)? {
        check(requested.insert(card(c)?), "duplicate whole card")?;
    }
    let mut shapes = Vec::new();
    let mut sums = BTreeMap::<Phase, f64>::new();
    let mut keys = BTreeSet::new();
    for v in list(&answer["shapes"], 1, 16)? {
        record(v, &["phase", "rows", "share"])?;
        let phase = match v["phase"].as_str() {
            Some("verify") => Phase::Verify,
            Some("prefill") => Phase::Prefill,
            Some("inference") => Phase::Inference,
            _ => return Err("invalid private price phase".into()),
        };
        let rows = integer(&v["rows"], usize::from(phase != Phase::Inference), 16)? as u8;
        let share = v["share"].as_f64().ok_or("invalid private price share")?;
        check(
            (0.0..=1.).contains(&share) && keys.insert((phase, rows)),
            "share or repeated shape",
        )?;
        shapes.push(Shape { phase, rows, share });
        *sums.entry(phase).or_default() += share;
    }
    check(sums.values().all(|v| (v - 1.).abs() < 1e-4), "phase totals")?;
    let widths = shapes.len();
    let mut whole = BTreeMap::new();
    for entry in list(&answer["whole"], requested.len(), requested.len())? {
        record(entry, &["card", "us"])?;
        let owner = card(&entry["card"])?;
        check(
            !search || entry["card"] == request["cards"][whole.len()],
            "whole order",
        )?;
        check(
            requested.contains(&owner) && !whole.contains_key(&owner),
            "unsolicited or duplicate whole price",
        )?;
        let mut costs = Vec::with_capacity(layers);
        for vector in list(&entry["us"], layers, layers)? {
            let mut us = Vec::with_capacity(widths);
            for t in list(vector, widths, widths)? {
                us.push(integer(t, 1, 600_000_000)? as i64);
            }
            costs.push(us);
        }
        whole.insert(owner, costs);
    }
    let entries = list(&request["splits"], 0, 240)?;
    let prices = list(&answer["splits"], entries.len(), entries.len())?;
    let mut splits = Vec::with_capacity(entries.len());
    let mut seen = BTreeSet::new();
    for (entry, price) in entries.iter().zip(prices) {
        record(entry, &["layer", "from", "helpers"])?;
        let layer = integer(&entry["layer"], 1, layers)?;
        let owner = card(&entry["from"])?;
        let quote = whole.get(&owner);
        let mut helpers = Vec::new();
        let mut sizes = Vec::new();
        let mut count = 0;
        for pair in list(&entry["helpers"], 1, 4)? {
            let p = list(pair, 2, 2)?;
            let id = card(&p[0])?;
            let n = integer(&p[1], 64, 384)?;
            check(
                matches!(n, 64 | 128 | 256 | 384) && id != owner && !helpers.contains(&id),
                "helper",
            )?;
            helpers.push(id);
            sizes.push((id, n));
            count += n;
        }
        check(count <= 480, "expert count")?;
        check(
            seen.insert((layer, owner, sizes.clone())),
            "duplicate split",
        )?;
        if price.is_null() {
            splits.push(None);
            continue;
        }
        record(price, &["sets", "us"])?;
        let n = helpers.len();
        let mut sets = BTreeSet::new();
        let mut ordered = Vec::with_capacity(n);
        for (set, (_, size)) in list(&price["sets"], n, n)?.iter().zip(sizes) {
            let hash = set.as_str().ok_or("expected private set digest")?;
            check(
                digest(hash) && sets.insert(hash),
                "duplicate or invalid digest",
            )?;
            ordered.push((size, hash.to_owned()));
        }
        let mut times = Vec::new();
        for row in list(&price["us"], widths, widths)? {
            let fields = list(row, n + 2, n + 2)?;
            let elapsed = integer(&fields[0], 1, 600_000_000)?;
            let mut us = vec![elapsed as i64];
            for (j, service) in fields[1..].iter().enumerate() {
                us.push(integer(service, usize::from(j == 0), elapsed)? as i64);
            }
            times.push(us);
        }
        splits.push(Some(Quote {
            layer,
            owner,
            helpers,
            sets: ordered,
            before: quote.map(|q| q[layer - 1].clone()).unwrap_or_default(),
            times,
        }));
    }
    check(compact_bytes(answer) <= 60_000, "answer size")?;
    Ok(Quotes {
        prefill_rows: 0,
        cards: cards.len(),
        shapes,
        whole,
        splits,
    })
}

// JS Math.round resolves exact halves towards positive infinity. Keep the
// subtraction separate to avoid an extra rounding near 0.5.
fn js_round(x: f64) -> i64 {
    let base = x.floor();
    base as i64 + i64::from(x - base >= 0.5)
}
impl Quotes {
    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }
    fn phase_us(&self, prompt: bool, value: impl Fn(usize) -> i64) -> f64 {
        self.at_width(prompt, self.prefill_rows, value)
    }
    fn at_width(&self, prompt: bool, rows: usize, value: impl Fn(usize) -> i64) -> f64 {
        let phase = if prompt {
            Phase::Prefill
        } else {
            Phase::Verify
        };
        let tag = [phase, Phase::Inference]
            .into_iter()
            .find(|p| self.shapes.iter().any(|s| s.phase == *p));
        if prompt && tag == Some(Phase::Prefill) && matches!(rows, 8 | 16) {
            if let Some(i) = self
                .shapes
                .iter()
                .position(|s| Some(s.phase) == tag && s.rows as usize == rows && s.share > 0.)
            {
                return value(i) as f64;
            }
        }
        let (mut total, mut sum) = (0., 0.);
        for (i, s) in self.shapes.iter().enumerate() {
            if tag.is_none_or(|p| s.phase == p) {
                total += s.share * value(i) as f64;
                sum += s.share;
            }
        }
        total / sum
    }
    /// Card slot in roster order and one-based routed layer.
    pub fn whole(&self, slot: usize, layer: usize, prompt: bool) -> Result<f64> {
        let values = self
            .whole
            .get(&slot)
            .and_then(|w| w.get(layer.checked_sub(1)?))
            .ok_or("unpriced whole layer")?;
        Ok(self.phase_us(prompt, |i| values[i]))
    }
    /// Owner, helper, layer, number of experts and opaque set digest.
    pub fn single_helper(&self, slot: usize) -> Option<(usize, usize, usize, usize, &str)> {
        let q = self.splits.get(slot)?.as_ref()?;
        (q.helpers.len() == 1).then(|| {
            (
                q.owner,
                q.helpers[0],
                q.layer,
                q.sets[0].0,
                q.sets[0].1.as_str(),
            )
        })
    }
    /// Expert count and opaque digest for each helper in request order.
    pub fn split_sets(&self, slot: usize) -> Option<&[(usize, String)]> {
        Some(&self.splits.get(slot)?.as_ref()?.sets)
    }
    /// Column 0 measures elapsed time, column 1 owner service, then helpers.
    pub fn split_us(&self, slot: usize, column: usize, prompt: bool) -> Result<f64> {
        let q = self
            .splits
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or("unpriced split")?;
        check(column < q.helpers.len() + 2, "split column")?;
        Ok(self.phase_us(prompt, |k| q.times[k][column]))
    }
    /// Generation, prompt, owner service and helper service for one helper.
    pub fn split_phase(&self, slot: usize) -> Result<[f64; 4]> {
        let q = self
            .splits
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|s| s.helpers.len() == 1)
            .ok_or("need one priced helper")?;
        let us = |prompt: bool, col: usize| self.phase_us(prompt, |i| q.times[i][col]);
        Ok([us(false, 0), us(true, 0), us(true, 1), us(true, 2)])
    }
    /// Zero-based alternative indices. A layer may have several quotes but
    /// only one active placement. Elapsed already includes helper waits.
    pub fn costs(&self, selected: &[usize], rows: Option<u8>) -> Result<Costs> {
        check(
            rows.is_none_or(|n| (1..=16).contains(&n)) && selected.len() <= self.splits.len(),
            "selection",
        )?;
        let rows = usize::from(rows.unwrap_or(0));
        let mut cost_us = vec![0; self.cards];
        let mut prefill_us = vec![0; self.cards];
        let mut service = vec![0.; self.cards];
        let mut used = BTreeSet::new();
        let mut order = selected.to_vec();
        order.sort_unstable();
        for i in order {
            let q = self
                .splits
                .get(i)
                .and_then(Option::as_ref)
                .ok_or("unavailable private split")?;
            check(used.insert(q.layer), "repeated layer")?;
            check(q.before.len() == q.times.len(), "unpriced split owner")?;
            // Preserve the coordinator's order of operations at signed
            // half-microsecond ties. Average each vector before subtraction.
            let cost = |prompt, col: usize| self.at_width(prompt, rows, |k| q.times[k][col]);
            let before = |prompt| self.at_width(prompt, rows, |k| q.before[k]);
            let previous = before(true);
            cost_us[q.owner] += js_round(cost(false, 0) - before(false));
            prefill_us[q.owner] += js_round(cost(true, 0) - previous);
            service[q.owner] += cost(true, 1) - previous;
            for (j, &id) in q.helpers.iter().enumerate() {
                service[id] += cost(true, j + 2);
            }
        }
        Ok(Costs {
            cost_us,
            prefill_us,
            service_delta_us: service.into_iter().map(js_round).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    const CARDS: [&str; 3] = ["Vulkan2", "Vulkan1", "Vulkan0"];
    // Same input and expected output as H test/private-price-cost.test.mjs.
    fn fixture(f: Family) -> (Value, Value) {
        let layers = f.routed().len();
        let d = "a".repeat(64);
        let request = json!({"version":1,"modelSha256":d,"cards":["Vulkan0","Vulkan1"],"splits":[
            {"layer":12,"from":"Vulkan0","helpers":[["Vulkan1",128],["Vulkan2",64]]},
            {"layer":layers,"from":"Vulkan1","helpers":[["Vulkan2",256]]},
            {"layer":12,"from":"Vulkan0","helpers":[["Vulkan1",384]]}]});
        let answer = json!({"version":1,"modelSha256":d,
            "shapes":[{"phase":"verify","rows":4,"share":1},{"phase":"prefill","rows":16,"share":1}],
            "whole":[{"card":"Vulkan1","us":vec![[1000,2000];layers]},{"card":"Vulkan0","us":vec![[1400,2950];layers]}],
            "splits":[
            {"sets":["1".repeat(64),"2".repeat(64)],"us":[[1430,1210,160,90],[2700,2300,610,330]]},
            {"sets":["3".repeat(64)],"us":[[800,600,500],[1500,1200,420]]},null]});
        (request, answer)
    }
    fn read(f: Family, request: &Value, answer: &Value) -> Result<Quotes> {
        validate_private_prices(f, &"a".repeat(64), &CARDS, request, answer)
    }

    #[test]
    fn js_joint_quote_parity_nulls_and_conflicts() {
        for family in [Family::Nano, Family::Flash] {
            let (r, mut a) = fixture(family);
            let q = read(family, &r, &a).unwrap();
            let costs = q.costs(&[0, 1], None).unwrap();
            assert_eq!(
                serde_json::to_value(&costs).unwrap(),
                json!({
                    "costUs":[0,-200,30],"prefillUs":[0,-500,-250],"serviceDeltaUs":[750,-190,-650]
                })
            );
            assert_eq!(costs, q.costs(&[1, 0], None).unwrap());
            assert_eq!(q.costs(&[], None).unwrap().cost_us, [0, 0, 0]);
            for bad in [&[2][..], &[0, 2], &[0, 0], &[3]] {
                assert!(q.costs(bad, None).is_err());
            }
            assert!(q.costs(&[], Some(17)).is_err());
            a["splits"][2] = a["splits"][1].clone();
            assert!(read(family, &r, &a)
                .unwrap()
                .costs(&[0, 2], Some(8))
                .is_err());
        }
    }

    #[test]
    fn js_prefill_selection_phase_fallback_and_signed_half() {
        let (mut r, mut a) = fixture(Family::Nano);
        r["cards"] = json!(["Vulkan0"]);
        r["splits"].as_array_mut().unwrap().truncate(1);
        a["splits"].as_array_mut().unwrap().truncate(1);
        a["shapes"] = json!([{"phase":"verify","rows":1,"share":0.25},{"phase":"verify","rows":4,"share":0.75},
            {"phase":"prefill","rows":8,"share":1./3.},{"phase":"prefill","rows":16,"share":2./3.}]);
        a["whole"] = json!([{"card":"Vulkan0","us":vec![[1000,2000,3000,4000];28]}]);
        a["splits"][0]["us"] = json!([
            [1040, 900, 20, 30],
            [1840, 1400, 200, 50],
            [3300, 2700, 150, 90],
            [3400, 3100, 900, 150]
        ]);
        let mut q = read(Family::Nano, &r, &a).unwrap();
        q.prefill_rows = 8;
        assert_eq!(q.whole(2, 1, true).unwrap(), 3000.);
        for (rows, prompt, service) in [
            (None, -300, [130, 650, -700]),
            (Some(8), 300, [90, 150, -300]),
            (Some(16), -600, [150, 900, -900]),
            (Some(4), -300, [130, 650, -700]),
        ] {
            let c = q.costs(&[0], rows).unwrap();
            assert_eq!(c.cost_us, [0, 0, -110]);
            assert_eq!(c.prefill_us, [0, 0, prompt]);
            assert_eq!(c.service_delta_us, service);
        }
        for i in [2, 3] {
            a["shapes"][i]["phase"] = json!("inference");
        }
        let mut q = read(Family::Nano, &r, &a).unwrap();
        q.prefill_rows = 8;
        assert!((q.whole(2, 1, true).unwrap() - 11000. / 3.).abs() < 1e-8);
        assert_eq!(
            q.costs(&[0], Some(8)).unwrap().service_delta_us,
            [130, 650, -700]
        );
        assert_eq!([-2.5, -0.5, 0.5, 1.5].map(js_round), [-2, 0, 1, 2]);
    }

    #[test]
    fn reject_invalid_even_when_unselected() {
        let (r, a) = fixture(Family::Nano);
        for (pointer, v) in [
            ("/splits/2/helpers/0/0", json!("Vulkan0")),
            ("/splits/0/helpers/0/1", json!(32)),
            (
                "/splits/0/helpers",
                json!([["Vulkan1", 384], ["Vulkan2", 128]]),
            ),
            ("/splits/0/layer", json!(29)),
            ("/cards/0", json!("Vulkan01")),
        ] {
            let mut bad = r.clone();
            *bad.pointer_mut(pointer).unwrap() = v;
            assert!(read(Family::Nano, &bad, &a).is_err());
        }
        for (pointer, v) in [
            ("/whole/0/us/1/0", json!(0)),
            ("/shapes/0/rows", json!(0)),
            ("/shapes/1/rows", json!(0)),
            ("/shapes/1/share", json!(0.99)),
            ("/splits/1/us/0/1", json!(0)),
            ("/shapes/1", a["shapes"][0].clone()),
            ("/splits/1/us/0/2", json!(801)),
            ("/splits/1/us/0/0", json!(600000001)),
            ("/splits/0/sets/1", json!("1".repeat(64))),
            ("/splits/1/us/0/1", json!(1.5)),
            ("/modelSha256", json!("b".repeat(64))),
            ("/whole/1/card", json!("Vulkan1")),
        ] {
            let mut bad = a.clone();
            *bad.pointer_mut(pointer).unwrap() = v;
            assert!(read(Family::Nano, &r, &bad).is_err());
        }
        for key in ["", "/splits/0", "/whole/0", "/shapes/1"] {
            let mut bad = a.clone();
            bad.pointer_mut(key).unwrap()["ids"] = json!([2]);
            assert!(read(Family::Nano, &r, &bad).is_err());
        }
    }

    #[test]
    fn four_helpers_share_one_quote() {
        let (mut r, mut a) = fixture(Family::Flash);
        let cards = ["Vulkan2", "Vulkan1", "Vulkan0", "Vulkan3", "Vulkan4"];
        r["splits"][0]["helpers"] = json!([
            ["Vulkan1", 64],
            ["Vulkan2", 128],
            ["Vulkan3", 64],
            ["Vulkan4", 128]
        ]);
        a["splits"][0] = json!({"sets":["1".repeat(64),"2".repeat(64),"3".repeat(64),"4".repeat(64)],
          "us":[[1430,1210,160,90,0,100],[2700,2300,610,330,0,200]]});
        let q = validate_private_prices(Family::Flash, &"a".repeat(64), &cards, &r, &a).unwrap();
        assert_eq!(
            q.costs(&[0], None).unwrap(),
            Costs {
                cost_us: vec![0, 0, 30, 0, 0],
                prefill_us: vec![0, 0, -250, 0, 0],
                service_delta_us: vec![330, 610, -650, 0, 200]
            }
        );
    }

    #[test]
    fn bound_compact_wire_length() {
        assert_eq!(
            compact_bytes(&json!([1.0, 0.000001, 0.0000001])),
            "[1,0.000001,1e-7]".len()
        );
        let (mut r, mut a) = fixture(Family::Nano);
        let cards: Vec<_> = (0..64).map(|i| format!("Vulkan{i}")).collect();
        r["cards"] = json!(cards);
        r["splits"] = json!([]);
        a["splits"] = json!([]);
        a["shapes"] = json!((1..=16)
            .map(|i| json!({"phase":"verify","rows":i,"share":1./16.}))
            .collect::<Vec<_>>());
        a["whole"] = json!(cards
            .iter()
            .map(|c| json!({"card":c,"us":vec![[2950;16];28]}))
            .collect::<Vec<_>>());
        let result = validate_private_prices(Family::Nano, &"a".repeat(64), &cards, &r, &a);
        assert!(matches!(result,Err(e) if e.contains("answer size")));
        // Fill a valid all-integer price table up to the exact wire cap.
        // Change an untouched final sample to add one byte.
        let cards = &cards[..32];
        r["cards"] = json!(cards);
        a["whole"] = json!(cards
            .iter()
            .map(|c| json!({"card":c,"us":vec![[1;16];28]}))
            .collect::<Vec<_>>());
        let mut extra = 60_000 - serde_json::to_vec(&a).unwrap().len();
        for card in a["whole"].as_array_mut().unwrap() {
            for row in card["us"].as_array_mut().unwrap() {
                for sample in row.as_array_mut().unwrap() {
                    let digits = extra.min(8);
                    *sample = json!(10_u32.pow(digits as u32));
                    extra -= digits;
                }
            }
        }
        assert_eq!(serde_json::to_vec(&a).unwrap().len(), 60_000);
        validate_private_prices(Family::Nano, &"a".repeat(64), cards, &r, &a).unwrap();
        a["whole"][31]["us"][27][15] = json!(10);
        assert!(validate_private_prices(Family::Nano, &"a".repeat(64), cards, &r, &a).is_err());
    }
}
