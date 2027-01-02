//! Every basket represents delivery of one accepted outcome per domain with
//! equal spend weight. A zero-yield domain makes the whole price unknown.
use super::*;
type Rows<'a> = [&'a Sample<'a>];

fn grouped<'a>(
    all: &Rows<'a>,
    key: impl Fn(&Sample) -> String,
) -> BTreeMap<String, Vec<&'a Sample<'a>>> {
    let mut groups = BTreeMap::new();
    for r in all {
        groups.entry(key(r)).or_insert_with(Vec::new).push(*r);
    }
    groups
}
pub(super) fn groups(
    all: &Rows,
    key: impl Fn(&Sample) -> String,
    f: impl Fn(&Rows) -> Value,
) -> Value {
    grouped(all, key)
        .iter()
        .map(|(k, rows)| (k.clone(), f(rows)))
        .collect()
}
fn n(all: &Rows, select: impl Fn(&Sample) -> bool) -> usize {
    all.iter().filter(|r| select(r)).count()
}
fn sum(all: &Rows, cost: impl Fn(&Sample) -> f64) -> f64 {
    all.iter().map(|r| cost(r)).sum()
}
fn div(cost: f64, count: usize) -> Option<f64> {
    (count != 0).then(|| cost / count as f64)
}
fn incomplete(all: &Rows) -> bool {
    all.iter().any(|r| r.status == "unsupported")
}
pub(super) fn basket(
    all: &Rows,
    accepted: impl Fn(&Sample) -> bool,
    cost: impl Fn(&Sample) -> f64,
) -> Option<f64> {
    if incomplete(all) {
        return None;
    }
    let domains = grouped(all, |r| r.tag("domain").to_owned());
    let mut total = 0.;
    for rows in domains.values() {
        total += div(sum(rows, &cost), n(rows, &accepted))?;
    }
    div(total, domains.len())
}

fn summarize(all: &Rows) -> Value {
    let mut counts = BTreeMap::new();
    let mut ratings = BTreeMap::new();
    let mut below = BTreeMap::new();
    let mut times = vec![];
    for r in all {
        *counts.entry(r.status).or_insert(0usize) += 1;
        if r.status != "unsupported" {
            times.push(r.elapsed);
        }
        if let Some(v) = r
            .review
            .as_ref()
            .filter(|_| r.grade.functional && !r.grade.blocker)
        {
            for &axis in axes(r.item) {
                let i = v.human["ratings"][axis].as_u64().unwrap() as usize;
                ratings.entry(axis).or_insert([0usize; 5])[i] += 1;
                if i < 3 {
                    *below.entry(axis).or_insert(0usize) += 1;
                }
            }
        }
    }
    times.sort_by(f64::total_cmp);
    let percentile = |p: usize| {
        times
            .get((p * times.len()).div_ceil(100).saturating_sub(1))
            .copied()
    };
    let usd = sum(all, |r| r.cost);
    let functional = n(all, |r| r.grade.functional);
    let ready = n(all, |r| r.grade.ready);
    let premium = n(all, |r| r.grade.premium);
    let price = |k| if incomplete(all) { None } else { div(usd, k) };
    json!({"assigned":all.len(),"counts":counts,"functional":functional,"blocked":n(all,|r|r.grade.blocker),
        "ready":ready,"premium":premium,"readyRate":div(ready as f64,all.len()),"serviceUsd":usd,"usd":usd,
        "reviewSeconds":0,"repairSeconds":0,"perAttemptUsd":price(all.len()),"perFunctionalUsd":price(functional),
        "perReadyUsd":price(ready),"perPremiumUsd":price(premium),"p50ElapsedMs":percentile(50),"p95ElapsedMs":percentile(95),
        "belowReady":below,"ratingCounts":ratings})
}

pub(super) fn slice(all: &Rows) -> Value {
    let ready = n(all, |r| r.grade.ready);
    let usd = sum(all, |r| r.cost);
    let mut visible: Vec<_> = all
        .iter()
        .filter_map(|r| r.final_usage?.get("visible")?.as_u64())
        .collect();
    visible.sort_unstable();
    let price = if incomplete(all) {
        None
    } else {
        div(usd, ready)
    };
    json!({"n":all.len(),"ready":ready,"spendUsd":usd,"pooledPerReadyUsd":price,"contextFull":n(all,|r|r.status=="context-full"),"finalVisible":visible})
}

fn contrasts(all: &Rows) -> Checked<Value> {
    let mut evidence = BTreeMap::new();
    let mut revision = vec![];
    let mut missing = false;
    for rows in grouped(all, |r| r.tag("cluster").to_owned()).values() {
        let arm = |s: &str| {
            rows.iter()
                .copied()
                .find(|r| r.tag("arm") == s)
                .ok_or_else(|| format!("missing contrast arm {s}"))
        };
        match rows[0].tag("domain") {
            "evidence" => {
                let long = arm("long")?;
                let counts = evidence
                    .entry(long.item["input"].to_string())
                    .or_insert(Some([0usize; 6]));
                if incomplete(rows) {
                    *counts = None;
                    continue;
                }
                if let Some(c) = counts {
                    let short = arm("short")?.grade.ready;
                    let success = long.grade.ready;
                    c[0] += 1;
                    c[1] += usize::from(short);
                    c[2] += usize::from(short && success);
                    c[3] += usize::from(success && arm("counterfactual")?.grade.ready);
                    c[4] += usize::from(arm("absent")?.grade.ready);
                    c[5] += usize::from(rows.iter().all(|r| r.grade.ready));
                }
            }
            "revision" => {
                missing |= incomplete(rows);
                let switch = arm("switch")?.grade.ready;
                let hold = arm("hold")?.grade.ready;
                revision.push([
                    switch && hold,
                    arm("switch-single")?.grade.ready && !switch,
                    arm("hold-single")?.grade.ready && !hold,
                ]);
            }
            _ => {}
        }
    }
    let evidence: Value = evidence
        .into_iter()
        .map(|(k, c)| {
            (
                k,
                c.map(|[worlds, short, both, counter, absent, all]| {
                    json!({
        "worlds":worlds,"shortReady":short,"retained":both,"retention":div(both as f64,short),
        "longAndCounterfactual":counter,"correctAbstentions":absent,"allFour":all})
                })
                .unwrap_or(Value::Null),
            )
        })
        .collect();
    let count = |i: usize| revision.iter().filter(|r| r[i]).count();
    Ok(
        json!({"evidence":evidence,"revision":(!missing).then(||json!({"worlds":revision.len(),"switchAndHold":count(0),
        "lostSwitch":count(1),"lostHold":count(2)}))}),
    )
}
pub(super) fn score(all: &Rows, mut meta: Value) -> Checked<Value> {
    if grouped(all, |r| r.tag("domain").to_owned()).len() != 7 {
        return Err("incomplete domain coverage".into());
    }
    meta["basketReadyUsd"] = json!(basket(all, |r| r.grade.ready, |r| r.cost));
    meta["basketPremiumUsd"] = json!(basket(all, |r| r.grade.premium, |r| r.cost));
    meta["pooled"] = summarize(all);
    for (key, field) in [
        ("domain", "byDomain"),
        ("shape", "byShape"),
        ("arm", "byArm"),
    ] {
        meta[field] = groups(all, |r| r.tag(key).to_owned(), summarize);
    }
    meta["contrasts"] = contrasts(all)?;
    Ok(meta)
}

fn confusion(
    rows: &Rows,
    predict: impl Fn(&Sample) -> bool,
    truth: impl Fn(&Sample) -> bool,
) -> Value {
    let (mut tp, mut tn, mut fp, mut miss) = (0usize, 0usize, 0usize, 0usize);
    for r in rows {
        match (predict(r), truth(r)) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (true, false) => fp += 1,
            (false, true) => miss += 1,
        }
    }
    json!({"n":rows.len(),"tp":tp,"tn":tn,"fp":fp,"fn":miss,"agreement":div((tp+tn)as f64,rows.len()),
        "falseShareOfAccepts":div(fp as f64,tp+fp),"missedShareOfReady":div(miss as f64,miss+tp)})
}
fn kappa(all: &Rows, axis: &str) -> Option<f64> {
    let (mut a, mut b, mut observed, mut expected) = ([0usize; 5], [0usize; 5], 0usize, 0usize);
    for r in all {
        let review = r.review.as_ref()?;
        let x = review.ai["ratings"][axis].as_u64()? as usize;
        let y = review.human["ratings"][axis].as_u64()? as usize;
        a[x] += 1;
        b[y] += 1;
        observed += x.abs_diff(y);
    }
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            expected += x * y * i.abs_diff(j);
        }
    }
    div((observed * all.len()) as f64, expected).map(|ratio| 1. - ratio)
}
pub(super) fn reviews(all: &Rows) -> Value {
    let rows: Vec<_> = all.iter().copied().filter(|r| r.review.is_some()).collect();
    let frontier = |list: &Rows| confusion(list, |r| r.predicted(), |r| r.grade.ready);
    let by_domain = groups(
        &rows,
        |r| r.tag("domain").to_owned(),
        |list| {
            let axes: Value = axes(list[0].item)
                .iter()
                .map(|&axis| (axis.to_owned(), json!(kappa(list, axis))))
                .collect();
            json!({"frontier":frontier(list),"kappa":axes})
        },
    );
    let by_grade = groups(
        &rows,
        |r| {
            let g = r.grade;
            if !g.functional || g.blocker {
                "failed"
            } else if g.premium {
                "premium"
            } else if g.ready {
                "ready"
            } else {
                "needsEdit"
            }
            .to_owned()
        },
        |list| {
            json!({"n":list.len(),"meanSeconds":div(sum(list,|r|r.repair_time),list.len()),
        "acceptedAsDelivered":n(list,|r|r.accepted),"stillRejected":n(list,|r|!r.repaired)})
        },
    );
    json!({
        "humans":confusion(&rows,|r|r.review.as_ref().unwrap().first.ready,|r|r.review.as_ref().unwrap().second.ready),
        "frontier":frontier(&rows),
        "premium":confusion(&rows,|r|r.review.as_ref().unwrap().predicted.premium,|r|r.grade.premium),
        "holistic":confusion(&rows,|r|r.review.as_ref().unwrap().ai["holistic"].as_u64().unwrap()>=3,|r|r.accepted),
        "escalations":n(&rows,|r|r.review.as_ref().unwrap().escalate),
        "rubricVsHandoff":confusion(&rows,|r|r.grade.ready,|r|r.accepted),
        "byDomain":by_domain,"repairByGrade":by_grade})
}

// Sample whole problems within each domain. Retain the same order and
// generator for both labels, so uncertainty reflects their paired difference.
fn bootstrap(all: &Rows) -> Value {
    const DRAWS: usize = 2000;
    #[derive(Default)]
    struct Cluster<'a> {
        name: &'a str,
        cost: f64,
        user: usize,
        frontier: usize,
    }
    let mut domains: Vec<(&str, Vec<Cluster>)> = vec![];
    let mut clusters = 0;
    for r in all {
        let domain = r.tag("domain");
        let i = domains
            .iter()
            .position(|(d, _)| *d == domain)
            .unwrap_or_else(|| {
                domains.push((domain, vec![]));
                domains.len() - 1
            });
        let groups = &mut domains[i].1;
        let name = r.tag("cluster");
        let j = groups
            .iter()
            .position(|g| g.name == name)
            .unwrap_or_else(|| {
                groups.push(Cluster {
                    name,
                    ..Default::default()
                });
                clusters += 1;
                groups.len() - 1
            });
        let group = &mut groups[j];
        group.cost += r.cost;
        group.user += usize::from(r.accepted);
        group.frontier += usize::from(r.predicted());
    }
    let mut seed = 0x3c6ef372u32;
    let mut estimate = None;
    let mut samples = vec![];
    for draw in 0..=DRAWS {
        let mut change = Some(0.);
        for (_, groups) in &domains {
            let (mut a, mut b, mut spend) = (0, 0, 0.);
            for j in 0..groups.len() {
                let i = if draw == 0 {
                    j
                } else {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    ((seed as u64 * groups.len() as u64) >> 32) as usize
                };
                let g = &groups[i];
                a += g.user;
                b += g.frontier;
                spend += g.cost;
            }
            change = change.and_then(|x| Some(x + (div(spend, b)? - div(spend, a)?)));
        }
        let mean = change.and_then(|x| div(x, domains.len()));
        if draw == 0 {
            estimate = mean;
        } else if let Some(x) = mean {
            samples.push(x);
        }
    }
    samples.sort_by(f64::total_cmp);
    let ci = (samples.len() == DRAWS).then(|| [samples[49], samples[1949]]);
    json!({"draws":DRAWS,"clusters":clusters,"estimate":estimate,"ci95":ci,"zeroYieldDraws":DRAWS-samples.len()})
}

pub(super) fn economics(all: &Rows, wage: f64) -> Value {
    let service = |r: &Sample| r.cost;
    let frontier = basket(all, |r| r.predicted(), service);
    let user = basket(all, |r| r.accepted, service);
    let assisted=[0.5,1.,2.].map(|factor|{
        let hourly=wage*factor;
        let spend=|r:&Sample|r.cost+r.extra+hourly*(r.review_time+r.repair_time)/3600.;
        json!({"hourlyUsd":hourly,"totalUsd":sum(all,spend),"accepted":n(all,|r|r.repaired),"basketUsd":basket(all,|r|r.repaired,spend)})
    });
    json!({"byFunctional":basket(all,|r|r.grade.functional,service),"byFrontier":frontier,"byPanel":basket(all,|r|r.grade.ready,service),
        "byUser":user,"biasBootstrap":(!incomplete(all)).then(||bootstrap(all)),
        "frontierBiasUsd":frontier.zip(user).map(|(a,b)|a-b),"assisted":assisted})
}
