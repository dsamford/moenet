//! Qualification-only A/B. Authenticate each shard once, then run the
//! ordinary segment path twice with separate GPU contexts and replay checks.
use super::*;
use serde_json::Value;

fn read(path: &Path) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take((1 << 20) + 1).read_to_end(&mut bytes))
        .map_err(|_| "resident plan read failed")?;
    if bytes.len() > 1 << 20 {
        return Err("expected a short qualification plan".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn pair(a: Value, mut b: Value) -> Result<(Family, Plan, Plan)> {
    let paged: Plan = serde_json::from_value(b.clone()).map_err(|e| e.to_string())?;
    let slot_count = b
        .pointer_mut("/stages/0")
        .and_then(Value::as_object_mut)
        .and_then(|stage| {
            stage.remove("expert_store_mib");
            stage.remove("block_slots");
            stage.remove("expert_slots")
        })
        .and_then(|n| n.as_u64());
    if slot_count.is_none_or(|n| !(1..512).contains(&n)) || a != b {
        return Err(
            "plans must differ only by 1..511 expert_slots, block_slots and their store".into(),
        );
    }
    let eager: Plan = serde_json::from_value(a).map_err(|e| e.to_string())?;
    let f = match eager.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("invalid family".into()),
    };
    topology(&eager, f)?;
    topology(&paged, f)?;
    let stage = &eager.stages[0];
    if eager.logits
        || eager.stages.len() != 1
        || !stage.helpers.is_empty()
        || !f
            .routed()
            .iter()
            .any(|b| (stage.first..stage.end).contains(b))
    {
        return Err("expected one unsplit routed segment with residual output".into());
    }
    Ok((f, eager, paged))
}

pub(super) fn run(a: &Path, b: &Path, dir: &Path) -> Result<()> {
    let (f, eager, paged) = pair(read(a)?, read(b)?)?;
    std::fs::create_dir(dir).map_err(|_| "expected a fresh resident-check directory")?;
    let start = Instant::now();
    let mut files = checkpoints(&eager)?;
    eprintln!("resident_auth_ns,{}", start.elapsed().as_nanos());
    let first = dir.join("eager.f32");
    let second = dir.join("paged.f32");
    for (mode, plan, path) in [("eager", &eager, &first), ("paged", &paged, &second)] {
        eprintln!("resident_phase,{mode}");
        run_loaded(plan, f, &mut files, path, Instant::now(), |_| Ok(()))?;
    }
    let mut a = File::open(first).map_err(|e| e.to_string())?;
    let mut b = File::open(second).map_err(|e| e.to_string())?;
    let words = eager.tokens.len() * f.config().width * f.config().streams;
    let mut x = vec![0; 1 << 16];
    let mut y = vec![0; x.len()];
    for pos in (0..words * 4).step_by(x.len()) {
        let n = (words * 4 - pos).min(x.len());
        a.read_exact(&mut x[..n])
            .and_then(|()| b.read_exact(&mut y[..n]))
            .map_err(|_| "truncated residuals")?;
        if let Some(i) = x[..n].iter().zip(&y).position(|(l, r)| l != r) {
            return Err(format!("resident output mismatch at byte {}", pos + i));
        }
    }
    eprintln!("resident_equal,{words}");
    Ok(())
}

#[test]
fn only_slot_count_may_change() {
    let a = serde_json::json!({"family":"nano","tile":16,"tokens":[1,2],
        "shards":[{"file":"test","sha256":"x"}],
        "stages":[{"first":0,"end":4,"device":{"backend":"cuda","index":0,"product":"GPU","budget_mib":5000}}]});
    let mut b = a.clone();
    for n in [0, 1, 11, 511, 512] {
        b["stages"][0]["expert_slots"] = n.into();
        assert_eq!(pair(a.clone(), b.clone()).is_ok(), (1..512).contains(&n));
    }
    b["stages"][0]["expert_slots"] = 7.into();
    b["stages"][0]["expert_store_mib"] = 64.into();
    assert!(pair(a.clone(), b.clone()).is_ok());
    b["stages"][0]["block_slots"] = serde_json::json!({"3":9});
    assert!(pair(a.clone(), b.clone()).is_ok());
    b["tokens"][0] = 3.into();
    assert!(pair(a, b).is_err());
}
