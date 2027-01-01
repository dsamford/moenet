//! Standalone Rust segment owner. Trust only local operator-provided plans,
//! immutable checkpoint files and reviewed, pinned native libraries.
mod abi;
mod device;
mod lifetime;
mod observe;
mod pool;
mod stage;
use stage::TensorRef;
include!("../../file_runner.rs");

fn stream(p: Plan, out: &Path) -> Result<()> {
    let f = family(&p)?;
    topology(&p, f)?;
    let start = Instant::now();
    let mut files = checkpoints(&p)?;
    run_loaded(&p, f, &mut files, out, start, |_| Ok(()))
}

fn main() -> Result<()> {
    lifetime::start()?;
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, backend, path, hash] if cmd == "probe" => {
            device::probe(Path::new(path), backend, hash)
        }
        [cmd, plan, file] if cmd == "run" => {
            let source = File::open(plan).map_err(|_| "cannot read plan")?;
            let p = serde_json::from_reader(source.take(1 << 20))
                .map_err(|e| format!("invalid plan at line {}", e.line()))?;
            stream(p, Path::new(file))
        }
        _ => Err("expected probe BACKEND LIBRARY SHA256 or run PLAN.json NEW_OUTPUT.f32".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_missing_layers_and_spurious_head() {
        let card = serde_json::json!({"backend":"cuda","library":"x","sha256":"x","index":0,"arch":"sm_120","product":"RTX","path":"matrix","budget_mib":4096});
        let mut plan: Plan = serde_json::from_value(serde_json::json!({
            "family":"nano","tile":16,"tokens":[1,2],"shards":[{"file":"x","sha256":"x"}],
            "stages":[{"device":card,"first":0,"end":4},{"device":card,"first":4,"end":5}]
        }))
        .unwrap();
        assert!(topology(&plan, Family::Nano).is_ok());
        plan.stages[1].first = 3;
        assert!(topology(&plan, Family::Nano).is_err());
        plan.stages[1].first = 4;
        plan.logits = true;
        assert!(topology(&plan, Family::Nano).is_err());
        plan.stages[1].end = 40;
        assert!(topology(&plan, Family::Nano).is_ok());
        plan.tile = 17;
        assert!(topology(&plan, Family::Nano).is_err());
    }
}
