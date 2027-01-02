//! Local qualification only. A single authenticated, resident segment is
//! reused across profiles. No remote commands, sampling, or serving state.
use crate::cuda::Experiments;
use crate::stage::{all_finite, raw, Segment};
use crate::{checkpoints, lifetime, topology, Family, Limits, Plan, Result, Source};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{self, BufRead, Read, Write},
    path::Path,
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    width: usize,
    attention: bool,
    recurrence: bool,
    rollback: bool,
    // Optional prefix length for small-row tests. The first pass is always
    // the entire authenticated recording, including the reference suffix.
    #[serde(default)]
    rows: Option<usize>,
    #[serde(default)]
    trial: Option<Trial>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct Trial {
    kernels: Option<String>,
    overlap: u8,
    large: bool,
    short: bool,
    reuse: bool,
}

impl Trial {
    fn validate(&self, reference: bool) -> Result<()> {
        if self.overlap > 2 || (self.reuse && !self.large) {
            return Err("invalid overlap or reuse without large products".into());
        }
        if !reference && (self.overlap != 0 || self.large || self.short || self.kernels.is_some()) {
            return Err("establish the reference before changing dispatch".into());
        }
        Ok(())
    }
}

impl Request {
    fn validate(&self, max: usize, reference: bool) -> Result<()> {
        if !(1..=max).contains(&self.width) {
            return Err("replay width outside admitted tile".into());
        }
        if let Some(trial) = &self.trial {
            trial.validate(reference)?;
        }
        if !reference && (self.attention || self.recurrence || self.rows.is_some()) {
            return Err("run the reference first".into());
        }
        Ok(())
    }
}

fn response(value: serde_json::Value) -> Result<()> {
    let mut output = io::stdout().lock();
    writeln!(output, "{value}")
        .and_then(|_| output.flush())
        .map_err(|_| "could not write replay result".into())
}

pub(crate) fn run(path: &Path) -> Result<()> {
    if crate::driver::selection::baseline()? {
        return Err(
            "CUDA replay requires per-run kernel selection, clear MOENET_KERNELS=baseline".into(),
        );
    }
    let plan = File::open(path).map_err(|_| "cannot open replay plan")?;
    if plan.metadata().map_err(|_| "cannot stat plan")?.len() > 1 << 20 {
        return Err("replay plan too large".into());
    }
    let p: Plan = serde_json::from_reader(io::BufReader::new(plan))
        .map_err(|e| format!("invalid replay plan: {e}"))?;
    let f = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("unknown replay family".into()),
    };
    topology(&p, f)?;
    let s = &p.stages[0];
    if p.tokens.len() > 4096 || p.logits || p.stages.len() != 1 || !s.resident_cuda() {
        return Err("expected one resident CUDA segment of up to 4096 rows".into());
    }
    let d = f.config();
    let stride = d.width * d.streams;
    let input = p.input.as_ref().ok_or("recorded residuals required")?;
    let mut values = vec![];
    let mut source =
        Source::Residual(File::open(&input.file).map_err(|_| "cannot open recording")?);
    source.tile(&p.tokens, d.streams, stride, &mut values)?;
    // Hash the exact buffered bytes consumed below.
    let mut extra = [0u8; 1];
    let Source::Residual(mut recording) = source else {
        unreachable!()
    };
    if recording.read(&mut extra).map_err(|_| "recording length")? != 0
        || !format!("{:x}", Sha256::digest(raw(&values))).eq_ignore_ascii_case(&input.sha256)
    {
        return Err("recorded residual digest or length mismatch".into());
    }
    let setup = Instant::now();
    let mut files = checkpoints(&p)?;
    let auth_ns = setup.elapsed().as_nanos();
    eprintln!("replay_authenticated_ns,{auth_ns}");
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let mut seg = Segment::new(s, f, &mut files, limits, false, &mut BTreeSet::new())?;
    Segment::connect(std::slice::from_mut(&mut seg))?;
    let device_bytes = seg.audit_cuda_profile(Experiments::default())?;
    let mut expected = Vec::<f32>::with_capacity(values.len());
    let mut output = Vec::<f32>::with_capacity(values.len());
    response(
        json!({"ready":true,"auth_ns":auth_ns,"setup_ns":setup.elapsed().as_nanos(),"device_bytes":device_bytes}),
    )?;
    let mut trials = None;
    let mut stdin = io::stdin().lock();
    loop {
        let mut line = String::new();
        if (&mut stdin)
            .take(1025)
            .read_line(&mut line)
            .map_err(|_| "read replay request")?
            == 0
        {
            break;
        }
        if line.len() > 1024 {
            return Err("replay request too long".into());
        }
        let req: Request = serde_json::from_str(&line).map_err(|_| "invalid replay request")?;
        req.validate(p.tile, !expected.is_empty())?;
        if *trials.get_or_insert(req.trial.is_some()) != req.trial.is_some() {
            return Err("a replay session cannot mix trial and legacy requests".into());
        }
        let rows = req.rows.unwrap_or(p.tokens.len());
        if !(1..=p.tokens.len()).contains(&rows) {
            return Err("replay prefix outside the recording".into());
        }
        seg.audit_cuda_profile(Experiments {
            attention: req.attention,
            recurrence: req.recurrence,
        })?;
        if let Some(t) = &req.trial {
            crate::cuda::kernels::replay_policy(t.kernels.as_deref())?;
            crate::cuda::step::set_overlap_profile(Some(t.overlap))?;
            seg.replay_products(t.short, t.large, t.reuse)?;
        }
        let initial = seg.replay_counts()?;
        let mut ns = Vec::new();
        output.clear();
        let before = seg.dispatch_count();
        for (index, x) in values[..rows * stride]
            .chunks(stride * req.width)
            .enumerate()
        {
            lifetime::boundary()?;
            let pos = index * req.width;
            let t = Instant::now();
            let y = seg.decode(pos, x)?;
            ns.push(t.elapsed().as_nanos());
            if y.len() != x.len() || !all_finite(&y) {
                return Err("invalid replay output".into());
            }
            if !expected.is_empty() {
                let start = pos * stride;
                if let Some(i) = raw(&y)
                    .iter()
                    .zip(raw(&expected[start..start + y.len()]))
                    .position(|(a, b)| a != b)
                {
                    return Err(format!("residual mismatch at byte {}", start * 4 + i));
                }
            }
            if req.rollback {
                let skip = (x.len() / stride).saturating_sub(7);
                seg.rollback(pos + skip)?;
                let redo = seg.decode(pos + skip, &x[skip * stride..])?;
                if raw(&redo) != raw(&y[skip * stride..]) {
                    return Err(format!("rollback mismatch at {}", pos + skip));
                }
            }
            output.extend_from_slice(&y);
        }
        if expected.is_empty() {
            expected.extend_from_slice(&output);
        }
        let digest = format!("{:x}", Sha256::digest(raw(&output)));
        let mut reply = json!({
            "ns":ns, "dispatches":seg.dispatch_count()-before, "digest":digest, "rows":rows
        });
        if req.trial.is_some() {
            let mut counts = seg.replay_counts()?;
            for (n, at) in counts.iter_mut().zip(initial) {
                *n = n
                    .checked_sub(at)
                    .ok_or("CUDA graph counters went backwards")?;
            }
            reply["graph"] = json!(counts);
        }
        response(reply)?;
    }
    seg.audit()
}

#[test]
fn require_full_reference_and_independent_profiles() {
    let mut r: Request = serde_json::from_str(
        r#"{"width":4,"attention":false,"recurrence":false,"rollback":true,"trial":{}}"#,
    )
    .unwrap();
    assert!(r.validate(512, false).is_ok());
    r.rows = Some(128);
    assert!(r.validate(512, false).is_err());
    assert!(r.validate(512, true).is_ok());
    let mut trial = Trial {
        overlap: 2,
        ..Trial::default()
    };
    assert!(trial.validate(false).is_err());
    assert!(trial.validate(true).is_ok());
    trial.overlap = 3;
    assert!(trial.validate(true).is_err());
    trial.overlap = 1;
    trial.reuse = true;
    assert!(trial.validate(true).is_err());
    trial.large = true;
    assert!(trial.validate(true).is_ok());
}

#[test]
fn guard_replay_control_and_width() {
    let mut r = Request {
        width: 16,
        attention: false,
        recurrence: false,
        rollback: false,
        trial: None,
        rows: None,
    };
    assert!(r.validate(16, false).is_ok());
    for (a, b) in [(true, false), (false, true), (true, true)] {
        r.attention = a;
        r.recurrence = b;
        assert!(r.validate(16, false).is_err());
        assert!(r.validate(16, true).is_ok());
    }
    assert!(r.validate(15, true).is_err());
    r.width = 0;
    assert!(r.validate(16, true).is_err());
}
