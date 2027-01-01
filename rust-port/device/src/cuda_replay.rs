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
}

impl Request {
    fn validate(&self, max: usize, reference: bool) -> Result<()> {
        if !(1..=max).contains(&self.width) {
            return Err("replay width outside admitted tile".into());
        }
        if !reference && (self.attention || self.recurrence) {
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
        seg.audit_cuda_profile(Experiments {
            attention: req.attention,
            recurrence: req.recurrence,
        })?;
        let mut ns = Vec::new();
        output.clear();
        let before = seg.dispatch_count();
        for (index, x) in values.chunks(stride * req.width).enumerate() {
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
        response(
            json!({"ns":ns,"dispatches":seg.dispatch_count()-before,"digest":digest,"rows":p.tokens.len()}),
        )?;
    }
    seg.audit()
}

#[test]
fn guard_replay_control_and_width() {
    let mut r = Request {
        width: 16,
        attention: false,
        recurrence: false,
        rollback: false,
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
