//! Direct Rust GPU worker. No Moenet library or system compiler at runtime.
#[macro_use]
#[path = "../../log_line.rs"]
mod log_line;
#[cfg(feature = "bounds")]
mod bounds_check;
#[cfg(test)]
#[path = "../convergence.rs"]
mod convergence;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(all(feature = "cuda", feature = "qualification"))]
mod cuda_replay;
// The proof statement and executable use the same remainder expression.
mod arena_map;
#[allow(clippy::manual_is_multiple_of)]
#[path = "../../device_bounds.rs"]
mod device_bounds;
mod driver;
mod host_room;
#[cfg(feature = "qualification")]
mod layer_check;
#[path = "../../native-worker/src/lifetime.rs"]
mod lifetime;
#[cfg(feature = "qualification")]
mod long;
#[path = "../../matrix_bounds.rs"]
mod matrix_bounds;
mod prefill;
mod private;
mod reach;
#[cfg(feature = "qualification")]
mod resident_check;
mod stage;
#[cfg(all(feature = "cuda", feature = "qualification"))]
mod step_check;
use driver::r9700::{self, Attention};
include!("../../file_runner.rs");
include!("../../checking.rs");

#[cfg(test)]
mod context_tests;

/// A plan for `run`, and the attention kernels if it names them. None: what
/// the environment of this process selects.
fn read_plan(plan: &str) -> Result<(Plan, Option<Attention>)> {
    let f = File::open(plan).map_err(|_| "cannot read plan")?;
    // One million decimal token IDs and ordinary JSON indentation.
    if f.metadata().map_err(|_| "cannot stat plan")?.len() > 16 << 20 {
        return Err("plan too large".into());
    }
    let invalid = |e| format!("invalid plan: {e}");
    let mut all: serde_json::Map<String, serde_json::Value> =
        serde_json::from_reader(std::io::BufReader::new(f)).map_err(invalid)?;
    let kind = all
        .remove("attention")
        .map(serde_json::from_value)
        .transpose()
        .map_err(invalid)?;
    Ok((serde_json::from_value(all.into()).map_err(invalid)?, kind))
}

/// Length and times of the plans' files. A later change shows in them.
fn stamps(p: &Plan) -> Result<Vec<impl PartialEq + use<>>> {
    let stamp = |a: &Artifact| {
        let m = a.file.metadata().map_err(|_| "cannot stat checkpoint")?;
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            (m.dev(), m.ino(), m.ctime(), m.ctime_nsec())
        };
        #[cfg(not(unix))]
        let id = ();
        let time = m.modified().map_err(|_| "cannot stat checkpoint")?;
        Ok((m.len(), time, id))
    };
    p.shards.iter().map(stamp).collect()
}

fn admit(p: &Plan, f: Family, kind: Option<Attention>) -> Result<()> {
    topology(p, f)?;
    if kind == Some(Attention::Precise)
        && (f != Family::Nano || !p.stages.iter().all(Stage::scored))
    {
        return Err("precise attention needs Nano with whole layers on R9700s".into());
    }
    Ok(())
}

fn check_attention(s: &Segment, kind: Option<Attention>) -> Result<()> {
    match kind {
        Some(kind) if s.precise()? != (kind == Attention::Precise) => {
            Err("this card can't run the attention in the plan".into())
        }
        _ => Ok(()),
    }
}

/// Times of one batch of `tile` rows and of a short one, for the plan's single
/// stage. Its input has `tile` rows. null: the card was too busy. Only times
/// leave this run, so it doesn't take the minute for the checkpoint's digest.
fn speed(plan: &str, out: &str) -> Result<()> {
    let (p, kind) = read_plan(plan)?;
    let f = family(&p)?;
    admit(&p, f, kind)?;
    let ([stage], Some(input)) = (&p.stages[..], &p.input) else {
        return Err("speed needs one stage and its input".into());
    };
    if p.tokens.len() != p.tile || p.tile < stage::timing::SHORT || !stage.helpers.is_empty() {
        return Err("speed needs one batch of rows and a single card".into());
    }
    if let Some(kind) = kind {
        r9700::attention(kind)?;
    }
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let d = f.config();
    verify(&input.file, &input.sha256)?;
    let mut rows = vec![];
    let file = File::open(&input.file).map_err(|_| "missing residual stream")?;
    Source::Residual(file).tile(&p.tokens, d.streams, d.width * d.streams, &mut rows)?;
    let open = |a: &Artifact| match Rad::magic(&a.file)? {
        true => Gguf::from_rad(Rad::open(&a.file)?, Family::Nano),
        false => Gguf::open(&a.file),
    };
    let mut files = p.shards.iter().map(open).collect::<Result<Vec<_>>>()?;
    let mut s = Segment::new(stage, f, &mut files, limits, false, &mut BTreeSet::new())?;
    check_attention(&s, kind)?;
    let prompt = stage::timing::measure(&mut s, p.tile, &rows, &d)?;
    s.reset()?;
    let answer = stage::timing::measure(&mut s, stage::timing::SHORT, &rows, &d)?;
    s.audit()?;
    let all = serde_json::json!({"rows": p.tile, "prompt_ns": prompt, "short": stage::timing::SHORT, "answer_ns": answer});
    let mut file = File::create_new(out).map_err(|_| "expected a fresh output file")?;
    file.write_all(all.to_string().as_bytes())
        .map_err(|_| "output write failed".into())
}

/// Separate runs over the same checkpoint. Its digests are checked once, as at
/// every start, and the same open files serve all runs.
fn run(pairs: &[String]) -> Result<()> {
    let plans = pairs
        .chunks(2)
        .map(|p| read_plan(&p[0]))
        .collect::<Result<Vec<_>>>()?;
    let (first, attention) = &plans[0];
    let f = family(first)?;
    for (p, kind) in &plans {
        let same = |(a, b): (&Artifact, &Artifact)| a.file == b.file && a.sha256 == b.sha256;
        let equal =
            p.shards.len() == first.shards.len() && p.shards.iter().zip(&first.shards).all(same);
        if p.family != first.family || !equal {
            return Err("several runs need the same checkpoint".into());
        }
        // This choice is for the whole process.
        if kind != attention {
            return Err("several runs need the same attention".into());
        }
        admit(p, f, *kind)?;
    }
    if let Some(kind) = attention {
        r9700::attention(*kind)?;
    }
    let loaded = |s: &Segment| check_attention(s, *attention);
    let start = Instant::now();
    let before = stamps(first)?;
    let mut files = checkpoints(first)?;
    eprintln!("checkpoint_ns,{}", start.elapsed().as_nanos());
    for ((p, _), out) in plans.iter().zip(pairs.chunks(2).map(|p| &p[1])) {
        run_loaded(p, f, &mut files, Path::new(out), Instant::now(), loaded)?;
    }
    if stamps(first)? != before {
        return Err("the checkpoint changed during the runs".into());
    }
    Ok(())
}

/// Tests a smaller card: fill HIP device 0 until only MOENET_TEST_FREE_MIB
/// are free, for as long as the process runs.
#[cfg(all(feature = "hip", feature = "qualification"))]
fn crowd() -> Result<Option<moenet_accelerator::Device>> {
    let Some(mib) = std::env::var_os("MOENET_TEST_FREE_MIB") else {
        return Ok(None);
    };
    let keep = mib.to_str().and_then(|s| s.parse::<u64>().ok());
    let keep = keep.ok_or("invalid MOENET_TEST_FREE_MIB")? << 20;
    // Not through the driver, which would choose the session's kernels.
    let images: &[&[u8]] = include!(concat!(env!("OUT_DIR"), "/hip_images.rs"));
    let mut gpu = moenet_accelerator::Device::open_hip(0, images)?;
    gpu.alloc(4)?;
    let free = |gpu: &moenet_accelerator::Device| gpu.free_bytes().ok_or("free memory unknown");
    for _ in 0..8 {
        let more = free(&gpu)?.saturating_sub(keep) & !0x1f_ffff;
        if more == 0 {
            break;
        }
        gpu.alloc(more.min(gpu.max_allocation() as u64) as usize)?;
    }
    eprintln!("test_card,free_bytes,{}", free(&gpu)?);
    Ok(Some(gpu))
}

fn main() -> Result<()> {
    lifetime::start()?;
    #[cfg(feature = "hip")]
    {
        moenet_accelerator::set_hip_cancel_check(lifetime::cancelled);
        moenet_accelerator::enable_hip_worker_watchdog();
    }
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    #[cfg(all(feature = "hip", feature = "qualification"))]
    let _full = crowd()?;
    // A Mac would go to sleep in the middle of a long answer.
    #[cfg(target_os = "macos")]
    let _awake = match args.first().map(String::as_str) {
        None | Some("version" | "reach" | "probe") => None,
        _ => moenet_macos::Awake::new()
            .map_err(|e| eprintln!("warning: this Mac may fall asleep: {e}"))
            .ok(),
    };
    match args.as_slice() {
        #[cfg(feature = "bounds")]
        [cmd, model, widths @ ..] if cmd == "bounds" && widths.len() < 2 => {
            bounds_check::run(Path::new(model), widths.first().map(String::as_str))
        }
        #[cfg(all(feature="cuda",feature="qualification"))]
        [cmd, plan] if cmd=="cuda-replay" => cuda_replay::run(Path::new(plan)),
        [cmd, plan] if cmd=="prefill" => prefill::serve(Path::new(plan), false),
        // For moenet-net: the engine outlives a lost link. See transport/src/pieces.rs.
        [cmd, keep, plan] if cmd == "prefill" && keep == "--keep" => prefill::serve(Path::new(plan), true),
        #[cfg(feature = "qualification")]
        [cmd,eager,paged,dir] if cmd=="resident-check"=>resident_check::run(Path::new(eager),Path::new(paged),Path::new(dir)),
        // Grows with every change of the messages between two engines.
        [cmd] if cmd == "version" => {
            // Legacy session 2 also supports Flash header queries and single
            // blocks. Only advertise a distributed Flash engine with RDG4.
            println!("{}", serde_json::json!({"session":2,"flash_remote":1}));
            Ok(())
        }
        [cmd] if cmd == "reach" => reach::run(),
        [cmd, config] if cmd == "serve" => stage::serve::run(Path::new(config)),
        [cmd,plan,out] if cmd=="generate"=>stage::generate::run(Path::new(plan),Path::new(out)),
        #[cfg(feature="qualification")]
        [cmd,plan,dir] if cmd=="long"=>long::run(Path::new(plan),Path::new(dir)),
        #[cfg(feature="qualification")]
        [cmd, plan,input,out,repeats] if cmd=="draft-check" => stage::draft::check(Path::new(plan),Path::new(input),Path::new(out),repeats),
        [cmd, plan] if cmd=="draft-serve" => stage::draft::serve(Path::new(plan)),
        [cmd, plan, path] if cmd == "draft" => stage::draft::run(Path::new(plan),Path::new(path)),
        [cmd, backend, index] if cmd == "probe" => {
            let mut dev = driver::Gpu::open(backend, index.parse().map_err(|_| "bad ordinal")?)?;
            let matrix = dev.select_path("auto")?;
            let precise = backend == "hip" && dev.architecture().as_deref() == Some("gfx1201");
            let attention = if precise {
                &["exact", "precise"][..]
            } else {
                &["exact"]
            };
            println!(
                "{}",
                serde_json::json!({"backend":backend,"product":dev.name(),"pci":dev.pci(),"free":dev.free_bytes(),"max_allocation":dev.max_allocation(),"matrix":dev.matrix_info(),"keep":true,"architecture":dev.architecture(),"automatic":if matrix {"matrix"}else{"direct"},"attention":attention})
            );
            Ok(())
        }
        #[cfg(all(any(feature = "cuda", feature = "hip"), feature = "qualification"))]
        [cmd, rest @ ..] if cmd == "dots" => driver::dot_check::run(rest),
        [cmd, backend, rest @ ..] if cmd == "check" => stage::operators::run(backend, rest),
        #[cfg(feature = "qualification")]
        [cmd, plan, dir, rest @ ..] if cmd == "layers" && rest.len() < 2 => {
            layer_check::run(Path::new(plan), Path::new(dir), rest.first().map(Path::new))
        }
        #[cfg(all(feature = "cuda", feature = "qualification"))]
        [cmd, plan] if cmd == "steps" => step_check::run(Path::new(plan)),
        [cmd, pairs @ ..]
            if cmd == "run" && (2..=32).contains(&pairs.len()) && pairs.len().is_multiple_of(2) =>
        {
            run(pairs)
        }
        [cmd, plan, out] if cmd == "speed" => speed(plan, out),
        _ => Err(
            "expected version, serve CONFIG.json, generate REQUEST.json NEW_OUTPUT.json, prefill PLAN.json, probe BACKEND ORDINAL, check BACKEND ..., speed PLAN.json NEW_OUTPUT.json, draft PLAN.json NEW_OUTPUT.json or run PLAN.json NEW_OUTPUT.f32 [PLAN.json NEW_OUTPUT.f32 ...]"
                .into(),
        ),
    }
}
