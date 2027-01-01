//! `steps MODEL.gguf` or `steps PLAN.json`: single kernel starts against one CUDA graph per step,
//! alternating inside one process on one loaded segment. Output must match
//! bit for bit. The report names the card and the scheduling setting, but
//! no path, address, serial number or host name.
use super::*;
use crate::cuda::step::Mode;

const MODES: [Mode; 3] = [Mode::Single, Mode::Tape, Mode::Graph];
const ROUNDS: usize = 6;
/// Steps at the start of a round that aren't timed. They build the graph
/// and bring the card out of its idle clocks.
const WARM: usize = 20;

fn median(v: &mut [u128]) -> f64 {
    v.sort_unstable();
    v[v.len() / 2] as f64 / 1e6
}

/// The setting as Windows stores it. It takes effect after a restart.
#[cfg(windows)]
fn scheduling() -> &'static str {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let output = std::process::Command::new(Path::new(&root).join(r"System32\reg.exe"))
        .args([
            "query",
            r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
            "/v",
            "HwSchMode",
        ])
        .output();
    let text = match output {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ => return "not set (driver default)",
    };
    match text.split_whitespace().last() {
        Some("0x2") => "on",
        Some("0x1") => "off",
        _ => "unknown value",
    }
}
#[cfg(not(windows))]
fn scheduling() -> &'static str {
    "not applicable (Linux)"
}

/// Blocks 0 to 6 of a complete Nano file on the first CUDA card. The file is
/// taken as it is: this compares a build with itself, never two files.
fn plan_for(model: &Path) -> Result<Plan> {
    const MIB: u64 = 1 << 20;
    let gpu = driver::Gpu::open("cuda", 0)?;
    let free = gpu.free_bytes().ok_or("free CUDA memory unknown")? / MIB;
    let budget = free.saturating_sub(2200).min(16000);
    serde_json::from_value(serde_json::json!({
        "family": "nano",
        "shards": [{"file": model, "sha256": ""}],
        "stages": [{"first": 0, "end": 7, "device": {
            "backend": "cuda", "path": "matrix", "index": 0, "product": gpu.name(), "budget_mib": budget}}],
        "tile": 16,
        "tokens": (0..4096u32).map(|i| 1000 + i * 7919 % 120_000).collect::<Vec<_>>(),
    }))
    .map_err(|e| e.to_string())
}

fn read_plan(plan: &Path) -> Result<Plan> {
    let file = File::open(plan).map_err(|_| "cannot read plan")?;
    if file.metadata().map_err(|_| "cannot stat plan")?.len() > 16 << 20 {
        return Err("plan too large".into());
    }
    serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| format!("invalid plan: {e}"))
}

pub(crate) fn run(path: &Path) -> Result<()> {
    #[cfg(feature = "bounds")]
    crate::cuda::guard::off();
    let model = path.extension().is_some_and(|x| x == "gguf");
    let p = if model {
        plan_for(path)?
    } else {
        read_plan(path)?
    };
    let f = match p.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("invalid family".into()),
    };
    topology(&p, f)?;
    if p.stages.len() != 1 || p.tile != 16 || p.logits {
        return Err("the step comparison needs one stage, tile 16 and no logits".into());
    }
    let d = f.config();
    let stride = d.width * d.streams;
    let rows = p.tokens.len().min(4096);
    let mut files = if !model {
        checkpoints(&p)?
    } else if cfg!(windows) {
        vec![Gguf::open_mapped(path)?]
    } else {
        vec![Gguf::open(path)?]
    };
    let mut source = match &p.input {
        Some(input) => {
            verify(&input.file, &input.sha256)?;
            Source::Residual(File::open(&input.file).map_err(|_| "missing residual stream")?)
        }
        None => Source::Embedding(load::global(&mut files, "token_embd.weight", 4 << 30)?),
    };
    let mut input = Vec::new();
    source.tile(&p.tokens[..rows], d.streams, stride, &mut input)?;
    drop(source);
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let mut segment = Segment::new(
        &p.stages[0],
        f,
        &mut files,
        limits,
        false,
        &mut BTreeSet::new(),
    )?;
    println!("card: {}", segment.card());
    println!("kernels: {}", segment.kernels());
    println!("system: {}", std::env::consts::OS);
    println!("hardware-accelerated GPU scheduling: {}", scheduling());
    println!("blocks: {} to {}", p.stages[0].first, p.stages[0].end - 1);
    println!("median ms per step; collected = single starts, sent together");
    println!("rows  single  collected  graph  graph vs single  starts  CPU us per start  CPU us per graph");
    for n in [1, 4, 16] {
        let count = (rows / n).min(400);
        if count <= WARM {
            return Err("the plan needs at least 336 tokens".into());
        }
        let mut times = [const { Vec::new() }; 3];
        let mut cost = [[0u64; 3]; 3];
        let mut reference = None;
        for round in 0..ROUNDS {
            for k in 0..MODES.len() {
                let m = (round + k) % MODES.len();
                segment.reset()?;
                segment.set_steps(MODES[m])?;
                segment.host_cost();
                let mut sha = Sha256::new();
                for (i, x) in input.chunks_exact(n * stride).take(count).enumerate() {
                    lifetime::boundary()?;
                    let start = Instant::now();
                    let y = Segment::pipeline(std::slice::from_mut(&mut segment), i * n, x)?;
                    if i >= WARM {
                        times[m].push(start.elapsed().as_nanos());
                    }
                    for v in &y {
                        sha.update(v.to_le_bytes());
                    }
                }
                let spent = segment.host_cost();
                for (total, n) in cost[m].iter_mut().zip(spent) {
                    *total += n;
                }
                let digest = sha.finalize();
                if *reference.get_or_insert(digest) != digest {
                    return Err(format!("{:?} changed the output at {n} rows", MODES[m]));
                }
            }
        }
        let [single, tape, graph] = times.each_mut().map(|v| median(v));
        // Collected starts are the only ones timed without the code between.
        let [_, [tape_ns, starts, steps], [graph_ns, _, graphs]] = cost;
        println!(
            "{n:>4}  {single:>6.3}  {tape:>9.3}  {graph:>5.3}  {:>+14.1}%  {:>6}  {:>16.2}  {:>16.1}",
            (graph / single - 1.0) * 100.0,
            starts / steps.max(1),
            tape_ns as f64 / starts.max(1) as f64 / 1e3,
            graph_ns as f64 / graphs.max(1) as f64 / 1e3,
        );
    }
    println!("output: identical in all three modes");
    Ok(())
}
