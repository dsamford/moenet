//! `bounds MODEL.gguf [ROWS,ROWS...]`: seven blocks of a complete Nano file on the first
//! CUDA card, with a check before every memory access of every kernel. The
//! report names the card, but no path, address, serial number or host name.
use super::*;
use crate::cuda::guard;

const WIDTHS: &str = "1,5,16,128,512,1024,2048";
const MOST: usize = 2048;
const MIB: u64 = 1 << 20;

/// The file is taken as it is: only the accesses are judged here.
fn plan_for(model: &Path) -> Result<Plan> {
    let gpu = driver::Gpu::open("cuda", 0)?;
    let free = gpu.free_bytes().ok_or("free CUDA memory unknown")? / MIB;
    let budget = free.saturating_sub(2200).min(16000);
    serde_json::from_value(serde_json::json!({
        "family": "nano",
        "shards": [{"file": model, "sha256": ""}],
        "stages": [{"first": 0, "end": 7, "device": {
            "backend": "cuda", "path": "matrix", "index": 0, "product": gpu.name(), "budget_mib": budget}}],
        "tile": MOST,
        "tokens": (0..2053u32).map(|i| 1000 + i * 7919 % 120_000).collect::<Vec<_>>(),
    }))
    .map_err(|e| e.to_string())
}

pub(crate) fn run(model: &Path, widths: Option<&str>) -> Result<()> {
    let widths = widths
        .unwrap_or(WIDTHS)
        .split(',')
        .map(|n| n.parse().ok().filter(|n| (1..=MOST).contains(n)))
        .collect::<Option<Vec<usize>>>()
        .ok_or("expected row counts from 1 to 2048")?;
    let p = plan_for(model)?;
    let d = Family::Nano.config();
    let stride = d.width * d.streams;
    let mut files = if cfg!(windows) {
        vec![Gguf::open_mapped(model)?]
    } else {
        vec![Gguf::open(model)?]
    };
    let mut input = Vec::new();
    Source::Embedding(load::global(&mut files, "token_embd.weight", 4 << 30)?)
        .tile(&p.tokens, d.streams, stride, &mut input)?;
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let mut segment = Segment::new(
        &p.stages[0],
        Family::Nano,
        &mut files,
        limits,
        false,
        &mut BTreeSet::new(),
    )?;
    println!("card: {}", segment.card());
    println!("kernels: {}", segment.kernels());
    println!("system: {}", std::env::consts::OS);
    println!("rows  checked launches  output");
    for n in widths {
        // One short tile follows the full ones.
        let rows = (8 * n + n.min(5)).min(p.tokens.len());
        let before = guard::launches();
        let mut sha = Sha256::new();
        segment.reset()?;
        for (i, x) in input[..rows * stride].chunks(n * stride).enumerate() {
            lifetime::boundary()?;
            for v in Segment::pipeline(std::slice::from_mut(&mut segment), i * n, x)? {
                sha.update(v.to_le_bytes());
            }
        }
        let digest = format!("{:x}", sha.finalize());
        println!(
            "{n:>4}  {:>16}  {}",
            guard::launches() - before,
            &digest[..16]
        );
    }
    // The same kernels with only half of each buffer allowed must be caught.
    // The checks leave out the accesses that they refuse.
    segment.reset()?;
    guard::halve();
    let refused = Segment::pipeline(std::slice::from_mut(&mut segment), 0, &input[..stride]);
    if refused.is_ok() || guard::violation().is_none() {
        return Err("the checks missed a planted violation, so this run proves nothing".into());
    }
    println!("planted violation: found (the line above it is expected)");
    println!("result: every access stayed inside its buffer");
    Ok(())
}
