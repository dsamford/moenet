//! Opt-in comparison only. The shipping worker contains no oracle ABI.
//! Double-buffer one complete block on the same card, then release it.
#[path = "../native-worker/src/abi.rs"]
mod abi;
#[path = "../native-worker/src/device.rs"]
#[allow(dead_code)]
mod device;
#[path = "../native-worker/src/lifetime.rs"]
mod lifetime;
#[path = "../native-worker/src/observe.rs"]
mod observe;
#[path = "../native-worker/src/stage.rs"]
mod oracle;
#[path = "../native-worker/src/pool.rs"]
mod pool;
use oracle::TensorRef;
#[path = "src/arena_map.rs"]
mod arena_map;
#[cfg(feature = "cuda")]
#[allow(dead_code)]
#[path = "src/cuda.rs"]
mod cuda;
#[path = "../device_bounds.rs"]
#[allow(clippy::manual_is_multiple_of, dead_code)]
mod device_bounds;
#[path = "src/driver.rs"]
mod driver;
#[allow(dead_code)]
#[path = "src/host_room.rs"]
mod host_room;
#[path = "src/private.rs"]
#[allow(dead_code)]
mod private;
#[path = "src/stage.rs"]
#[allow(dead_code)]
mod stage;
use moenet_reference::{
    gguf::Gguf,
    load::{self, Limits},
    rad::Rad,
    readout,
    tokenizer::Tokenizer,
    Family, Ffn, MixerKind, Result, Target,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};
#[path = "../matrix_bounds.rs"]
mod matrix_bounds;
use serde::Deserialize;
use serde_json::json;
include!("../artifact.rs");
include!("../checking.rs");
use stage::Stage;
include!("../file_plan.rs");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    family: String,
    shards: Vec<Artifact>,
    reference: serde_json::Value,
    path: String,
    prompt: String,
    repeats: usize,
    #[serde(default = "legacy_tile")]
    tile: usize,
    #[serde(default)]
    fusion_sweep: bool,
    #[serde(default)]
    reverse_load: bool,
}
fn legacy_tile() -> usize {
    16
}
fn exact(a: &[f32], b: &[f32], what: &str) -> Result<()> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{what} length mismatch"));
    }
    if let Some((i, (&x, &y))) = a
        .iter()
        .zip(b)
        .enumerate()
        .find(|(_, (&x, &y))| !x.is_finite() || x.to_bits() != y.to_bits())
    {
        return Err(format!(
            "{what} mismatch at {i}, {:08x} vs {:08x}",
            x.to_bits(),
            y.to_bits()
        ));
    }
    Ok(())
}
fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

trait Lane {
    fn rewind(&mut self, pos: usize) -> Result<()>;
    fn step(&mut self, pos: usize, x: &[f32]) -> Result<Vec<f32>>;
    fn dispatch_count(&self) -> u64;
}
macro_rules! lane {
    ($s:ty, $counter:expr) => {
        impl Lane for $s {
            fn dispatch_count(&self) -> u64 {
                ($counter)(self)
            }
            fn rewind(&mut self, pos: usize) -> Result<()> {
                self.rollback(pos)
            }
            fn step(&mut self, pos: usize, x: &[f32]) -> Result<Vec<f32>> {
                self.decode(pos, x)
            }
        }
    };
}
lane!(stage::Segment, stage::Segment::dispatch_count);
// The untouched oracle ABI has no launch counter. Only publish Rust counts.
lane!(oracle::Segment, |_| 0);

struct Pass {
    output: Vec<f32>,
    ns: u128,
    dispatches: u64,
    replay_dispatches: u64,
}

fn pass(lane: &mut dyn Lane, x: &[f32], stride: usize, tile: usize, replay: bool) -> Result<Pass> {
    let mut output = Vec::with_capacity(x.len());
    let mut ns = 0;
    let mut dispatches = 0;
    let mut replay_dispatches = 0;
    for (i, input) in x.chunks(tile * stride).enumerate() {
        let pos = i * tile;
        let before = lane.dispatch_count();
        let t = Instant::now();
        let values = lane.step(pos, input)?;
        ns += t.elapsed().as_nanos();
        let after = lane.dispatch_count();
        dispatches += after - before;
        if replay {
            let skip = (input.len() / stride).saturating_sub(7);
            lane.rewind(pos + skip)?;
            let tail = lane.step(pos + skip, &input[skip * stride..])?;
            exact(&tail, &values[skip * stride..], "rollback")?;
            replay_dispatches += lane.dispatch_count() - after;
        }
        output.extend(values);
    }
    Ok(Pass {
        output,
        ns,
        dispatches,
        replay_dispatches,
    })
}
// Keep one copy of each engine's weights. Rotate the order to expose
// clock and queue bias. The primary pass remains independently replayed.
// Timing includes a blocking residual exchange per step, not model load.
fn sweep(
    rust: &mut stage::Segment,
    native: &mut oracle::Segment,
    x: &[f32],
    expected: &[f32],
    stride: usize,
    id: usize,
) -> Result<Vec<serde_json::Value>> {
    let mut traces = vec![];
    for tile in [1, 4, 8, 16] {
        let mut clock = vec![];
        let mut launches = vec![];
        for round in 0usize..=6 {
            let mut ns = [0u128; 3];
            let mut counts = [0u64; 2];
            for arm in 0..3 {
                // Six warm rounds cover each of the six permutations.
                let rotation = (id + round.saturating_sub(1) / 2) % 3;
                let engine = (rotation + if round % 2 == 0 { 2 - arm } else { arm }) % 3;
                let pass = if engine == 2 {
                    native.reset()?;
                    pass(native, x, stride, tile, false)?
                } else {
                    rust.audit_fusion(engine == 0)?;
                    pass(rust, x, stride, tile, false)?
                };
                exact(
                    &pass.output,
                    expected,
                    &format!("block {id} tile {tile} arm {engine} round {round}"),
                )?;
                ns[engine] = pass.ns;
                if engine < 2 {
                    counts[engine] = pass.dispatches;
                }
            }
            clock.push(ns);
            launches.push(counts);
        }
        traces.push(json!({"tile":tile,"ns":clock,"dispatches":launches}));
    }
    Ok(traces)
}

fn stages(id: usize, case: &Case) -> Result<(stage::Stage, oracle::Stage)> {
    let c = &case.reference;
    let backend = if c["backend"] == "sycl" {
        json!("intel")
    } else {
        c["backend"].clone()
    };
    let rust = serde_json::from_value(json!({"first":id,"end":id+1,"device":{
        "backend":backend,"path":case.path,"index":c["index"],"product":c["product"],
        "pci":c["pci"],"budget_mib":c["budget_mib"]
    }}))
    .map_err(|e| e.to_string())?;
    let native = serde_json::from_value(json!({"first":id,"end":id+1,"device":c}))
        .map_err(|e| e.to_string())?;
    Ok((rust, native))
}
fn run(case: Case, out: &Path) -> Result<()> {
    let family = match case.family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("expected nano or flash".into()),
    };
    if case.shards.len() != if family == Family::Nano { 1 } else { 3 }
        || !(2..=20).contains(&case.repeats)
        || !matches!(case.tile, 1 | 4 | 8 | 16)
        || !case.repeats.is_multiple_of(2)
        || !matches!(case.path.as_str(), "direct" | "matrix" | "auto")
        || case.prompt.is_empty()
    {
        return Err(
            "supply a complete model, nonempty prompt, GPU path, tile 1/4/8/16 and even repeat count 2..20".into(),
        );
    }
    let start = Instant::now();
    let mut output = File::create_new(out).map_err(|_| "expected a new logits file")?;
    let mut files = vec![];
    for (i, artifact) in case.shards.iter().enumerate() {
        files.extend(open_shards(std::slice::from_ref(artifact))?);
        println!(
            "{}",
            json!({"verified_shard":i,"sha256":artifact.sha256,"elapsed_ms":start.elapsed().as_millis()})
        );
    }
    let d = family.config();
    let stride = d.width * d.streams;
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let resident = Target::bytes(family, &files, limits)?;
    let tokenizer = Tokenizer::open(&case.shards[0].file)?;
    let ids = tokenizer.prompt(&case.prompt)?;
    if ids.is_empty() || ids.len() > 4096 {
        return Err("invalid token count".into());
    }
    let mut x = Vec::with_capacity(ids.len() * stride);
    {
        let emb = load::global(&mut files, "token_embd.weight", 4 << 30)?;
        for id in &ids {
            for v in emb.row(0, *id as usize)? {
                x.extend(std::iter::repeat_n(v, d.streams));
            }
        }
    }
    let mut y = x.clone();
    let plans = (0..family.blocks())
        .map(|id| stages(id, &case))
        .collect::<Result<Vec<_>>>()?;
    for (a, b) in &plans {
        stage::preflight(a, family, &files, limits)?;
        oracle::preflight(b, family, &files, limits)?;
    }
    println!(
        "{}",
        json!({"family":case.family,"path":case.path,"blocks":plans.len(),"model_bytes":resident,"tokens":ids,"width":stride,"tile":case.tile,"preflight_ms":start.elapsed().as_millis()})
    );
    for (id, (a, b)) in plans.iter().enumerate() {
        lifetime::boundary()?;
        eprintln!("loading_block,{id}");
        let load_rust =
            |f: &mut [Gguf]| stage::Segment::new(a, family, f, limits, false, &mut BTreeSet::new());
        let load_native = |f: &mut [Gguf]| {
            oracle::Segment::new(b, family, f, limits, false, &mut BTreeSet::new())
        };
        let t = Instant::now();
        // Complementary runs reverse only first touch. The timing columns
        // remain [Rust, fork] and decode order stays fixed across both runs.
        let rust_first = id % 2 == usize::from(case.reverse_load);
        let (mut rust, mut native, load_ns, first_loader) = if rust_first {
            let r = load_rust(&mut files)?;
            let first = t.elapsed().as_nanos();
            let n = load_native(&mut files)?;
            (r, n, [first, t.elapsed().as_nanos() - first], "rust")
        } else {
            let n = load_native(&mut files)?;
            let first = t.elapsed().as_nanos();
            let r = load_rust(&mut files)?;
            (r, n, [t.elapsed().as_nanos() - first, first], "fork")
        };
        let mut timings = vec![];
        let setup_dispatches = rust.dispatch_count();
        let mut decode_dispatches = vec![];
        let mut replay_dispatches = 0;
        let mut saved: Option<(Vec<f32>, Vec<f32>)> = None;
        for round in 0..=case.repeats {
            if round > 0 {
                rust.reset()?;
                native.reset()?;
            }
            let replay = round == case.repeats;
            let first = (id + round) % 2 == 0;
            let (r, n) = if first {
                (
                    pass(&mut rust, &x, stride, case.tile, replay)?,
                    pass(&mut native, &y, stride, case.tile, replay)?,
                )
            } else {
                let b = pass(&mut native, &y, stride, case.tile, replay)?;
                (pass(&mut rust, &x, stride, case.tile, replay)?, b)
            };
            timings.push([r.ns, n.ns]);
            decode_dispatches.push(r.dispatches);
            replay_dispatches += r.replay_dispatches;
            let (rx, ny) = (r.output, n.output);
            exact(&rx, &ny, &format!("block {id} round {round}"))?;
            if let Some((expected, _)) = &saved {
                exact(&rx, expected, "reset")?;
            } else {
                saved = Some((rx, ny));
            }
        }
        let next = saved.ok_or("empty validation")?;
        let sweep_data = if case.fusion_sweep {
            // saved is the already compared primary output. Every arm
            // below also has to match it, including across tile widths.
            sweep(&mut rust, &mut native, &x, &next.0, stride, id)?
        } else {
            Vec::new()
        };
        (x, y) = next;
        rust.audit()?;
        native.audit()?;
        // Both engines have finished this pair. Windows otherwise lets
        // mapped GGUF pages grow to almost the entire physical working set
        // on Flash. Never invalidate a view while either uploader is live.
        drop((rust, native));
        #[cfg(all(windows, target_pointer_width = "64"))]
        for file in &mut files {
            file.renew_mapping()?;
        }
        let block = family.block(id)?;
        let class = match (block.ffn, block.mixer) {
            (Ffn::None, _) => "no_ffn",
            (Ffn::Dense, _) => "dense",
            (Ffn::Routed, MixerKind::Attention) => "routed_attention",
            (Ffn::Routed, MixerKind::Recurrent) => "routed_recurrent",
        };
        println!(
            "{}",
            json!({"block":id,"class":class,"values":x.len(),"digest":format!("{:x}",Sha256::digest(bytes(&x))),"load_ns":load_ns,"first_loader":first_loader,"decode_ns":timings,
                "fusion_sweep":sweep_data,"setup_dispatches":setup_dispatches,"decode_dispatches":decode_dispatches,"replay_dispatches":replay_dispatches})
        );
    }
    let read = load::global(&mut files, "hc_head_read.weight", 1 << 20)?.floats()?;
    let norm = load::global(&mut files, "output_norm.weight", 1 << 20)?.floats()?;
    let head = load::global(&mut files, "output.weight", 4 << 30)?;
    let mut digest = Sha256::new();
    let mut hits = 0;
    let mut nll = 0.;
    let mut next = vec![];
    for (i, (r, n)) in x
        .chunks_exact(stride)
        .zip(y.chunks_exact(stride))
        .enumerate()
    {
        let project = |v: &[f32]| head.linear(&readout(v, &read, &norm, d.rms_eps)?, 0, false);
        let v = project(r)?;
        exact(&v, &project(n)?, "logits")?;
        if v.len() != 262144 {
            return Err("wrong vocabulary size".into());
        }
        let best = (0..v.len())
            .reduce(|a, b| if v[b] > v[a] { b } else { a })
            .unwrap();
        next.push(best as u32);
        if let Some(&label) = ids.get(i + 1) {
            hits += usize::from(label as usize == best);
            let peak = f64::from(v[best]);
            nll += peak - f64::from(v[label as usize])
                + v.iter()
                    .map(|&z| (f64::from(z) - peak).exp())
                    .sum::<f64>()
                    .ln();
        }
        let data = bytes(&v);
        output.write_all(&data).map_err(|_| "logits write failed")?;
        digest.update(&data);
    }
    output.flush().map_err(|_| "flush failed")?;
    println!(
        "{}",
        json!({"verified_blocks":family.blocks(),"residual_values":stride*ids.len()*family.blocks(),"logits":ids.len()*262144,
        "logits_sha256":format!("{:x}",digest.finalize()),"predicted_ids":next,"correct":hits,"targets":ids.len()-1,"nll":nll,"elapsed_ms":start.elapsed().as_millis()})
    );
    Ok(())
}
fn main() -> Result<()> {
    lifetime::start()?;
    #[cfg(feature = "hip")]
    {
        moenet_accelerator::set_hip_cancel_check(lifetime::cancelled);
        moenet_accelerator::enable_hip_worker_watchdog();
    }
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [plan, path] = args.as_slice() else {
        return Err("expected CASE.json NEW_LOGITS.f32".into());
    };
    let src = File::open(plan).map_err(|_| "cannot open case")?;
    let case = serde_json::from_reader(src.take(1 << 20)).map_err(|e| e.to_string())?;
    run(case, Path::new(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_and_rollback_launches_exclude_setup_and_keep_the_short_tail() -> Result<()> {
        struct Trace(usize, u64);
        impl Lane for Trace {
            fn dispatch_count(&self) -> u64 {
                self.1
            }
            fn rewind(&mut self, pos: usize) -> Result<()> {
                assert!((1..=7).contains(&(self.0 - pos)));
                self.0 = pos;
                Ok(())
            }
            fn step(&mut self, pos: usize, x: &[f32]) -> Result<Vec<f32>> {
                assert_eq!(pos, self.0);
                self.0 += x.len() / 2;
                self.1 += 3;
                Ok(x.to_vec())
            }
        }
        let data = (0..66).map(|n| n as f32).collect::<Vec<_>>();
        for tile in [1, 4, 8, 16] {
            for replay in [false, true] {
                let mut lane = Trace(0, 17);
                let p = pass(&mut lane, &data, 2, tile, replay)?;
                assert_eq!(lane.0, 33);
                assert_eq!(p.output, data);
                assert_eq!(p.dispatches, 3 * 33u64.div_ceil(tile as u64));
                assert_eq!(p.replay_dispatches, if replay { p.dispatches } else { 0 });
                assert_eq!(lane.1, 17 + p.dispatches + p.replay_dispatches);
            }
        }
        Ok(())
    }
}
