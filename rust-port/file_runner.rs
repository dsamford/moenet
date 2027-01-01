use moenet_reference::{
    gguf::Gguf,
    load::{self, Limits},
    rad::Rad,
    readout, Family, Result,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use stage::{Segment, Stage};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

include!("artifact.rs");
include!("file_plan.rs");

// Long plans must never materialize all residuals on the host. At the
// Flash context limit that would require 66 GiB just for the input rows.
enum Source {
    Residual(File),
    Embedding(moenet_reference::weights::Weight),
}
impl Source {
    fn tile(&mut self, ids: &[u32], streams: usize, stride: usize, x: &mut Vec<f32>) -> Result<()> {
        x.clear();
        let words = ids
            .len()
            .checked_mul(stride)
            .ok_or("input length overflow")?;
        x.try_reserve_exact(words)
            .map_err(|_| "cannot allocate input tile")?;
        match self {
            Self::Residual(file) => {
                let mut buf = [0; 16384];
                while x.len() < words {
                    let n = (words - x.len()).min(buf.len() / 4) * 4;
                    file.read_exact(&mut buf[..n])
                        .map_err(|_| "short residual stream")?;
                    x.extend(
                        buf[..n]
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                    );
                }
            }
            Self::Embedding(w) => {
                for &id in ids {
                    for v in w.row(0, id as usize)? {
                        x.extend(std::iter::repeat_n(v, streams))
                    }
                }
            }
        }
        if x.len() != words || !x.iter().all(|v| v.is_finite()) {
            return Err("invalid input tile".into());
        }
        Ok(())
    }
}

fn family(p: &Plan) -> Result<Family> {
    match p.family.as_str() {
        "nano" => Ok(Family::Nano),
        "flash" => Ok(Family::Flash),
        _ => Err("invalid family".into()),
    }
}

fn checkpoints(p: &Plan) -> Result<Vec<Gguf>> {
    open_shards(&p.shards)
}

/// `loaded` may still refuse a stage before the first batch.
fn run_loaded(
    p: &Plan,
    f: Family,
    files: &mut [Gguf],
    out: &Path,
    start: Instant,
    loaded: impl Fn(&Segment) -> Result<()>,
) -> Result<()> {
    let d = f.config();
    let stride = d.width * d.streams;
    let limits = Limits {
        capacity: p.capacity,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    for stage in &p.stages {
        eprintln!(
            "resident_estimate,{},{},{}",
            stage.first,
            stage.end,
            stage::preflight(stage, f, files, limits)?
        );
    }
    let mut source = if let Some(input) = &p.input {
        verify(&input.file, &input.sha256)?;
        let expected = p.tokens.len() as u64 * stride as u64 * 4;
        let file = File::open(&input.file).map_err(|_| "missing residual stream")?;
        if file.metadata().map_err(|_| "cannot stat residuals")?.len() != expected {
            return Err("wrong residual length".into());
        }
        Source::Residual(file)
    } else {
        let key = "token_embd.weight";
        load::global_bytes(files, key, [d.width, VOCAB, 1])?;
        Source::Embedding(load::global(files, key, 4 << 30)?)
    };
    // Keep the existing short-plan admission and replay behavior, dropping
    // the embedding or input descriptor before allocating device storage.
    let mut inputs = Vec::new();
    let mut stream = if p.tokens.len() <= 4096 {
        source.tile(&p.tokens, d.streams, stride, &mut inputs)?;
        drop(source);
        None
    } else {
        Some(source)
    };
    let head = if p.logits {
        for (name, k, n) in [
            ("output.weight", d.width, VOCAB),
            ("hc_head_read.weight", d.streams, 1),
            ("output_norm.weight", d.width, 1),
        ] {
            load::global_bytes(files, name, [k, n, 1])?;
        }
        Some((
            load::global(files, "output.weight", 4 << 30)?,
            load::global(files, "hc_head_read.weight", 1 << 20)?.floats()?,
            load::global(files, "output_norm.weight", 1 << 20)?.floats()?,
        ))
    } else {
        None
    };
    let mut segments = Vec::new();
    let mut pci = BTreeSet::new();
    let multi = p.stages.len() > 1 || p.stages.iter().any(|s| !s.helpers.is_empty());
    for stage in &p.stages {
        segments.push(Segment::new(stage, f, files, limits, multi, &mut pci)?);
    }
    // Resolve every directed edge before creating any result or advancing
    // a model cursor. Admission errors cannot silently change the route.
    Segment::connect(&mut segments)?;
    segments.iter().try_for_each(loaded)?;
    eprintln!("admission_and_load_ns,{}", start.elapsed().as_nanos());
    let mut file = File::create_new(out).map_err(|_| "expected a fresh output file")?;
    let mut expected = Vec::new();
    for pass in 0..2 {
        if pass > 0 {
            if let Some(Source::Residual(file)) = &mut stream {
                std::io::Seek::rewind(file).map_err(|_| "cannot rewind residual stream")?;
            }
            for s in &mut segments {
                s.reset()?
            }
        }
        let mut sha = Sha256::new();
        for (i, ids) in p.tokens.chunks(p.tile).enumerate() {
            lifetime::boundary()?;
            let pos = i * p.tile;
            let chunk = if let Some(source) = &mut stream {
                source.tile(ids, d.streams, stride, &mut inputs)?;
                inputs.as_slice()
            } else {
                &inputs[pos * stride..(pos + ids.len()) * stride]
            };
            let start = Instant::now();
            let x = Segment::pipeline(&mut segments, pos, chunk)?;
            let elapsed = start.elapsed();
            if pass == 1 {
                // Rewind and replay the last <=7 positions in each tile.
                let rows = chunk.len() / stride;
                let skip = rows.saturating_sub(7);
                for s in &mut segments {
                    s.rollback(pos + skip)?
                }
                let y = Segment::pipeline(&mut segments, pos + skip, &chunk[skip * stride..])?;
                if y.len() != x.len() - skip * stride
                    || y.iter()
                        .zip(&x[skip * stride..])
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("rollback changed residual bits at {}", pos + skip));
                }
            }
            // Keep CPU head scratch bounded even when the GPU processed a
            // whole prompt. A 4096 x 262144 logit array alone is 4 GiB.
            // Hash and serialize in row order across the original GPU tile.
            let mut tile_digest = Sha256::new();
            for part in x.chunks(16 * stride) {
                let logits;
                let result = if let Some((output, read, norm)) = &head {
                    logits = output.linear(&readout(part, read, norm, d.rms_eps)?, 0, false)?;
                    logits.as_slice()
                } else {
                    part
                };
                if !result.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite output".into());
                }
                let bytes: Vec<_> = result.iter().copied().flat_map(f32::to_le_bytes).collect();
                sha.update(&bytes);
                tile_digest.update(&bytes);
                if pass == 0 {
                    file.write_all(&bytes).map_err(|_| "output write failed")?;
                }
            }
            let digest = tile_digest.finalize();
            if pass == 0 {
                expected.push(digest);
            } else if expected[i] != digest {
                return Err(format!("reset changed output at {pos}"));
            }
            eprintln!("segment_ns,{pass},{pos},{}", elapsed.as_nanos());
            if let Some(last) = segments.last_mut() {
                last.recycle(x);
            }
        }
        eprintln!("pass_sha256,{pass},{:x}", sha.finalize());
    }
    #[cfg(feature = "qualification")]
    let overlap = std::env::var("MOENET_LOCAL_OVERLAP").unwrap_or_default();
    #[cfg(feature = "qualification")]
    if overlap == "1" || overlap == "2" {
        if stream.is_some() || head.is_some() {
            return Err("overlap check needs residual output and at most 4096 rows".into());
        }
        for s in &mut segments {
            s.reset()?
        }
        let mut tiles = inputs.chunks(p.tile * stride).enumerate();
        let mut checked = 0;
        let start = Instant::now();
        let next = |_| Ok(tiles.next().map(|(i, x)| (i * p.tile, x.to_vec())));
        let done = |_: &mut Segment, pos: usize, rows: Vec<f32>| {
                let mut sha = Sha256::new();
                for v in &rows {
                    sha.update(v.to_le_bytes());
                }
                if pos != checked * p.tile || sha.finalize() != expected[checked] {
                    return Err(format!("overlap changed output at {pos}"));
                }
                checked += 1;
                Ok(rows)
        };
        if overlap == "2" && Segment::has_boxes(&segments) {
            let still = std::env::var_os("MOENET_TEST_STILL").is_some();
            Segment::overlap_ahead(&mut segments, still, next, done)?;
        } else {
            Segment::overlap(&mut segments, next, done)?;
        }
        if checked != expected.len() {
            return Err("overlap lost a tile".into());
        }
        eprintln!("verified_overlap,{checked},{}", start.elapsed().as_nanos());
    }
    lifetime::boundary()?;
    for s in &segments {
        s.audit()?
    }
    file.flush().map_err(|_| "flush failed")?;
    eprintln!(
        "verified_replay,{},{}",
        p.tokens.len(),
        if p.logits {
            "cpu_head"
        } else {
            "gpu_residuals"
        }
    );
    Ok(())
}
