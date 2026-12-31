//! Qualify the same two expert projections used by the segment graph.
//! Inputs and unweighted f32 products are pinned by tests/native/vectors.json.
//! The reference engine is not loaded or called by this executable.
use super::{layout, lifetime, DType, Engine, Family, Gpu, Limits, Result, Shape};
use moenet_reference::weights::row_bytes;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    time::Instant,
};

const USAGE: &str =
    "check BACKEND FAMILY direct|matrix|auto ROWS USED EXPERTS REPEATS INPUT NEW_OUTPUT ORDINAL DTYPE [BATCH_ROWS]";
const SLOTS: usize = 10;

#[derive(Deserialize)]
struct Controls {
    source: String,
    vectors: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    family: String,
    dtype: String,
    rows: usize,
    used: usize,
    experts: usize,
    fixture: String,
    result: String,
}

fn controls() -> Result<Controls> {
    serde_json::from_str(include_str!("../../tests/native/vectors.json"))
        .map_err(|e| format!("invalid pinned operator controls: {e}"))
}

fn number(s: &str, lo: usize, hi: usize) -> Result<usize> {
    s.parse()
        .ok()
        .filter(|n| (lo..=hi).contains(n) && s.bytes().all(|v| v.is_ascii_digit()))
        .ok_or_else(|| USAGE.into())
}

fn io<T>(result: std::io::Result<T>) -> Result<T> {
    result.map_err(|e| format!("operator I/O failed ({})", e.kind()))
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// Read the exact bytes that will be uploaded. A changed fixture, even with the
// right dimensions, must fail before opening a device or creating an output.
fn read_fixture(path: &str, len: usize, expected: &str) -> Result<Vec<u8>> {
    let mut f = io(File::open(path))?;
    if io(f.metadata())?.len() != len as u64 {
        return Err("wrong fixture length".into());
    }
    let mut data = vec![0; len];
    for chunk in data.chunks_mut(16 << 20) {
        lifetime::boundary()?;
        io(f.read_exact(chunk))?;
    }
    if io(f.read(&mut [0]))? != 0 || digest(&data) != expected {
        return Err("fixture differs from the pinned input".into());
    }
    Ok(data)
}

// Production uses ten slots per row. The controls also exercise one or
// eight. Out-of-bank expert IDs never reach the weight or output loads.
fn padded_ids(ids: &[u8], c: &Case) -> Result<Vec<u8>> {
    if ids.len() != c.rows * c.used * 4 {
        return Err("wrong expert count".into());
    }
    let mut dst = vec![0xff; c.rows * SLOTS * 4];
    for (row, list) in ids.chunks_exact(c.used * 4).enumerate() {
        let mut seen = [false; 512];
        for id in list.chunks_exact(4) {
            let e = u32::from_le_bytes(id.try_into().unwrap()) as usize;
            if e >= c.experts || std::mem::replace(&mut seen[e], true) {
                return Err("invalid or duplicate expert".into());
            }
        }
        let off = row * SLOTS * 4;
        dst[off..off + list.len()].copy_from_slice(list);
    }
    Ok(dst)
}

fn products(padded: &[u8], c: &Case, latent: usize) -> Result<Vec<u8>> {
    if padded.len() != c.rows * SLOTS * latent * 4 {
        return Err("wrong expert output length".into());
    }
    let width = c.used * latent * 4;
    let mut out = Vec::with_capacity(c.rows * width);
    for row in padded.chunks_exact(SLOTS * latent * 4) {
        if row[width..].iter().any(|&x| x != 0) {
            return Err("padding received an expert product".into());
        }
        out.extend_from_slice(&row[..width]);
    }
    if !out
        .chunks_exact(4)
        .all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite())
    {
        return Err("nonfinite expert output".into());
    }
    Ok(out)
}

pub(crate) fn run(backend: &str, args: &[String]) -> Result<()> {
    let [family, path, rows, used, experts, repeats, input, output, ordinal, dtype, rest @ ..] =
        args
    else {
        return Err(USAGE.into());
    };
    let rows = number(rows, 1, 16)?;
    let batch_rows = match rest {
        [] => rows,
        [width] => number(width, rows, 4096)?,
        _ => return Err(USAGE.into()),
    };
    if !batch_rows.is_multiple_of(rows) {
        return Err("batch must contain whole pinned inputs".into());
    }
    let copies = batch_rows / rows;
    let used = number(used, 1, SLOTS)?;
    let experts = number(experts, used, 512)?;
    let repeats = number(repeats, 1, 1000)?;
    let ordinal = number(ordinal, 0, 65535)?;
    if !matches!(path.as_str(), "direct" | "matrix" | "auto") {
        return Err(USAGE.into());
    }
    let model = match family.as_str() {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err(USAGE.into()),
    };
    let ty = match dtype.as_str() {
        "mxfp4" => DType::MxFp4,
        "q8_0" => DType::Q8_0,
        "f16" => DType::F16,
        _ => return Err(USAGE.into()),
    };
    let kind = super::dtype(ty)?;
    let controls = controls()?;
    let c = controls
        .vectors
        .iter()
        .find(|c| {
            c.family == *family
                && c.dtype == *dtype
                && (c.rows, c.used, c.experts) == (rows, used, experts)
        })
        .ok_or("no pinned operator control for this shape")?;
    let d = model.config();
    let (l, h) = (d.latent, d.expert_width);
    let weights = 2 * row_bytes(ty, l)? * h * experts;
    let len = weights + 4 * rows * (l + used);
    let data = read_fixture(input, len, &c.fixture)?;
    let (pairs, tail) = data.split_at(weights);
    let (x, ids) = tail.split_at(rows * l * 4);
    let ids = padded_ids(ids, c)?.repeat(copies);
    let x = x.repeat(copies);
    let plan = layout(
        0..0,
        model,
        Limits {
            capacity: 4096,
            max_rows: batch_rows,
            max_rollback: 0,
            max_bytes: weights as u64,
        },
    )?;
    let bytes = plan.words as usize * 4;
    lifetime::boundary()?;
    let start = Instant::now();
    let mut gpu = Gpu::open(backend, ordinal)?;
    let matrix = gpu.select_path(path)?;
    if gpu
        .free_bytes()
        .is_some_and(|free| free.saturating_sub(2 << 30) < (weights + bytes + 4) as u64)
    {
        return Err("insufficient GPU memory headroom for operator check".into());
    }
    let arena = gpu.alloc(bytes)?;
    let dummy = gpu.alloc(4)?;
    let s = plan.s;
    let mut ctx = Engine {
        gpu,
        arena,
        dummy,
        s,
        matrix,
        ggml: false,
        dispatches: 0,
    };
    // The fixture interleaves equally sized up and down records. The
    // production subset uploader gathers even and odd records directly
    // into resident banks without an extra host copy or a second loader.
    let mut upload = |name, k, n, parity| {
        let shape = Shape {
            name,
            k,
            n,
            m: 2 * experts,
            linear: true,
        };
        let subset: Vec<_> = (parity..shape.m).step_by(2).collect();
        ctx.upload(&shape, kind, pairs, Some(&subset))
    };
    let up = upload("ffn_up_exps.weight", l, h, 0)?;
    let down = upload("ffn_down_exps.weight", h, l, 1)?;
    ctx.gpu.finish()?;
    let load_ns = start.elapsed().as_nanos();

    // Mirror the oracle's timed region: transfer latent rows and IDs, run
    // both projections, then download all products and synchronize. Compaction,
    // hashing and the byte-for-byte warm replay check are outside the timer.
    let mut padded = vec![0; batch_rows * SLOTS * l * 4];
    let mut timings = Vec::with_capacity(repeats + 1);
    let mut first = Vec::new();
    let mut hash = String::new();
    for batch in 0..=repeats {
        lifetime::boundary()?;
        let begin = Instant::now();
        ctx.gpu.write(arena, s.latent as usize * 4, &x)?;
        ctx.gpu.write(arena, s.ids as usize * 4, &ids)?;
        ctx.experts(&up, &down, batch_rows as u32)?;
        ctx.gpu.read(arena, s.products as usize * 4, &mut padded)?;
        ctx.gpu.finish()?;
        timings.push(begin.elapsed().as_nanos());
        // A wide batch replays entire signed-off fixture rows. Every
        // product and every padding byte must match the first copy.
        let mut parts = padded.chunks_exact(rows * SLOTS * l * 4);
        let control = parts.next().ok_or("missing operator batch")?;
        if parts.any(|part| part != control) {
            return Err("wide expert batch changed product bits".into());
        }
        let out = products(control, c, l)?;
        if batch == 0 {
            first = out;
            hash = digest(&first);
            if hash != c.result {
                break;
            }
        } else if out != first {
            return Err(format!("warm replay {batch} differs from first run"));
        }
    }
    let kernel = if kind == 1 {
        "float_project"
    } else if matrix {
        "matrix_project"
    } else {
        "quant_project"
    };
    eprintln!(
        "rust_operator,{}",
        serde_json::json!({
            "backend":backend, "device":ordinal, "product":ctx.gpu.name(), "pci":ctx.gpu.pci(),
            "architecture":ctx.gpu.architecture(),"cuda_tiles":ctx.gpu.tile_counts(),
            "batch_rows":batch_rows,"copies":copies,
            "selected":if matrix {"matrix"}else{"direct"},
            "path":path, "kernel":kernel, "dispatches":ctx.dispatches, "repeats":timings.len()-1,
            "matrix":if kernel=="matrix_project" {ctx.gpu.matrix_info()}else{None},
            "family":family, "dtype":dtype, "rows":rows, "used":used, "experts":experts, "slots":SLOTS,
            "source":controls.source, "fixture":c.fixture, "result":hash, "expected":c.result,
            "exact":hash == c.result
        })
    );
    // Keep mismatching products for diagnosis. Never overwrite a prior run.
    let mut file = io(File::create_new(output))?;
    io(file.write_all(&first))?;
    io(file.flush())?;
    if hash != c.result {
        return Err("operator result differs from the pinned fork".into());
    }
    println!("load_ns,{load_ns}\nfirst_ns,{}", timings[0]);
    for (i, ns) in timings[1..].iter().enumerate() {
        println!("warm_ns,{i},{ns}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_fixture_or_length_cannot_pass() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/native/vectors.json");
        let bytes = include_bytes!("../../tests/native/vectors.json");
        let hash = digest(bytes);
        assert_eq!(
            read_fixture(path, bytes.len(), &hash).unwrap(),
            bytes.as_slice()
        );
        assert!(read_fixture(path, bytes.len(), &digest(&bytes[1..])).is_err());
        assert!(read_fixture(path, bytes.len() - 1, &hash).is_err());
        assert!(read_fixture(path, bytes.len() + 1, &hash).is_err());
    }

    #[test]
    fn pinned_slots_round_trip_in_route_order() {
        let cases = controls().unwrap().vectors;
        assert_eq!(cases.len(), 18);
        for c in cases {
            let ids: Vec<_> = (0..c.rows)
                .flat_map(|r| {
                    (0..c.used).flat_map(move |j| (((r + j) % c.experts) as u32).to_le_bytes())
                })
                .collect();
            let mut padded = padded_ids(&ids, &c).unwrap();
            for row in padded.chunks_exact_mut(SLOTS * 4) {
                assert!(row[c.used * 4..].iter().all(|&x| x == 0xff));
                row[c.used * 4..].fill(0);
            }
            assert_eq!(products(&padded, &c, 1).unwrap(), ids);
            assert!(padded_ids(&ids[4..], &c).is_err());
        }
    }

    #[test]
    fn rejects_bad_ids_and_products() {
        let c = controls()
            .unwrap()
            .vectors
            .into_iter()
            .find(|c| c.used == 8)
            .unwrap();
        let mut ids = vec![0; c.used * c.rows * 4];
        assert!(padded_ids(&ids, &c).is_err());
        ids[..4].fill(0xff);
        assert!(padded_ids(&ids, &c).is_err());
        let mut output = vec![0; c.rows * SLOTS * 4];
        assert!(products(&output[1..], &c, 1).is_err());
        output[c.used * 4] = 1;
        assert!(products(&output, &c, 1).is_err());
        output[c.used * 4] = 0;
        output[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(products(&output, &c, 1).is_err());
    }
}
