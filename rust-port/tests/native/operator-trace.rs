//! Diagnostic for the pinned expert operator only. Never inspect model
//! buffers. A trace contains one compact copy in fixture order, no padding.
use super::super::Matrix;
use super::{io, lifetime, products, Case, Engine, File, Result, Write, SLOTS};
use sha2::{Digest, Sha256};

fn download(ctx: &mut Engine, offset: u32, len: usize) -> Result<Vec<u8>> {
    lifetime::boundary()?;
    let mut bytes = vec![0; len];
    ctx.gpu.read(ctx.arena, offset as usize * 4, &mut bytes)?;
    ctx.gpu.finish()?;
    Ok(bytes)
}

fn jobs(ctx: &mut Engine, c: &Case, offset: u32, stride: usize) -> Result<Vec<u8>> {
    let mut bytes = download(ctx, offset, c.rows * SLOTS * stride)?;
    let used = c.used * stride;
    for row in 0..c.rows {
        let start = row * SLOTS * stride;
        bytes.copy_within(start..start + used, row * used);
    }
    bytes.truncate(c.rows * used);
    Ok(bytes)
}

pub(super) fn capture(
    ctx: &mut Engine,
    up: &Matrix,
    down: &Matrix,
    c: &Case,
    first: &[u8],
    backend: &str,
    output: &str,
) -> Result<()> {
    let (s, rows) = (ctx.s, c.rows as u32);
    let (latent, hidden) = (up.k as usize, up.n as usize);
    let coded = matches!(up.kind, 8 | 39);
    // Observe the final timed invocation, before any scratch can be reused.
    let activated = jobs(ctx, c, s.hidden, hidden * 4)?;
    let mut down_pack = Vec::new();
    if coded {
        down_pack.push(jobs(ctx, c, s.scales, hidden / 32 * 4)?);
        down_pack.push(jobs(ctx, c, s.codes, hidden)?);
    }

    // The fused projection has no pre-activation buffer. Replay that same
    // kernel with its activation flag disabled, then require an unmodified
    // replay to reproduce the actual activation, pack and result bytes.
    ctx.group(rows)?;
    ctx.project(up, s.latent, s.hidden, up.n, rows, 1, false)?;
    let mut stages = Vec::new();
    if coded {
        stages.push(download(ctx, s.scales, c.rows * latent / 32 * 4)?);
        stages.push(download(ctx, s.codes, c.rows * latent)?);
    }
    stages.push(jobs(ctx, c, s.hidden, hidden * 4)?);
    ctx.experts(up, down, rows)?;
    let padded = download(ctx, s.products, c.rows * SLOTS * latent * 4)?;
    if products(&padded, c, latent)? != first
        || jobs(ctx, c, s.hidden, hidden * 4)? != activated
        || (coded
            && (jobs(ctx, c, s.scales, hidden / 32 * 4)? != down_pack[0]
                || jobs(ctx, c, s.codes, hidden)? != down_pack[1]))
    {
        return Err("operator trace replay differs from timed execution".into());
    }
    stages.push(activated);
    stages.extend(down_pack);

    // Line of metadata, raw little-endian arrays, then a SHA-256 covering
    // both. The offline reader derives every length from pinned geometry.
    let header = serde_json::json!({
        "format":"moenet-operator-v1", "fixture":c.fixture, "backend":backend,
        "architecture":ctx.gpu.architecture(),
        "path":if ctx.matrix && coded {"matrix"} else {"direct"}
    });
    let mut f = io(File::create_new(format!("{output}.trace")))?;
    let mut hash = Sha256::new();
    let mut append = |b: &[u8]| {
        hash.update(b);
        io(f.write_all(b))
    };
    append(format!("{header}\n").as_bytes())?;
    for stage in stages {
        append(&stage)?;
    }
    append(first)?;
    io(f.write_all(&hash.finalize()))?;
    io(f.flush())
}
