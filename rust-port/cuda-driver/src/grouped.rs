//! Device layout for a packed, per-expert batch. The caller supplies job
//! order, never device addresses. Validate every indirect read and write.
use super::*;

const _: () = assert!(GROUP_RECORD == 80);

/// Jobs refer to original (latent row, output slot) pairs. Up to eight
/// jobs share a single resident weight pair.
pub struct Group<'a> {
    pub buffer: &'a Buffer,
    pub up: usize,
    pub down: usize,
    pub jobs: &'a [(usize, usize)],
}

impl Buffer {
    /// Convert a raw matrix into warp tiles in an equally sized allocation.
    /// Only initialized rows become visible after the retile completes.
    pub fn retile(
        &mut self,
        offset: usize,
        raw: &[u8],
        format: Format,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let retile = self.ctx.grouped()?.retile;
        let mx = extent(1, k, n, k, k / 32)?;
        let expected = match format {
            Format::MxFp4 => mx,
            Format::Q8 => 2 * mx,
            Format::F16 => return Err("unexpected floating weight tile".into()),
        };
        let end = offset
            .checked_add(expected)
            .filter(|&end| end <= self.bytes)
            .ok_or("invalid CUDA tile offset")?;
        if raw.len() != expected || !offset.is_multiple_of(16) || expected > Device::SCRATCH_BYTES {
            return Err("invalid CUDA tile extent".into());
        }
        let result = self.ctx.run(|api| {
            let mut src = self.ctx.scratch;
            let mut dst = self.ptr + offset as u64;
            let (mut cols, mut rows, mut kind) = (k as u32, n as u32, format as u32);
            let mut args = [
                param(&mut src),
                param(&mut dst),
                param(&mut cols),
                param(&mut rows),
                param(&mut kind),
            ];
            // SAFETY: source scratch is private and distinct from the target.
            // extent checked the two exact matrix geometries. Each warp
            // writes one 16 x 32 tile, including its unique scale entries.
            unsafe {
                api.check(
                    "stage matrix",
                    (api.upload)(src, raw.as_ptr().cast(), expected),
                )?;
                api.check(
                    "retile",
                    (api.launch)(
                        retile,
                        cols * rows / 2048,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ),
                )?;
                api.check("synchronize retile", (api.sync)())
            }
        });
        self.initialized
            .complete(result, offset..end, Layout::Tiled(format, k, n))
    }
}

// Layout: u64 device pointer, u32 count, u32 zero, eight source rows,
// eight destination rows. Pad unused lanes with the first valid row so a
// short group can participate in a full-warp instruction without branching.
pub(super) fn descriptor(ptr: u64, jobs: &[(usize, usize)], down: bool) -> [u64; 10] {
    let mut rec = [0u64; 10];
    rec[0] = ptr;
    rec[1] = jobs.len() as u64;
    for i in 0..8 {
        let &(src, dst) = jobs.get(i).unwrap_or(&jobs[0]);
        let shift = (i % 2) * 32;
        let row = if down { dst } else { src };
        rec[2 + i / 2] |= (row as u64) << shift;
        rec[6 + i / 2] |= (dst as u64) << shift;
    }
    rec
}

fn validate(groups: &[Group<'_>], rows: usize) -> Result<usize> {
    if !(1..=JOBS).contains(&groups.len()) || !(1..=JOBS).contains(&rows) {
        return Err("invalid CUDA group count".into());
    }
    let mut seen = [false; JOBS];
    let mut count = 0;
    for g in groups {
        if !(1..=8).contains(&g.jobs.len()) {
            return Err("invalid CUDA group width".into());
        }
        for &(src, dst) in g.jobs {
            if src >= rows || dst >= JOBS || std::mem::replace(&mut seen[dst], true) {
                return Err("invalid CUDA group source or duplicate destination".into());
            }
            count += 1;
        }
    }
    if !seen[..count].iter().all(|&x| x) {
        return Err("sparse CUDA destinations".into());
    }
    Ok(count)
}

impl Device {
    /// Each activation requires all eight columns to preserve the GGML
    /// partial sums. Issue up to two MMAs against a shared A fragment.
    pub fn grouped_ggml(
        &self,
        groups: &[Group<'_>],
        k: usize,
        n: usize,
        codes: &[i8],
        steps: &[f32],
    ) -> Result<Vec<f32>> {
        self.ctx.grouped()?;
        let rows = sources(groups.len(), k, codes.len())?;
        let size = extent(rows, k, n, codes.len(), steps.len())?;
        let down = k > n;
        // Down reads the hidden product by destination slot. The original
        // source row can be outside this wave's compact hidden matrix.
        let jobs = validate(groups, if down { JOBS } else { rows })?;
        if (down && rows != jobs) || !steps.iter().all(|x| x.is_finite()) {
            return Err("invalid CUDA grouped GGML projection".into());
        }
        let mut records = Vec::with_capacity(groups.len());
        for g in groups {
            let offset = if down { g.down } else { g.up };
            if g.jobs.len() > 2 || !offset.is_multiple_of(16) {
                return Err("invalid GGML tile".into());
            }
            records.push(descriptor(
                g.buffer.address_for(
                    &self.ctx,
                    offset,
                    size,
                    Layout::Tiled(Format::MxFp4, k, n),
                )?,
                g.jobs,
                down,
            ));
        }
        self.launch_projection(
            [k, n, jobs, groups.len()],
            records.as_flattened(),
            codes,
            steps,
            9,
        )
    }

    /// Run grouped native products. Integer banks must be tiled on upload.
    /// Floating banks retain the original GGUF order.
    pub fn grouped_pair(
        &self,
        format: Format,
        groups: &[Group<'_>],
        k: usize,
        n: usize,
        latent: &[f32],
    ) -> Result<Vec<f32>> {
        self.ctx.grouped()?;
        let rows = sources(groups.len(), k, latent.len())?;
        let jobs = validate(groups, rows)?;
        let mx = extent(rows, k, n, latent.len(), latent.len() / 32)?;
        if k >= n || !latent.iter().all(|v| v.is_finite()) {
            return Err("invalid CUDA grouped pair".into());
        }
        let size = match format {
            Format::MxFp4 => mx,
            Format::Q8 => 2 * mx,
            Format::F16 => 2 * k * n,
        };
        let layout = |cols, rows| match format {
            Format::F16 => Layout::Raw,
            _ => Layout::Tiled(format, cols, rows),
        };
        let mut records = vec![[0u64; 10]; groups.len() * 2];
        for (j, g) in groups.iter().enumerate() {
            if !(g.up | g.down).is_multiple_of(16) {
                return Err("unaligned CUDA group".into());
            }
            let up = g.buffer.address_for(&self.ctx, g.up, size, layout(k, n))?;
            let down = g
                .buffer
                .address_for(&self.ctx, g.down, size, layout(n, k))?;
            records[j] = descriptor(down, g.jobs, true);
            records[groups.len() + j] = descriptor(up, g.jobs, false);
        }
        self.launch_pair(
            PairPlan {
                format,
                jobs,
                k,
                n,
                groups: groups.len(),
                grouped: true,
            },
            records.as_flattened(),
            latent,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptors_reuse_latents_and_scatter_distinct_products() {
        let items = [(5, 2), (5, 0), (3, 1)];
        for down in [true, false] {
            let d = descriptor(0x1234, &items, down);
            assert_eq!(&d[..2], &[0x1234, 3]);
            for i in 0..8 {
                let &(src, dst) = items.get(i).unwrap_or(&items[0]);
                let word = |base: usize| ((d[base + i / 2] >> ((i % 2) * 32)) as u32) as usize;
                assert_eq!(word(2), if down { dst } else { src });
                assert_eq!(word(6), dst);
            }
        }
    }
}
