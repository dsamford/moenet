use crate::{
    api::{
        Arg::{Buf, U32},
        Buffer, Context, Kernel,
    },
    plan::{Case, Plan},
    Result,
};
use std::{fs::File, io::Read};

const FENCE: usize = 64;
struct Quantize {
    pack: Kernel,
    codes: Buffer,
    steps: Buffer,
}
pub struct Engine {
    ctx: Context,
    plan: Plan,
    quantize: Option<Quantize>,
    project: Kernel,
    banks: Vec<Buffer>,
    records: Buffer,
    x: Buffer,
    hidden: Buffer,
    output: Buffer,
    bad: Buffer,
    k: usize,
    n: usize,
    used: usize,
    rows: usize,
}

impl Engine {
    pub fn load(c: &Case, ids: &[u32], file: &mut File) -> Result<Self> {
        let ctx = Context::open(c.device, c.is_f16())?;
        let plan = Plan::make(c, ids, ctx.limit)?;
        let table = plan.bytes();
        let scratch = if c.is_f16() { 0 } else { c.jobs() * c.n };
        let sizes = [
            c.rows * c.k * 4,
            c.jobs() * c.n * 4,
            c.jobs() * c.k * 4 + 2 * FENCE,
            scratch,
            scratch / 8,
            4,
        ];
        let required = c.pair() * (c.experts + usize::from(!c.is_f16()))
            + table.len()
            + sizes.iter().sum::<usize>();
        if required > ctx.total {
            return Err("resident bank and staging exceed device memory".into());
        }
        let path = if c.is_f16() {
            "SIMD16-F16-F32-FMA-XOR"
        } else {
            "DPAS-S8-N16-K32"
        };
        eprintln!("Intel path={path} M={} block_bytes={} rows={} used={} experts={} latent={} width={} groups={} pairs_per_bank={} required_bytes={} global_bytes={} allocation_limit={}",
            plan.width,c.block,c.rows,c.used,c.experts,c.k,c.n,plan.records.len(),plan.per_bank,required,ctx.total,ctx.limit);
        let program = ctx.compile(c.block, plan.width)?;
        let records = ctx.alloc(table.len())?;
        ctx.write(&records, &table)?;
        let (tiling, quantize) = if let Some([tile, pack]) = program.quantize {
            (
                Some((tile, ctx.alloc(c.pair())?)),
                Some(Quantize {
                    pack,
                    codes: ctx.alloc(sizes[3])?,
                    steps: ctx.alloc(sizes[4])?,
                }),
            )
        } else {
            (None, None)
        };
        let mut pair = vec![0u8; c.pair()];
        let mut banks = vec![];
        // Repack coded weights once on device. SIMD16 reads the original
        // row-major binary16 layout directly, with no staging allocation.
        for first in (0..c.experts).step_by(plan.per_bank) {
            let count = plan.per_bank.min(c.experts - first);
            let bank = ctx.alloc(c.pair() * count)?;
            for local in 0..count {
                file.read_exact(&mut pair)
                    .map_err(|_| "short expert pair")?;
                if let Some((tile, staging)) = &tiling {
                    ctx.write(staging, &pair)?;
                    ctx.launch(
                        tile,
                        2 * c.k * c.n / 32,
                        1,
                        &[
                            Buf(staging),
                            Buf(&bank),
                            U32(local as u32),
                            U32(c.k as u32),
                            U32(c.n as u32),
                        ],
                    )?;
                } else {
                    ctx.write_region(&bank, local * c.pair(), &pair)?;
                }
            }
            banks.push(bank);
        }
        ctx.finish()?;
        Ok(Self {
            plan,
            quantize,
            project: program.project,
            banks,
            records,
            x: ctx.alloc(sizes[0])?,
            hidden: ctx.alloc(sizes[1])?,
            output: ctx.alloc(sizes[2])?,
            bad: ctx.alloc(sizes[5])?,
            k: c.k,
            n: c.n,
            used: c.used,
            rows: c.rows,
            ctx,
        })
    }
    fn projection(&self, up: bool) -> Result<()> {
        let (k, n, input, out, rows) = if up {
            (self.k, self.n, &self.x, &self.hidden, self.rows)
        } else {
            (
                self.n,
                self.k,
                &self.hidden,
                &self.output,
                self.rows * self.used,
            )
        };
        if let Some(q) = &self.quantize {
            self.ctx.launch(
                &q.pack,
                k * rows / 2,
                1,
                &[Buf(input), Buf(&q.codes), Buf(&q.steps)],
            )?;
        }
        for span in &self.plan.spans {
            let k = U32(k as u32);
            let outputs = U32(n as u32);
            let fan = U32(self.used as u32);
            let pass = U32(u32::from(up));
            let first = U32(span.first as u32);
            let bank = Buf(&self.banks[span.bank]);
            let records = Buf(&self.records);
            if let Some(q) = &self.quantize {
                self.ctx.launch(
                    &self.project,
                    n,
                    span.count,
                    &[
                        bank,
                        records,
                        Buf(&q.codes),
                        Buf(&q.steps),
                        Buf(out),
                        Buf(&self.bad),
                        k,
                        outputs,
                        fan,
                        pass,
                        first,
                    ],
                )?;
            } else {
                self.ctx.launch(
                    &self.project,
                    n * 16,
                    span.count,
                    &[
                        bank,
                        records,
                        Buf(input),
                        Buf(out),
                        Buf(&self.bad),
                        k,
                        outputs,
                        fan,
                        pass,
                        first,
                    ],
                )?;
            }
        }
        Ok(())
    }
    pub fn execute(&self, x: &[u8]) -> Result<Vec<u8>> {
        self.ctx.write(&self.x, x)?;
        self.ctx.fill(&self.bad, 0)?;
        self.ctx.fill(&self.output, 0xff)?;
        self.projection(true)?;
        self.projection(false)?;
        // Blocking reads on the same in-order queue drain both projections.
        let output = self.ctx.read(&self.output)?;
        if self.ctx.read(&self.bad)? != [0; 4] {
            return Err("nonfinite device arithmetic".into());
        }
        checked_output(&output)
    }
}
fn checked_output(buf: &[u8]) -> Result<Vec<u8>> {
    let end = buf.len() - FENCE;
    if !buf[..FENCE].iter().chain(&buf[end..]).all(|&v| v == 0xff) {
        return Err("device output guard changed".into());
    }
    let out = &buf[FENCE..end];
    if out
        .chunks_exact(4)
        .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
    {
        return Err("nonfinite or unwritten device output".into());
    }
    Ok(out.to_vec())
}

#[test]
fn output_requires_both_guards_and_finite_stores() {
    let mut data = [0xff; 2 * FENCE + 4];
    assert!(checked_output(&data).is_err());
    data[FENCE..FENCE + 4].copy_from_slice(&(-0.0f32).to_le_bytes());
    assert_eq!(checked_output(&data).unwrap(), (-0.0f32).to_le_bytes());
    for i in [0, FENCE - 1, FENCE + 4, data.len() - 1] {
        data[i] = 0;
        assert!(checked_output(&data).is_err());
        data[i] = 0xff;
    }
}
