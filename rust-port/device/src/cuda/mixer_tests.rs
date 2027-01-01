//! Bit comparison of the two sets of CUDA mixer kernels on one card. Both
//! entry points are launched directly, so the selection can't make them equal.
use super::*;

const TOP: u32 = 2048;

struct Queue {
    gpu: Device,
    buffers: [u32; 2],
}

impl Queue {
    fn launch(&mut self, name: &str, groups: u32, p: &[u32]) -> Result<()> {
        self.gpu.launch(name, [groups, 1, 1], 256, &self.buffers, p)
    }
    fn write(&mut self, word: u32, bytes: &[u8]) -> Result<()> {
        self.gpu.write(self.buffers[0], word as usize * 4, bytes)
    }
    fn read(&mut self, word: u32, count: u32) -> Result<Vec<u8>> {
        let mut bytes = vec![0; count as usize * 4];
        self.gpu
            .read(self.buffers[0], word as usize * 4, &mut bytes)?;
        Ok(bytes)
    }
}

fn compare(stage: &str, mut run: impl FnMut(bool) -> Result<Vec<u8>>) -> Result<()> {
    let (reference, candidate) = (run(false)?, run(true)?);
    assert_eq!(candidate.len(), reference.len());
    if let Some(i) = candidate.iter().zip(&reference).position(|(a, b)| a != b) {
        return Err(format!("{stage} differs at word {}", i / 4));
    }
    Ok(())
}

// Finite signed FP32 values, then packed pairs of finite FP16 values.
fn inputs(words: u32, packed: u32) -> Vec<u8> {
    let mut seed = 971u32;
    (0..words)
        .flat_map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let bits = if i < packed {
                0x3d00_0000 | (seed & 0x80ff_ffff)
            } else {
                0x3000_3000 | (seed & 0x83ff_83ff)
            };
            bits.to_le_bytes()
        })
        .collect()
}

fn attention(q: &mut Queue, heads: u32, pos: u32, rows: u32) -> Result<()> {
    let index = heads / 4;
    let end = pos + rows;
    let keys = end.min(TOP);
    let chunks = keys.div_ceil(64);
    let units = rows * heads;
    let mut p = [0u32; 21];
    p[4] = units * 256;
    p[5] = p[4] + rows * index * 128;
    p[6] = p[5] + rows * index;
    p[7] = p[6] + end * 128;
    p[8] = p[7] + end * 128;
    p[9] = p[8] + end * 64;
    p[10] = p[9] + rows * end;
    p[11] = p[10] + rows * TOP;
    p[12] = p[11] + units * TOP;
    p[13] = p[12] + units * chunks * 256;
    p[14..].copy_from_slice(&[heads, index, pos, rows, end, TOP, chunks]);
    q.write(0, &inputs(p[9], p[6]))?;
    if end > TOP {
        q.launch("attn_find", rows * end.div_ceil(8), &p)?;
        q.launch("attn_pick", rows, &p)?;
    }
    compare(&format!("attention {heads} {pos} {rows}"), |wide| {
        // Scores, partials and the output start from the same marks, so a
        // write outside the live keys would show too.
        q.write(
            p[11],
            &vec![0xa5; ((p[13] - p[11] + units * 256) * 4) as usize],
        )?;
        if wide {
            let warps = units / 8 * keys.div_ceil(64);
            q.launch("attn_score_eight", warps.div_ceil(8), &p)?;
        } else {
            q.launch("attn_score", units * keys.div_ceil(8), &p)?;
        }
        let mut bits = q.read(p[11], units * TOP)?;
        q.launch("attn_softmax", units, &p)?;
        if wide {
            q.launch("attn_value_sixteen", units / 16 * chunks, &p)?;
        } else {
            q.launch("attn_value", units * chunks, &p)?;
        }
        if chunks > 1 {
            let name = if wide {
                "attn_gather_eight"
            } else {
                "attn_gather"
            };
            q.launch(name, units, &p)?;
        }
        bits.extend(q.read(p[11], p[13] - p[11] + units * 256)?);
        Ok(bits)
    })
}

#[test]
#[ignore = "requires an available CUDA GPU"]
fn cuda_wide_mixer_kernels() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_GPU_0")
        .map_or(Ok(0), |s| s.parse())
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    eprintln!("mixer kernels on {} {:?}", gpu.name(), gpu.capability());
    let buffers = [gpu.alloc(256 << 20)?, gpu.alloc(4)?];
    let mut q = Queue { gpu, buffers };
    for (heads, pos, rows) in [
        (16, 0, 1),
        (16, 0, 9),
        (32, 61, 17),
        (16, 1000, 40),
        (16, 2044, 11),
        (32, 4088, 9),
    ] {
        attention(&mut q, heads, pos, rows)?;
    }
    q.gpu.finish()
}
