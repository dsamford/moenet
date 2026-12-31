//! Opt-in bit comparisons on one physical HIP queue. Launch both entry
//! points directly so the profile selector cannot make the paths identical.
use super::Gpu;
use moenet_reference::Result;

const TOP: u32 = 2048;

struct Queue {
    gpu: Gpu,
    arena: u32,
    dummy: u32,
}

impl Queue {
    fn launch(&mut self, name: &str, groups: u32, p: &[u32]) -> Result<()> {
        let mut params = [0; 32];
        params[..p.len()].copy_from_slice(p);
        self.gpu
            .launch(name, groups, 256, self.arena, self.dummy, &params)
    }

    fn write(&mut self, word: u32, bytes: &[u8]) -> Result<()> {
        self.gpu.write(self.arena, word as usize * 4, bytes)
    }

    fn read(&mut self, word: u32, count: u32) -> Result<Vec<u8>> {
        let mut bytes = vec![0; count as usize * 4];
        self.gpu
            .read_output(self.arena, word as usize * 4, &mut bytes)?;
        Ok(bytes)
    }
}

fn compare(stage: &str, mut run: impl FnMut(bool) -> Result<Vec<u8>>) -> Result<()> {
    let reference = run(false)?;
    let candidate = run(true)?;
    assert_eq!(candidate.len(), reference.len());
    if let Some(i) = candidate.iter().zip(&reference).position(|(a, b)| a != b) {
        return Err(format!("{stage} differs at word {}", i / 4));
    }
    Ok(())
}

// Finite signed FP32 inputs followed by packed pairs of finite FP16 values.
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
        // Compare all scores and picks, including untouched dense rows and
        // causal tails, before letting any pick index a cache.
        compare("index", |amd| {
            let words = p[11] - p[9];
            q.write(p[9], &vec![0xa5; words as usize * 4])?;
            if amd {
                q.launch("amd_attn_find", rows.div_ceil(8) * end.div_ceil(8), &p)?;
                q.launch("amd_attn_pick", rows, &p)?;
            } else {
                q.launch("attn_find", rows * end.div_ceil(8), &p)?;
                q.launch("attn_pick", rows, &p)?;
            }
            q.read(p[9], words)
        })?;
    }

    compare("attention", |amd| {
        let cols = keys.div_ceil(8);
        let (score, value, width) = if amd {
            ("amd_attn_score", "amd_attn_value", 8)
        } else if rows > 16 {
            ("attn_score_four", "attn_value_four", 4)
        } else {
            ("attn_score", "attn_value", 1)
        };
        q.write(p[11], &vec![0xa5; (units * TOP * 4) as usize])?;
        q.write(p[13], &vec![u8::from(amd); (units * 256 * 4) as usize])?;
        q.launch(score, units / width * cols, &p)?;
        let mut bits = q.read(p[11], units * TOP)?;
        q.launch("attn_softmax", units, &p)?;
        if amd {
            q.launch(value, units / 4, &p)?;
        } else {
            q.launch(value, units / width * chunks, &p)?;
            if chunks > 1 {
                q.launch("attn_gather", units, &p)?;
            }
        }
        bits.extend(q.read(p[13], units * 256)?);
        Ok(bits)
    })
}

fn ties(q: &mut Queue, held: u32, all_equal: bool) -> Result<()> {
    let mut p = [0u32; 21];
    p[10] = held;
    p[16..20].copy_from_slice(&[held - 1, 1, held, TOP]);
    let score = |i: u32| {
        if all_equal {
            return 1.0f32;
        }
        match i % 17 {
            0 | 1 => 1.0,
            2 | 3 => 0.0,
            4 | 5 => -0.0,
            _ => -1.0,
        }
    };
    let data: Vec<_> = (0..held).flat_map(|i| score(i).to_le_bytes()).collect();
    q.write(0, &data)?;
    let mut ids: Vec<_> = (0..held).collect();
    ids.select_nth_unstable_by(TOP as usize, |&a, &b| {
        score(b).total_cmp(&score(a)).then(a.cmp(&b))
    });
    ids.truncate(TOP as usize);
    ids.sort_unstable();
    for name in ["attn_pick", "amd_attn_pick"] {
        q.write(held, &vec![0xff; TOP as usize * 4])?;
        q.launch(name, 1, &p)?;
        let bytes = q.read(held, TOP)?;
        for (chunk, &id) in bytes.chunks_exact(4).zip(&ids) {
            assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), id, "{name}");
        }
    }
    Ok(())
}

fn recurrent(q: &mut Queue, h: u32, rows: u32, pos: u32, slots: u32) -> Result<()> {
    let cols = rows + slots + 3;
    let mut p = [0u32; 17];
    p[1] = rows * h * 772;
    p[2] = p[1] + cols * h * 704;
    p[3] = p[2] + slots * h * 64 * 128;
    p[4] = p[3] + rows * h * 704;
    p[5] = p[4] + rows * h * 64;
    p[6] = p[5] + rows * h * 64;
    p[7] = p[6] + h * 704 * 4;
    p[8] = p[7] + h;
    p[9] = p[8] + h;
    p[10..].copy_from_slice(&[h, rows, pos, cols, slots, h * 772, 0]);
    let words = p[9] + h * 64;
    let input = inputs(words, words);
    compare("recurrent", |amd| {
        // Restore the same nonzero convolution history and state snapshots.
        q.write(0, &input)?;
        q.launch("rnn_conv", (rows * h * 704).div_ceil(256), &p)?;
        if amd || rows > 16 {
            q.launch("rnn_prepare", rows * h / 2, &p)?;
        }
        if amd {
            q.launch("amd_rnn_update", h * 4, &p)?;
        } else {
            q.launch("rnn_update", h * 8, &p)?;
        }
        q.launch("rnn_norm", rows * h / 8, &p)?;
        // Include all ring slots, the raw gated readout and normalized output.
        let mut bits = q.read(p[2], p[3] - p[2])?;
        bits.extend(q.read(p[4], p[6] - p[4])?);
        Ok(bits)
    })
}

#[test]
#[ignore = "requires an available gfx1201 HIP GPU"]
fn gfx1201_attention_index_and_recurrence() -> Result<()> {
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid HIP ordinal")?;
    let mut gpu = Gpu::open("hip", ordinal)?;
    assert_eq!(gpu.architecture().as_deref(), Some("gfx1201"));
    eprintln!("gfx1201 mixer on {} {:?}", gpu.name(), gpu.pci());
    let arena = gpu.alloc(32 << 20)?;
    let dummy = gpu.alloc(4)?;
    let mut q = Queue { gpu, arena, dummy };
    for (heads, pos, rows) in [(16, 0, 9), (32, 61, 17), (16, 2044, 11), (32, 4088, 9)] {
        attention(&mut q, heads, pos, rows)?;
    }
    ties(&mut q, 8197, false)?;
    ties(&mut q, 1 << 20, true)?;
    for (heads, rows, pos, slots) in [(24, 1, 7, 1), (24, 16, 7, 8), (40, 17, 31, 8)] {
        recurrent(&mut q, heads, rows, pos, slots)?;
    }
    q.gpu.finish()
}
