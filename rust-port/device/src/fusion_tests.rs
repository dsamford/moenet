//! Same-device differential. Use the original entry points as the oracle
//! and compare the complete arena except for dead FP32 intermediates.
use super::{raw, Family, Gpu, Result};
use std::ops::Range;

const GUARD: usize = 32;
const POISON: f32 = f32::from_bits(0x7fc0_a55a);

#[derive(Default)]
struct Fixture {
    data: Vec<f32>,
    guards: Vec<Range<usize>>,
}

struct Launch<'a>(&'static str, u32, u32, &'a [u32]);

impl Fixture {
    fn reserve(&mut self, words: u32) -> u32 {
        let lo = self.data.len();
        let at = lo + GUARD;
        self.guards.push(lo * 4..at * 4);
        self.data.resize(at + words as usize, POISON);
        at as u32
    }

    fn values(&mut self, words: u32) -> u32 {
        let at = self.reserve(words);
        let mut seed = at + 1;
        for (i, x) in self.data[at as usize..].iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = match (words >= 256, i) {
                (true, 0..32) => {
                    if i.is_multiple_of(2) {
                        0.0
                    } else {
                        -0.0
                    }
                }
                (true, 32..64) => f32::MIN_POSITIVE,
                (true, 64) => 127.0,
                (true, 65..96) => (i as i32 - 80) as f32 + 0.5,
                _ => ((seed >> 16) as i16) as f32 / 32768.0,
            };
        }
        at
    }

    fn pack(&mut self, src: u32, words: u32) -> [u32; 4] {
        assert_eq!(words % 256, 0);
        [
            src,
            self.reserve(words / 4),
            self.reserve(words / 32),
            words / 32,
        ]
    }

    fn check(
        self,
        gpu: &mut Gpu,
        control: &[Launch<'_>],
        fused: Launch<'_>,
        scratch: Option<(u32, u32)>,
    ) -> Result<()> {
        self.check_all(gpu, control, &[fused], scratch)
    }

    fn check_all(
        mut self,
        gpu: &mut Gpu,
        control: &[Launch<'_>],
        fused: &[Launch<'_>],
        scratch: Option<(u32, u32)>,
    ) -> Result<()> {
        self.reserve(0);
        let initial = raw(&self.data);
        let arena = gpu.alloc(initial.len())?;
        let dummy = gpu.alloc(4)?;
        let name = fused[0].0;
        let mut capture = |ops: &[Launch<'_>]| -> Result<Vec<u8>> {
            gpu.write(arena, 0, initial)?;
            for &Launch(kernel, groups, threads, params) in ops {
                let mut p = [0; 32];
                p[..params.len()].copy_from_slice(params);
                gpu.launch(kernel, groups, threads, arena, dummy, &p)?;
            }
            let mut output = vec![0; initial.len()];
            gpu.read_output(arena, 0, &mut output)?;
            for span in &self.guards {
                assert!(
                    output[span.clone()] == initial[span.clone()],
                    "{name} guard {span:?}"
                );
            }
            // Packed paths need not materialize normalized FP32 values.
            // The residual, record order, code bytes and scales remain live.
            if let Some((start, n)) = scratch {
                let dead = start as usize * 4..(start + n) as usize * 4;
                output[dead.clone()].copy_from_slice(&initial[dead]);
            }
            assert!(output.as_slice() != initial, "{name} no output");
            Ok(output)
        };
        let expected = capture(control)?;
        let actual = capture(fused)?;
        if expected != actual {
            let i = expected
                .iter()
                .zip(&actual)
                .position(|(x, y)| x != y)
                .unwrap();
            panic!(
                "{name} byte {i} expected {:02x}, got {:02x}",
                expected[i], actual[i]
            );
        }
        Ok(())
    }
}

fn residual(gpu: &mut Gpu, rows: u32, width: u32, threads: u32) -> Result<()> {
    let n = rows * width;
    let mut a = Fixture::default();
    let src = a.values(n * 3);
    let x = [src, a.values(3), a.values(width), a.reserve(n), width];
    let q = [src, a.values(3), a.values(width), a.reserve(n), width];
    let dual = [src, x[1], x[2], x[3], width, rows, q[1], q[2], q[3]];
    a.check(
        gpu,
        &[
            Launch("resid_read", rows, threads, &x),
            Launch("resid_read", rows, threads, &q),
        ],
        Launch("resid_pair", rows * 2, threads, &dual),
        None,
    )?;

    for packed in [false, true] {
        let mut a = Fixture::default();
        let src = a.values(n * 3);
        let write = [src, a.values(9), a.values(3), a.values(n), 0, width, 0];
        let read = [src, a.values(3), a.values(width), a.reserve(n), width];
        let pack = a.pack(read[3], n);
        let mut p = [0; 12];
        p[..7].copy_from_slice(&write);
        p[7..10].copy_from_slice(&read[1..4]);
        p[10..].copy_from_slice(&pack[1..3]);
        let ops = [
            Launch("resid_write", rows, threads, &write),
            Launch("resid_read", rows, threads, &read),
            Launch("pack_codes", pack[3] / 8, 256, &pack),
        ];
        let name = if packed {
            "resid_ffn_pack"
        } else {
            "resid_ffn"
        };
        a.check(
            gpu,
            &ops[..2 + usize::from(packed)],
            Launch(name, rows, threads, &p),
            packed.then_some((read[3], n)),
        )?;
    }
    Ok(())
}

// A late write, the block's own write and up to two reads in one launch,
// and the read of the dense part before the late write is committed.
fn turn(gpu: &mut Gpu, rows: u32, width: u32, open: bool, reads: u32, packs: u32) -> Result<()> {
    let n = rows * width;
    let mut a = Fixture::default();
    let src = a.values(n * 3);
    let late = [src, a.values(9), a.values(3), a.values(n), 0, width, 0];
    let own = [
        src,
        a.values(9),
        a.values(3),
        a.values(n),
        a.values(n),
        width,
        1,
    ];
    let x = [src, a.values(3), a.values(width), a.reserve(n), width];
    let q = [src, a.values(3), a.values(width), a.reserve(n), width];
    let (cx, cq) = (a.pack(x[3], n), a.pack(q[3], n));
    let mut p = [0; 23];
    p[..7].copy_from_slice(&own);
    p[7..10].copy_from_slice(&x[1..4]);
    p[10..13].copy_from_slice(&q[1..4]);
    p[13] = reads;
    p[14] = u32::from(open);
    p[15..18].copy_from_slice(&late[1..4]);
    p[18] = packs;
    p[19..21].copy_from_slice(&cx[1..3]);
    p[21..].copy_from_slice(&cq[1..3]);
    let mut ops = vec![];
    if open {
        ops.push(Launch("resid_write", rows, 256, &late));
    }
    ops.push(Launch("resid_write", rows, 256, &own));
    for (i, (read, codes)) in [(&x, &cx), (&q, &cq)].into_iter().enumerate() {
        if i < reads as usize {
            ops.push(Launch("resid_read", rows, 256, read));
        }
        if packs >> i & 1 != 0 {
            ops.push(Launch("pack_codes", codes[3] / 8, 256, codes));
        }
    }
    a.check(gpu, &ops, Launch("resid_turn", rows, 256, &p), None)
}

// The streams stay as they are, so the control works on a copy of them.
fn peek(gpu: &mut Gpu, rows: u32, width: u32, packed: bool) -> Result<()> {
    let n = rows * width;
    let mut a = Fixture::default();
    let src = a.values(n * 3);
    let write = [src, a.values(9), a.values(3), a.values(n), 0, width, 0];
    let read = [src, a.values(3), a.values(width), a.reserve(n), width];
    let pack = a.pack(read[3], n);
    let mut p = [0; 12];
    p[..6].copy_from_slice(&write[..6]);
    p[6] = u32::from(packed);
    p[7..10].copy_from_slice(&read[1..4]);
    p[10..].copy_from_slice(&pack[1..3]);
    let ops = [
        Launch("resid_write", rows, 256, &write),
        Launch("resid_read", rows, 256, &read),
        Launch("pack_codes", pack[3] / 8, 256, &pack),
    ];
    // Commit afterwards, so both arenas end with the same streams.
    let late = [
        Launch("resid_peek", rows, 256, &p),
        Launch("resid_write", rows, 256, &write),
    ];
    a.check_all(
        gpu,
        &ops[..2 + usize::from(packed)],
        &late,
        packed.then_some((read[3], n)),
    )
}

fn recurrent(gpu: &mut Gpu, rows: u32, heads: u32) -> Result<()> {
    let mut a = Fixture::default();
    let n = rows * heads * 64;
    let mut p = [0; 20];
    p[4] = a.values(n);
    p[5] = a.reserve(n);
    p[9] = a.values(heads * 64);
    p[10] = heads;
    p[11] = rows;
    let pack = a.pack(p[5], n);
    p[17..20].copy_from_slice(&pack[1..]);
    let groups = rows * heads / 8;
    a.check(
        gpu,
        &[
            Launch("rnn_norm", groups, 256, &p[..17]),
            Launch("pack_codes", pack[3] / 8, 256, &pack),
        ],
        Launch("rnn_norm_pack", groups, 256, &p),
        Some((p[5], n)),
    )
}

fn experts(gpu: &mut Gpu, rows: u32, latent: u32) -> Result<()> {
    let mut a = Fixture::default();
    let n = rows * latent;
    let jobs = rows * 10;
    let dst = a.reserve(n);
    let pack = a.pack(dst, n);
    let p = [
        a.values(n * 10),
        a.values(jobs),
        a.values(latent),
        dst,
        latent,
        pack[1],
        pack[2],
        pack[3],
    ];
    a.check(
        gpu,
        &[
            Launch("combine", rows, 256, &p[..5]),
            Launch("pack_codes", pack[3] / 8, 256, &pack),
        ],
        Launch("combine_pack", rows, 256, &p),
        Some((dst, n)),
    )?;
    if gpu.matrix_info().is_none() {
        return Ok(());
    }
    let mut a = Fixture::default();
    let src = a.values(n);
    let pack = a.pack(src, n);
    let mut p = [0; 15];
    p[..4].copy_from_slice(&pack);
    p[9] = a.reserve(jobs);
    p[13] = jobs;
    p[14] = a.reserve(jobs * 10);
    for i in 0..jobs {
        // Repeat banks across rows to straddle the eight-job boundary.
        let bank = match i % 10 {
            0 => 511,
            1 => i / 10 + 10,
            slot => slot,
        };
        a.data[(p[9] + i) as usize] = f32::from_bits(bank);
    }
    a.check(
        gpu,
        &[
            Launch("matrix_group", 1, 256, &p),
            Launch("pack_codes", pack[3] / 8, 256, &pack),
        ],
        Launch("group_pack", pack[3] / 8 + 1, 256, &p),
        None,
    )
}

#[test]
#[ignore = "requires an idle native GPU"]
fn native_fusion_exact() -> Result<()> {
    let backend = std::env::var("MOENET_TEST_BACKEND").map_err(|_| "set MOENET_TEST_BACKEND")?;
    let ordinal = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()
        .map_err(|_| "invalid device ordinal")?;
    let mut gpu = Gpu::open(&backend, ordinal)?;
    eprintln!(
        "fusion {backend} {ordinal} {} {:?} matrix {:?}",
        gpu.name(),
        gpu.pci(),
        gpu.matrix_info()
    );
    for family in [Family::Nano, Family::Flash] {
        let d = family.config();
        for rows in [1, 3, 8, 9, 16] {
            eprintln!("fusion {family:?} rows={rows}");
            residual(&mut gpu, rows, d.width as u32, 256)?;
            if backend == "cuda" {
                residual(&mut gpu, rows, d.width as u32, 1024)?;
            }
            for open in [false, true] {
                for (reads, packs) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3)] {
                    turn(&mut gpu, rows, d.width as u32, open, reads, packs)?;
                }
            }
            for packed in [false, true] {
                peek(&mut gpu, rows, d.width as u32, packed)?;
            }
            recurrent(&mut gpu, rows, d.rnn_heads as u32)?;
            experts(&mut gpu, rows, d.latent as u32)?;
        }
    }
    gpu.finish()
}
