use super::*;
use crate::gguf::Gguf;
use std::io::Cursor;

// ---------------------------------------------------------------- a writer

struct Tensor {
    name: String,
    encoding: u32,
    shape: Vec<u64>,
    planes: Vec<Vec<u8>>,
}

fn records() -> Vec<u8> {
    let mut out = vec![];
    type Plane = (&'static str, u32, u64);
    let list: [(&str, &str, &[Plane]); 6] = [
        ("affine", "fwht128", &[("codes", 8, 1), ("scale", 3, 128)]),
        ("plain", "", &[("codes", 3, 1)]),
        ("affine", "", &[("codes", 8, 1), ("scale", 3, 128)]),
        ("plain", "", &[("codes", 1, 1)]),
        ("affine", "", &[("codes", 18, 1), ("scale", 21, 32)]),
        (
            "affine",
            "",
            &[("codes", 20, 1), ("scale", 2, 128), ("zero", 9, 128)],
        ),
    ];
    for (scheme, transform, planes) in list {
        let mut r = vec![0u8; ENCODING as usize];
        r[..scheme.len()].copy_from_slice(scheme.as_bytes());
        r[24..24 + transform.len()].copy_from_slice(transform.as_bytes());
        r[48] = planes.len() as u8;
        for (i, (role, dtype, block)) in planes.iter().enumerate() {
            let p = &mut r[56 + 64 * i..56 + 64 * (i + 1)];
            p[..role.len()].copy_from_slice(role.as_bytes());
            p[24..28].copy_from_slice(&dtype.to_le_bytes());
            p[32] = 1;
            p[40..48].copy_from_slice(&block.to_le_bytes());
        }
        out.extend(r);
    }
    out
}

/// Positions of the sections, for the tests that damage one field.
struct Image {
    bytes: Vec<u8>,
    dir: usize,
    planes: usize,
    encodings: usize,
}

fn write(tensors: &[Tensor], text: &[(&str, &str)]) -> Image {
    let mut strings = vec![0u8];
    let mut put = |s: &str| {
        let at = strings.len() as u64;
        strings.extend(s.as_bytes());
        strings.push(0);
        at
    };
    let mut meta = vec![];
    for (k, v) in text {
        meta.extend(put(k).to_le_bytes());
        meta.extend([2, 0, 0, 0, 0, 0, 0, 0]);
        meta.extend(put(v).to_le_bytes());
    }
    meta.extend(put("radiance.rtn-without-calib").to_le_bytes());
    meta.extend([1, 0, 0, 0, 0, 0, 0, 0]);
    meta.extend(0u64.to_le_bytes());
    let names: Vec<_> = tensors.iter().map(|t| put(&t.name)).collect();
    let encodings = records();
    let count: usize = tensors.iter().map(|t| t.planes.len()).sum();
    let meta_at = HEADER as usize + strings.len();
    let dir = meta_at + meta.len();
    let planes_at = dir + tensors.len() * ENTRY as usize;
    let enc_at = planes_at + count * PLANE as usize;
    let data = enc_at + encodings.len();
    let (mut entries, mut planes, mut blob) = (vec![], vec![], vec![]);
    let mut first = 0u64;
    for (t, name) in tensors.iter().zip(names) {
        let start = (data + blob.len()) as u64;
        for p in &t.planes {
            planes.extend(((data + blob.len()) as u64).to_le_bytes());
            planes.extend((p.len() as u64).to_le_bytes());
            blob.extend(p);
        }
        let mut e = vec![0u8; ENTRY as usize];
        e[..8].copy_from_slice(&name.to_le_bytes());
        e[24..28].copy_from_slice(&t.encoding.to_le_bytes());
        e[28..32].copy_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for (i, v) in t.shape.iter().enumerate() {
            e[32 + 8 * i..40 + 8 * i].copy_from_slice(&v.to_le_bytes());
        }
        e[92..96].copy_from_slice(&(t.planes.len() as u32).to_le_bytes());
        e[96..104].copy_from_slice(&first.to_le_bytes());
        e[104..112].copy_from_slice(&start.to_le_bytes());
        e[112..120].copy_from_slice(&((data + blob.len()) as u64 - start).to_le_bytes());
        first += t.planes.len() as u64;
        entries.extend(e);
    }
    let mut head = [0u64; 30];
    head[0] = (data + blob.len()) as u64;
    for (i, v) in [
        HEADER,
        strings.len() as u64,
        meta_at as u64,
        text.len() as u64 + 1,
        dir as u64,
        tensors.len() as u64,
        planes_at as u64,
        count as u64,
        enc_at as u64,
        6,
    ]
    .into_iter()
    .enumerate()
    {
        head[6 + i] = v;
    }
    (head[20], head[21]) = (data as u64, blob.len() as u64);
    let mut bytes = MAGIC.to_le_bytes().to_vec();
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(head.iter().flat_map(|v| v.to_le_bytes()));
    for part in [strings, meta, entries, planes, encodings, blob] {
        bytes.extend(part);
    }
    Image {
        bytes,
        dir,
        planes: planes_at,
        encodings: enc_at,
    }
}

fn read(image: &Image) -> Result<Rad<Cursor<Vec<u8>>>> {
    Rad::read(Cursor::new(image.bytes.clone()))
}

fn floats(name: &str, shape: &[u64], v: impl Iterator<Item = f32>) -> Tensor {
    Tensor {
        name: name.into(),
        encoding: 3,
        shape: shape.to_vec(),
        planes: vec![v.flat_map(f32::to_le_bytes).collect()],
    }
}

/// Every code of row `r` is `r % 100 + 1`, and group `g` has scale 2^-g.
fn rotated(name: &str, n: usize, k: usize) -> Tensor {
    let scale = |g: usize| (2f32.powi(-(g as i32)).to_bits() >> 16) as u16;
    Tensor {
        name: name.into(),
        encoding: 0,
        shape: vec![n as u64, k as u64],
        planes: vec![
            (0..n * k).map(|i| (i / k % 100 + 1) as u8).collect(),
            (0..n * k / 128)
                .flat_map(|i| scale(i % (k / 128)).to_le_bytes())
                .collect(),
        ],
    }
}

// ------------------------------------------------------------- small blocks

fn small() -> Config {
    Config {
        capacity: 64,
        max_rows: 8,
        width: 256,
        heads: 1,
        head_dim: 128,
        index_heads: 1,
        index_top_k: 4,
        rnn_heads: 2,
        rnn_key: 64,
        rnn_value: 64,
        dense_width: 128,
        experts: 3,
        experts_used: 2,
        expert_width: 128,
        latent: 128,
        ..Family::Nano.config()
    }
}

fn recurrent_block() -> Vec<Tensor> {
    let d = small();
    let w = d.width as u64;
    // q 128, k 384, v 384, gate 128.
    let mut t = vec![rotated("blk.7.gdp_in.weight", 1024, 256)];
    let ab = (0..8 * 256).map(|i| (i / 256) as f32);
    t.push(floats("blk.7.gdp_ab.weight", &[8, w], ab));
    let conv = (0..896 * 4).map(|i| i as f32);
    t.push(floats("blk.7.gdp_conv1d.weight", &[896, 4], conv));
    t.push(rotated("blk.7.gdp_out.weight", 256, 128));
    for (name, len) in [
        ("gdp_a_log", 2),
        ("gdp_dt.bias", 2),
        ("gdp_norm.weight", 128),
        ("attn_read.logit", 3),
        ("attn_read_norm.weight", w),
        ("attn_write.write_logit", 3),
        ("attn_write.retention_logit", 3),
    ] {
        let v = (0..len).map(|i| i as f32 / 4.);
        t.push(floats(&format!("blk.7.{name}"), &[len], v));
    }
    t
}

const FORGET: &[(&str, &str)] = &[("residual.wide_residual.retention.max_forget", "0.1")];

#[test]
fn recurrent_rows_move_from_head_step_to_step_head_and_keep_their_bytes() {
    let image = write(&recurrent_block(), FORGET);
    let b = Block {
        id: 0,
        mixer: MixerKind::Recurrent,
        ffn: Ffn::None,
    };
    let w = read(&image).unwrap().block(&small(), b, (7, 7)).unwrap();
    // (head, step, channel) -> position in the file, 64 channels each.
    let source = |step: usize, head: usize, c: usize| (head * 3 + step) * 64 + c;
    for (name, first) in [("attn_k.weight", 128), ("attn_v.weight", 512)] {
        let t = w.get(name).unwrap();
        for step in 0..3 {
            for head in 0..2 {
                for c in 0..64 {
                    let row = (step * 2 + head) * 64 + c;
                    let code = (first + source(step, head, c)) % 100 + 1;
                    let bytes = &t.encoded()[row * 260..(row + 1) * 260];
                    assert_eq!(bytes[..2], 1f32.to_le_bytes()[2..]);
                    assert_eq!(bytes[130..132], 0.5f32.to_le_bytes()[2..]);
                    assert!(bytes[2..130].iter().all(|&b| b as usize == code));
                }
            }
        }
    }
    for (name, first) in [("attn_q.weight", 0), ("attn_gate.weight", 896)] {
        let t = w.get(name).unwrap();
        assert!((0..128).all(|r| t.encoded()[r * 260 + 2] as usize == (first + r) % 100 + 1));
    }
    let beta = w.get("ssm_beta.weight").unwrap().floats().unwrap();
    let order: Vec<_> = beta.chunks(256).map(|r| r[0]).collect();
    assert_eq!(order, [2., 5., 3., 6., 4., 7.]);
    let conv = w.get("ssm_conv1d.weight").unwrap().floats().unwrap();
    let order: Vec<_> = conv.chunks(4).map(|r| r[0] as usize / 4).collect();
    assert_eq!(order[..128], (0..128).collect::<Vec<_>>());
    assert_eq!(order[128 + 64], 128 + source(0, 1, 0));
    assert_eq!(order[512 + 2 * 64 + 5], 512 + source(1, 0, 5));

    let gates = |name: &str| w.get(name).unwrap().floats().unwrap();
    assert_eq!(gates("hc_attn_read.weight")[0], 0.5);
    assert_eq!(gates("hc_attn_write.weight")[0], 1.);
    assert_eq!(
        gates("hc_attn_mix.weight")[..5],
        [0.94921875, 0., 0., 0., gates("hc_attn_mix.weight")[4]]
    );
    assert!(gates("hc_attn_mix.weight")[4] > 0.95);
    assert_eq!(gates("ssm_a.weight")[0], -1.);
}

#[test]
fn a_block_needs_every_tensor_and_no_other() {
    let b = Block {
        id: 0,
        mixer: MixerKind::Recurrent,
        ffn: Ffn::None,
    };
    for i in 0..recurrent_block().len() {
        let mut t = recurrent_block();
        t.remove(i);
        assert!(read(&write(&t, FORGET))
            .unwrap()
            .block(&small(), b, (7, 7))
            .is_err());
    }
    let mut t = recurrent_block();
    t.push(floats("blk.7.extra", &[1], [0.].into_iter()));
    assert!(read(&write(&t, FORGET))
        .unwrap()
        .block(&small(), b, (7, 7))
        .is_err());
    // blk.77 is another sublayer, not a stranger in blk.7.
    t.last_mut().unwrap().name = "blk.77.extra".into();
    assert!(read(&write(&t, FORGET))
        .unwrap()
        .block(&small(), b, (7, 7))
        .is_ok());
    // The wrong shape with the right number of values.
    let mut t = recurrent_block();
    t[1].shape = vec![16, 128];
    assert!(read(&write(&t, FORGET))
        .unwrap()
        .block(&small(), b, (7, 7))
        .is_err());
}

#[test]
fn mxfp4_nibbles_and_two_bit_planes_keep_their_columns() {
    let codes: Vec<u8> = (0..32)
        .map(|i| (2 * i % 16) as u8 | (((2 * i + 1) % 16) << 4) as u8)
        .collect();
    let two: Vec<u8> = (0..32).map(|i| i as u8 * 7).collect();
    let image = write(
        &[
            Tensor {
                name: "x".into(),
                encoding: 4,
                shape: vec![1, 64],
                planes: vec![codes.clone(), vec![127, 128]],
            },
            Tensor {
                name: "u".into(),
                encoding: 5,
                shape: vec![1, 128],
                planes: vec![two.clone(), 0x3c00u16.to_le_bytes().to_vec(), vec![2]],
            },
        ],
        &[],
    );
    let mut f = read(&image).unwrap();
    let w = f.matrix("x", 1, 64).unwrap().take(0..1).unwrap();
    let want = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    for (j, v) in w.row(0, 0).unwrap().into_iter().enumerate() {
        let c = j % 16;
        let m = want[c % 8] * if c > 7 { -1. } else { 1. };
        assert_eq!(v, m * if j < 32 { 1. } else { 2. }, "{j}");
    }
    let u = f.matrix("u", 1, 128).unwrap().take(0..1).unwrap();
    for (j, v) in u.row(0, 0).unwrap().into_iter().enumerate() {
        assert_eq!(v, f32::from(two[j / 4] >> (2 * (j % 4)) & 3) - 2.);
    }
}

#[test]
fn bad_directories_and_payloads_are_refused() {
    let good = write(&recurrent_block(), FORGET);
    assert!(read(&good).is_ok());
    let at = |i: usize| 8 + 8 * i;
    let damage = |offset: usize, value: &[u8]| {
        let mut bytes = good.bytes.clone();
        bytes[offset..offset + value.len()].copy_from_slice(value);
        read(&Image { bytes, ..good }).err()
    };
    let huge = u64::MAX.to_le_bytes();
    // Magic, version, length, reserved field, then every section's place and size.
    assert!(damage(0, b"GGUF").is_some());
    assert!(damage(4, &[3]).is_some());
    assert!(damage(at(0), &[0]).is_some());
    assert!(damage(at(29), &[1]).is_some());
    for field in [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21] {
        assert!(damage(at(field), &huge).is_some(), "header field {field}");
    }
    // Entry: name, encoding, rank, shape, plane count, first plane, offset, bytes.
    for field in [0, 24, 28, 32, 92, 96, 104] {
        assert!(
            damage(good.dir + field, &huge[..4]).is_some(),
            "entry field {field}"
        );
    }
    assert!(damage(good.dir + 112, &[0; 8]).is_some());
    // A second tensor under the first one's name.
    let first = good.bytes[good.dir..good.dir + 8].to_vec();
    assert!(damage(good.dir + ENTRY as usize, &first).is_some());
    // Planes: outside, wrong length, and on top of another plane.
    assert!(damage(good.planes, &huge).is_some());
    assert!(damage(good.planes + 8, &[1]).is_some());
    let mut t = recurrent_block();
    t.truncate(1);
    let one = write(&t, FORGET);
    let codes = u64_at(&one.bytes, one.planes);
    let mut bytes = one.bytes.clone();
    bytes[one.planes + 16..one.planes + 24].copy_from_slice(&codes.to_le_bytes());
    let error = read(&Image { bytes, ..one }).err().unwrap();
    assert_eq!(error, "overlapping RAD planes");
    // An encoding that differs in its transform or group width.
    for (offset, value) in [(24 + 4, b'6'), (56 + 64 + 40, 64), (52, 1), (56 + 28, 1)] {
        assert!(
            damage(good.encodings + offset, &[value]).is_some(),
            "{offset}"
        );
    }

    // Codes and scales no quantizer writes.
    for (plane, value) in [
        (0, vec![0x80]),
        (1, vec![0, 0x80 | 0x3f]),
        (1, vec![0x80, 0x7f]),
    ] {
        let mut t = recurrent_block();
        t[0].planes[plane][..value.len()].copy_from_slice(&value);
        let mut f = read(&write(&t, FORGET)).unwrap();
        assert!(f.matrix("blk.7.gdp_in.weight", 1024, 256).is_err());
    }
}

#[test]
fn the_digest_covers_every_byte() {
    let bytes = write(&recurrent_block(), FORGET).bytes;
    let sha = format!("{:x}", Sha256::digest(&bytes));
    assert!(pinned(&mut &bytes[..], &sha).is_ok());
    assert!(pinned(&mut &bytes[..], &sha.to_uppercase()).is_ok());
    assert!(pinned(&mut &bytes[..bytes.len() - 1], &sha).is_err());
    assert!(pinned(&mut &bytes[..], &sha[1..]).is_err());
    let mut other = bytes.clone();
    *other.last_mut().unwrap() ^= 1;
    assert!(pinned(&mut &other[..], &sha).is_err());
}

// ------------------------------------------------------------ the real file

/// Limits, fixed before the first run.
const WEIGHT: f64 = 0.02;
const ROW: f64 = 0.08;
const OUTPUT: f64 = 0.05;

fn distance(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    let n: f64 = b.iter().map(|&b| f64::from(b).powi(2)).sum();
    (d / n).sqrt()
}

/// Relative distance of a matrix and of its worst row. Rows with less than a
/// hundredth of the mean row norm are dead channels, which Q8_0's binary16
/// scales cannot hold. They count in the total only.
fn compare(a: &Weight, b: &Weight) -> (f64, f64) {
    assert_eq!(a.shape(), b.shape());
    let square = |v: &[f32]| v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let (mut d, mut n, mut rows) = (0., 0., vec![]);
    for r in 0..a.shape().1 {
        let (x, y) = (a.row(0, r).unwrap(), b.row(0, r).unwrap());
        let gap: Vec<_> = x.iter().zip(&y).map(|(x, y)| x - y).collect();
        rows.push((square(&gap), square(&y), square(&x)));
        d += rows[r].0;
        n += rows[r].1;
    }
    let floor = n / rows.len() as f64 * 1e-4;
    let (mut worst, mut dead) = (0f64, 0);
    for &(d, y, x) in &rows {
        if y.max(x) < floor {
            dead += 1;
        } else {
            worst = worst.max((d / y).sqrt());
        }
    }
    if dead > 0 {
        println!("  ({dead} dead rows)");
    }
    ((d / n).sqrt(), worst)
}

fn clone(w: &Weights) -> Weights {
    let mut out = Weights::new();
    for (name, v) in &w.map {
        out.insert(name, v.clone()).unwrap();
    }
    out
}

/// The same weights as binary32, which holds them exactly.
fn decoded(w: &Weights) -> Weights {
    let mut out = clone(w);
    for v in out.map.values_mut() {
        if v.kind() == DType::Int8Rotated {
            let (k, n, _) = v.shape();
            let data = (0..n)
                .flat_map(|r| v.row(0, r).unwrap())
                .flat_map(f32::to_le_bytes);
            *v = Weight::new(DType::F32, k, n, 1, data.collect()).unwrap();
        }
    }
    out
}

fn update(d: &Config, b: Block, w: Weights, x: &[f32]) -> Vec<f32> {
    let mut s = Segment::new(d.clone(), vec![(b, w)]).unwrap();
    let y = s.decode(0, x).unwrap();
    y.iter().zip(x).map(|(y, x)| y - x).collect()
}

/// Apply `f` to the bytes of every matrix of one kind, or to one name.
fn edit(
    w: &Weights,
    pick: impl Fn(&str, &Weight) -> bool,
    f: impl Fn(&Weight) -> Weight,
) -> Weights {
    let mut out = clone(w);
    let mut hits = 0;
    for (name, v) in &mut out.map {
        if pick(name, v) {
            *v = f(v);
            hits += 1;
        }
    }
    assert!(hits > 0, "the planted error touched nothing");
    out
}

fn remake(w: &Weight, kind: DType, data: Vec<u8>) -> Weight {
    let (k, n, m) = w.shape();
    Weight::new(kind, k, n, m, data).unwrap()
}

fn unstep(w: &Weight, skip: usize) -> Weight {
    let stride = w.encoded().len() / w.shape().1;
    let rows = Rows {
        kind: w.kind(),
        k: w.shape().0,
        stride,
        data: w.encoded().to_vec(),
    };
    // The inverse of (head, step) -> (step, head) swaps the two counts.
    let mut data = rows.data[..skip * stride].to_vec();
    data.extend(rows.by_step(skip..w.shape().1, 3, 24).unwrap());
    remake(w, w.kind(), data)
}

fn planted(b: Block, w: &Weights) -> Vec<(&'static str, Weights)> {
    let rotated = |_: &str, v: &Weight| v.kind() == DType::Int8Rotated;
    let scales = |w: &Weight, by: i16| {
        let mut data = w.encoded().to_vec();
        for block in data.chunks_exact_mut(130) {
            let s = i16::from_le_bytes([block[0], block[1]]) + (by << 7);
            block[..2].copy_from_slice(&s.to_le_bytes());
        }
        remake(w, w.kind(), data)
    };
    let mut out = vec![
        (
            "missing rotation",
            edit(w, rotated, |w| {
                remake(w, DType::Int8Group, w.encoded().to_vec())
            }),
        ),
        (
            "factor 128 applied twice",
            edit(w, rotated, |w| scales(w, -7)),
        ),
        ("factor 128 left out", edit(w, rotated, |w| scales(w, 7))),
        (
            "scale of the next group",
            edit(w, rotated, |w| {
                let mut data = w.encoded().to_vec();
                let stride = data.len() / w.shape().1;
                for (row, old) in data
                    .chunks_exact_mut(stride)
                    .zip(w.encoded().chunks_exact(stride))
                {
                    for g in 0..stride / 130 {
                        let from = (g + 1) * 130 % stride;
                        row[g * 130..g * 130 + 2].copy_from_slice(&old[from..from + 2]);
                    }
                }
                remake(w, w.kind(), data)
            }),
        ),
    ];
    if b.mixer == MixerKind::Recurrent {
        for (label, name, skip) in [
            ("keys in file order", "attn_k.weight", 0),
            ("values in file order", "attn_v.weight", 0),
            ("write strengths in file order", "ssm_beta.weight", 0),
        ] {
            out.push((label, edit(w, |n, _| n == name, |w| unstep(w, skip))));
        }
        out.push((
            "convolution in file order",
            edit(
                w,
                |n, _| n == "ssm_conv1d.weight",
                |w| {
                    let stride = w.encoded().len() / w.shape().1;
                    let (q, k) = (3072, 9216);
                    let part = |a: usize, b: usize| {
                        unstep(
                            &Weight::new(
                                w.kind(),
                                4,
                                b - a,
                                1,
                                w.encoded()[a * stride..b * stride].to_vec(),
                            )
                            .unwrap(),
                            0,
                        )
                        .encoded()
                        .to_vec()
                    };
                    let mut data = w.encoded()[..q * stride].to_vec();
                    data.extend(part(q, q + k));
                    data.extend(part(q + k, w.shape().1));
                    remake(w, w.kind(), data)
                },
            ),
        ));
    }
    if b.ffn == Ffn::Routed {
        out.push((
            "swapped nibbles",
            edit(
                w,
                |_, v| v.kind() == DType::MxFp4,
                |w| {
                    let mut data = w.encoded().to_vec();
                    for block in data.chunks_exact_mut(17) {
                        for b in &mut block[1..] {
                            *b = b.rotate_left(4);
                        }
                    }
                    remake(w, w.kind(), data)
                },
            ),
        ));
        out.push((
            "nibbles in file order",
            edit(
                w,
                |_, v| v.kind() == DType::MxFp4,
                |w| {
                    let mut data = w.encoded().to_vec();
                    for b in data.chunks_exact_mut(17) {
                        let old: [u8; 16] = b[1..].try_into().unwrap();
                        let at = |j: usize| old[j % 16] >> (4 * (j / 16)) & 15;
                        for (i, v) in b[1..].iter_mut().enumerate() {
                            *v = at(2 * i) | at(2 * i + 1) << 4;
                        }
                    }
                    remake(w, w.kind(), data)
                },
            ),
        ));
    }
    out
}

#[test]
#[ignore = "requires the published IQ8R file and the public Nano MXFP4 GGUF"]
fn real_blocks_match_the_public_gguf() {
    let path = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let mut rad = if std::env::var_os("MOENET_RAD_UNPINNED").is_some() {
        Rad::open(&path("MOENET_RAD")).unwrap()
    } else {
        Rad::open_pinned(&path("MOENET_RAD"), NANO_IQ8R_SHA256).unwrap()
    };
    let mut gguf = Gguf::open(&path("MOENET_NANO_MX")).unwrap();
    // Optional: another file to hold against the same reference.
    let mut other_file =
        std::env::var_os("MOENET_NANO_OTHER").map(|p| Gguf::open(Path::new(&p)).unwrap());
    let family = Family::Nano;
    let budget = 4 << 30;
    // A short candidate list makes the sparse index choose within 16 rows.
    let d = Config {
        index_top_k: 6,
        capacity: 64,
        ..family.config()
    };
    let same = |a: &Weight, b: &Weight| {
        let (a, b) = (a.floats().unwrap(), b.floats().unwrap());
        assert_eq!(a.len(), b.len());
        let different = a.iter().zip(&b).filter(|(a, b)| a != b).count();
        (different, distance(&a, &b))
    };
    for name in ["output_norm.weight", "hc_head_read.weight"] {
        let g = gguf.load_tensor(name, budget).unwrap();
        println!("{name}: {:?}", same(&rad.global(family, name).unwrap(), &g));
    }
    let table = rad.global(family, "token_embd.weight").unwrap();
    let other = gguf.load_tensor("token_embd.weight", budget).unwrap();
    let mut x = vec![];
    for t in 0..16 {
        let id = [1, 1785, 21424, 3082, 1307, 2100, 50_017, 4999][t % 8] + 1031 * (t / 8);
        let row = table.row(0, id).unwrap();
        let near = distance(&other.row(0, id).unwrap(), &row);
        assert!(near < WEIGHT, "token {id}");
        x.extend(row.into_iter().flat_map(|v| [v; 3]));
    }
    drop((table, other));
    #[cfg(feature = "parallel")]
    let pool = crate::CpuPool::new(6).unwrap();
    #[cfg(feature = "parallel")]
    let run = |w: Weights, b: Block, x: &[f32]| pool.run(|| update(&d, b, w, x));
    #[cfg(not(feature = "parallel"))]
    let run = |w: Weights, b: Block, x: &[f32]| update(&d, b, w, x);

    for id in 0..5 {
        let b = family.block(id).unwrap();
        let g = gguf.load_block(id, budget).unwrap();
        let reference = run(clone(&g), b, &x);
        let next: Vec<_> = x.iter().zip(&reference).map(|(x, u)| x + u).collect();
        if id == 1 || id == 2 {
            x = next;
            continue;
        }
        let w = rad.load_block(family, id, budget).unwrap();
        println!("block {id}: {:?} {:?}", b.mixer, b.ffn);
        for (name, a) in &w.map {
            let b = g.get(name).unwrap();
            if a.kind() == DType::MxFp4 {
                assert!(a.encoded() == b.encoded(), "{name}");
                println!("  {name}: {} bytes equal", a.encoded().len());
            } else if a.kind() == DType::Int8Rotated {
                let (all, row) = compare(a, b);
                println!("  {name}: {all:.5}, worst row {row:.5}");
                assert!(all < WEIGHT && row < ROW, "{name}");
            } else if b.kind() == DType::Q8_0 {
                let (all, row) = compare(a, b);
                println!("  {name}: BF16 against Q8_0 {all:.5}, worst row {row:.5}");
                assert!(all < WEIGHT && row < ROW, "{name}");
            } else {
                let (n, e) = same(a, b);
                println!(
                    "  {name}: {n} of {} differ, {e:.1e} ({:?}, {:?})",
                    a.floats().unwrap().len(),
                    a.kind(),
                    b.kind()
                );
                let exact = name.ends_with("_mix.weight") || a.kind() == DType::BF16;
                assert!(e < 1e-6 && (n == 0 || !exact), "{name}");
            }
        }
        let twin = run(decoded(&w), b, &x);
        let y = run(clone(&w), b, &x);
        assert_eq!(y, run(clone(&w), b, &x), "a repeat must be identical");
        println!("  output: INT8 inputs against exact inputs {:.5}, against GGUF {:.5}, exact against GGUF {:.5}",
            distance(&y, &twin), distance(&y, &reference), distance(&twin, &reference));
        assert!(distance(&y, &twin) < OUTPUT && distance(&y, &reference) < OUTPUT);
        if b.mixer == MixerKind::Attention {
            // With a full candidate list no single choice can flip.
            let full = Config {
                index_top_k: 2048,
                ..d.clone()
            };
            let (y, g) = (
                update(&full, b, clone(&w), &x),
                update(&full, b, clone(&g), &x),
            );
            println!(
                "  output with every position attended: against GGUF {:.5}",
                distance(&y, &g)
            );
            assert!(distance(&y, &g) < OUTPUT);
        }
        if let Some(f) = &mut other_file {
            let y = run(f.load_block(id, budget).unwrap(), b, &x);
            println!("  the other file's output: {:.5}", distance(&y, &reference));
        }
        for (label, bad) in planted(b, &w) {
            let weights = w
                .map
                .keys()
                .map(|name| {
                    let (a, b) = (bad.get(name).unwrap(), g.get(name).unwrap());
                    if a.shape().2 > 1 {
                        compare_bank(a, b)
                    } else {
                        compare(a, b).0
                    }
                })
                .fold(0f64, f64::max);
            let mut s = Segment::new(d.clone(), vec![(b, bad)]).unwrap();
            #[cfg(feature = "parallel")]
            let y = pool.run(|| s.decode(0, &x));
            #[cfg(not(feature = "parallel"))]
            let y = s.decode(0, &x);
            let e = y.map_or(f64::INFINITY, |y| {
                let u: Vec<_> = y.iter().zip(&x).map(|(y, x)| y - x).collect();
                distance(&u, &reference)
            });
            println!("  planted: {label}: weights {weights:.3}, output {e:.3}");
            assert!(weights > WEIGHT && e > OUTPUT, "{label} was not found");
        }
        x = next;
    }
}

/// The first expert is enough to see a changed bank.
fn compare_bank(a: &Weight, b: &Weight) -> f64 {
    let (x, y) = (a.row(0, 0).unwrap(), b.row(0, 0).unwrap());
    distance(&x, &y)
}

/// The draft matrix approximates the output matrix, so a wrong reading of its
/// codes, scales or zero points shows up as lost agreement.
#[test]
#[ignore = "requires the published IQ8R file"]
fn real_two_bit_head_follows_the_output_matrix() {
    let path = std::env::var_os("MOENET_RAD").expect("MOENET_RAD");
    let mut rad = Rad::open(Path::new(&path)).unwrap();
    let full = rad.matrix("output.weight", 262_144, 3072).unwrap();
    let draft = rad.matrix("mtp.draft_head.weight", 262_144, 3072).unwrap();
    assert_eq!(
        (full.kind, draft.kind),
        (DType::Int8Group, DType::Uint2Group)
    );
    let cosine = |a: &[f32], b: &[f32]| {
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    };
    let (mut good, mut zero, mut high) = (0., 0., 0.);
    let rows = 256;
    for i in 0..rows {
        let r = i * 1021;
        let (a, b) = (full.take(r..r + 1).unwrap(), draft.take(r..r + 1).unwrap());
        let a = a.row(0, 0).unwrap();
        good += cosine(&b.row(0, 0).unwrap(), &a);
        let mut data = b.encoded().to_vec();
        data.chunks_exact_mut(35).for_each(|b| b[2] = 0);
        zero += cosine(&remake(&b, DType::Uint2Group, data).row(0, 0).unwrap(), &a);
        let mut data = b.encoded().to_vec();
        for b in data.chunks_exact_mut(35) {
            for v in &mut b[3..] {
                *v = (*v & 3) << 6 | (*v >> 2 & 3) << 4 | (*v >> 4 & 3) << 2 | *v >> 6;
            }
        }
        high += cosine(&remake(&b, DType::Uint2Group, data).row(0, 0).unwrap(), &a);
    }
    let n = f64::from(rows as u32);
    println!(
        "cosine {:.4}, without zero points {:.4}, high bits first {:.4}",
        good / n,
        zero / n,
        high / n
    );
    assert!(good / n > 0.8 && zero / n < 0.7 && high / n < 0.7);
}

#[test]
fn every_engine_tensor_has_a_source() {
    let d = Family::Nano.config();
    for id in 0..Family::Nano.blocks() {
        for t in d.shapes(Family::Nano.block(id).unwrap()).unwrap() {
            let by_mixer = ["attn_q", "attn_k", "attn_v", "attn_output"]
                .iter()
                .any(|n| t.name.strip_suffix(".weight") == Some(n));
            assert!(by_mixer != origin(t.name).is_some(), "{}", t.name);
        }
    }
}

/// Budgets and placements read the directory, uploads the tensors.
#[test]
#[ignore = "requires the published IQ8R file"]
fn real_directory_names_what_loading_returns() {
    let path = std::path::PathBuf::from(std::env::var_os("MOENET_RAD").expect("MOENET_RAD"));
    let family = Family::Nano;
    let mut file = Gguf::from_rad(Rad::open(&path).unwrap(), family).unwrap();
    assert!(Gguf::from_rad(Rad::open(&path).unwrap(), Family::Flash).is_err());
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let files = std::slice::from_ref(&file);
    let bytes = crate::load::segment_bytes(family, files, 0..family.blocks(), limits).unwrap();
    assert!(crate::load::segment_bytes(Family::Flash, files, 0..1, limits).is_err());
    println!("trunk and state: {bytes} bytes");
    for id in [0, 3, 4, 39] {
        let block = family.block(id).unwrap();
        for t in family.config().shapes(block).unwrap() {
            let name = format!("blk.{id}.{}", t.name);
            // The reader compares encoding and shape with the directory.
            let w = file.load_tensor(&name, u64::MAX).unwrap();
            assert_eq!(w.shape(), (t.k, t.n, t.m), "{name}");
            assert_eq!(w.encoded().len() as u64, file.tensor_bytes(&name).unwrap());
        }
    }
    for name in ["token_embd", "output", "output_norm", "hc_head_read"] {
        file.load_tensor(&format!("{name}.weight"), u64::MAX)
            .unwrap();
    }
}

/// Four tokens, two of them controls, and one rule.
fn small_vocabulary() -> Vec<u8> {
    let mut b = vec![0u8; HEADER as usize];
    b[..4].copy_from_slice(&MAGIC.to_le_bytes());
    b[4] = 2;
    let names = [0u64, 2, 4, 6];
    let strings = b"a\0b\0c\0d\0";
    let (text, info) = (HEADER, HEADER + 8);
    let tables = info + 128;
    for (i, v) in [(6, text), (7, 8), (16, info), (17, 128 + 32 + 4 + 8)] {
        b[8 + 8 * i..16 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    b.extend(strings);
    let mut v = vec![0u8; 128];
    for (at, x) in [
        (0, 1u32),
        (4, 4),
        (8, 1),
        (12, 3),
        (56, 1),
        (60, 2),
        (64, 2),
        (68, 11),
        (80, 1),
    ] {
        v[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }
    for (at, x) in [(16, tables), (32, tables + 32), (40, tables + 36)] {
        v[at..at + 8].copy_from_slice(&x.to_le_bytes());
    }
    b.extend(v);
    b.extend(names.iter().flat_map(|v| v.to_le_bytes()));
    b.extend([3, 3, 1, 1]);
    b.extend([2u32, 3].iter().flat_map(|v| v.to_le_bytes()));
    b
}

#[test]
fn a_vocabulary_keeps_its_order_and_refuses_damage() {
    let good = small_vocabulary();
    let load = |b: &[u8]| vocabulary(Cursor::new(b.to_vec()), 4, 2, 1);
    let v = load(&good).unwrap();
    assert_eq!(v.tokens, ["a", "b", "c", "d"]);
    assert_eq!(v.merges, [[2, 3]]);
    let info = HEADER as usize + 8;
    let tables = info + 128;
    for (at, bit) in [
        (0, 1),            // magic
        (info, 2),         // version
        (info + 4, 1),     // size
        (info + 12, 1),    // family
        (info + 60, 1),    // end token
        (info + 80, 1),    // start token not inserted
        (info + 17, 0x40), // table outside the section
        (tables + 1, 1),   // name outside the strings
        (tables + 32, 2),  // control token layout
        (tables + 36, 4),  // rule outside the vocabulary
    ] {
        let mut bad = good.clone();
        bad[at] ^= bit;
        assert!(load(&bad).is_err(), "byte {at}");
    }
    for n in [0, 100, info + 50, good.len() - 1] {
        assert!(load(&good[..n]).is_err(), "{n} bytes");
    }
}

#[test]
#[ignore = "requires the published IQ8R file and the public Nano MXFP4 GGUF"]
fn real_vocabulary_equals_the_public_gguf() {
    let path = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let open = |name| crate::tokenizer::Tokenizer::open(&path(name)).unwrap();
    assert!(open("MOENET_RAD") == open("MOENET_NANO_MX"));
}

/// Every tensor of both drafters, the MTP one against its own GGUF. Unrotated
/// values are the same bytes, calibrated rows differ by their rounding only.
#[test]
#[ignore = "requires the published IQ8R file and the calibrated Nano MTP GGUF"]
fn real_drafters_have_the_known_tensors() {
    let path = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let family = Family::Nano;
    let mut file = Gguf::from_rad(Rad::open(&path("MOENET_RAD")).unwrap(), family).unwrap();
    let mut other = Gguf::open(&path("MOENET_MTP")).unwrap();
    let mut mtp = file.mtp().unwrap();
    assert!(mtp.blocks().eq([family.blocks()]));
    assert!(mtp.mtp().is_ok() && other.mtp().is_err());
    let names: Vec<_> = mtp.tensor_names().map(str::to_owned).collect();
    assert!(other.tensor_names().eq(names.iter().map(String::as_str)));
    let (mut same, mut rounded) = (0, 0);
    for name in &names {
        let (a, b) = (
            mtp.load_tensor(name, u64::MAX).unwrap(),
            other.load_tensor(name, u64::MAX).unwrap(),
        );
        assert_eq!(a.shape(), b.shape(), "{name}");
        let (_, n, m) = a.shape();
        let mut worst = 0f64;
        for (row, id) in [(0, 0), (n / 2, m / 2), (n - 1, m - 1)] {
            worst = worst.max(distance(&a.row(id, row).unwrap(), &b.row(id, row).unwrap()));
        }
        if matches!(a.kind(), DType::Int8Rotated | DType::Int8Group) {
            assert!(worst > 0. && worst < 0.03, "{name}: {worst}");
            rounded += 1;
        } else if b.kind() == DType::Q8_0 {
            assert!(worst < 0.03, "{name}: {worst}");
            rounded += 1;
        } else {
            assert_eq!(worst, 0., "{name}");
            same += 1;
        }
    }
    println!("MTP: {same} tensors with equal values, {rounded} within rounding");
    let list = file.dflash_listing().unwrap();
    assert_eq!(list.len(), 6 + 5 * 14);
    for (name, (kind, shape)) in list {
        let w = file.dflash(&name).unwrap();
        let (k, n, m) = w.shape();
        assert_eq!(k * n * m, shape.iter().product::<usize>(), "{name}");
        assert_eq!(w.kind(), kind, "{name}");
    }
}
