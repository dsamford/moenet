//! Differential vectors for both input widths of each expert pair. Each
//! matrix uses four distinct output channels to keep the portable test small.
use super::{f32_to_half, half_to_f32, row_bytes, DType, LatentRow, Weight};

fn activation(i: usize) -> f32 {
    // Alternate rounding ties for the codes and the stored Q8 activation
    // scale, zero and subnormal scales, and non-power-of-two reciprocals.
    let steps = [
        1.,
        1. + 1. / 2048.,
        1. + 3. / 2048.,
        0.,
        1. / 16_777_216.,
        0.0017,
        0.137,
    ];
    let value = match i % 32 {
        j @ 0..=5 => [-127., 127., -0., 0.5, -1.5, 2.5][j],
        _ => ((i * 7919 % 32375) as f32 - 16187.) / 128.,
    };
    value * steps[(i / 32) % steps.len()]
}

fn seed(i: usize) -> u16 {
    ((i as u32).wrapping_mul(0x9e37_79b1).wrapping_add(0x23b38) >> 16) as u16
}

fn half(i: usize) -> u16 {
    match i {
        0..=5 => [1, 0x8001, 0x8000, 0x03ff, 0x8400, 0x3c01][i],
        _ => 0x1c00 + (seed(i) & 0x8fff),
    }
}

fn matrix(kind: DType, k: usize) -> Weight {
    let mut bytes = Vec::new();
    match kind {
        DType::F16 => bytes.extend((0..4 * k).flat_map(|i| half(i).to_le_bytes())),
        DType::Q8_0 => {
            for b in 0..4 * k / 32 {
                let scale = if b == 0 { 1 } else { 0x800 + seed(b) % 0xc00 };
                bytes.extend(scale.to_le_bytes());
                bytes.extend([0x80, 0x7f]);
                bytes.extend((2..32).map(|j| seed(b * 32 + j) as u8));
            }
        }
        _ => unreachable!(),
    }
    Weight::new(kind, k, 4, 1, bytes).unwrap()
}

fn check(kind: DType, k: usize, cpu: [u32; 4], ggml: [u32; 4]) {
    let x: Vec<_> = (0..k).map(activation).collect();
    let mut w = matrix(kind, k);
    let input = LatentRow::new(&x);
    for (profile, expected) in [(false, cpu), (true, ggml)] {
        w.ggml = profile;
        let up = input.project(&w, 0, false).unwrap();
        let down = w.linear(&x, 0, false).unwrap();
        for result in [up, down] {
            let bits: Vec<_> = result.into_iter().map(f32::to_bits).collect();
            assert_eq!(bits, expected, "{kind:?} k={k} ggml={profile}");
        }
    }
}

// First vector: independent binary64 accumulation of moenet_cpu.cpp's
// dot_row formula with binary32 step, reciprocal and code rounding and
// Python struct 'e' weight conversion. Second vector: b13735 moenet-cpu.dll
// (SHA256 b7f33200c1d75d4c1e54feefd9cf7b18dc5d15458e4a201d9c271d956ad2e26b)
// ggml_get_type_traits_cpu(kind)->vec_dot, with its from_float for Q8_0.
#[test]
fn nano_and_flash_fp16_projections() {
    check(
        DType::F16,
        768,
        [0x42f44b6a, 0x4222af6a, 0x428c3ad1, 0x423de4c8],
        [0x42f44b6a, 0x4222af6a, 0x428c3ad0, 0x423de4c8],
    );
    check(
        DType::F16,
        4096,
        [0x41ac824a, 0xc28bf6e5, 0xc1884a54, 0xc27cca08],
        [0x41ac8243, 0xc28bf6e3, 0xc1884a50, 0xc27cca02],
    );
    check(
        DType::F16,
        1536,
        [0x42cbd8a1, 0x41746c3e, 0xc239a62a, 0xc27dfffb],
        [0x42cbd8a0, 0x41746c40, 0xc239a62a, 0xc27dfff9],
    );
    check(
        DType::F16,
        7168,
        [0x42cc2370, 0x41e2ac83, 0x4205b984, 0x42099112],
        [0x42cc236a, 0x41e2ac82, 0x4205b98b, 0x42099110],
    );
}

#[test]
fn nano_and_flash_q8_0_projections() {
    check(
        DType::Q8_0,
        768,
        [0x434cbdd4, 0x42a38394, 0x4329cd9d, 0x42c185e5],
        [0x434cc46b, 0x42a38368, 0x4329d21f, 0x42c182f0],
    );
    check(
        DType::Q8_0,
        4096,
        [0x44447daf, 0x44431937, 0x44465c22, 0x444d6e6a],
        [0x44447e6f, 0x44431c85, 0x444657d7, 0x444d6d13],
    );
    check(
        DType::Q8_0,
        1536,
        [0x43a64e7e, 0x43801ebf, 0x437a5e22, 0x439c9cd9],
        [0x43a651c3, 0x4380207c, 0x437a5c0f, 0x439c9f46],
    );
    check(
        DType::Q8_0,
        7168,
        [0x44aa042a, 0x44993d43, 0x449faa9d, 0x44b91af2],
        [0x44aa0677, 0x44993c24, 0x449faa1d, 0x44b91af9],
    );
}

#[test]
fn ggml_fp16_reduction_and_tails() {
    // Two cancellation witnesses distinguish both AVX/F16C reduction
    // stages from F32. The DLL's F16 dot consumes unrounded F32 inputs.
    let mut w = Weight::new(DType::F16, 32, 1, 1, 0x3c00u16.to_le_bytes().repeat(32)).unwrap();
    w.ggml = true;
    for (stride, expected) in [(8, 0f32), (1, 1f32)] {
        let mut x = [0.; 32];
        x[0] = 16_777_216.;
        x[stride] = 1.;
        x[2 * stride] = -16_777_216.;
        assert_eq!(
            w.linear(&x, 0, false).unwrap()[0].to_bits(),
            expected.to_bits()
        );
    }
    for (k, expected) in [
        (7, 0x4025989a),
        (8, 0x403ed64b),
        (15, 0x40c963cb),
        (24, 0x411dbbe1),
        (31, 0x4170fbd6),
        (41, 0x41774dd5),
        (63, 0x4193c241),
        (95, 0x4244de5d),
    ] {
        let mut w = matrix(DType::F16, k);
        w.ggml = true;
        let x: Vec<_> = (0..k).map(activation).collect();
        assert_eq!(
            w.linear(&x, 0, false).unwrap()[0].to_bits(),
            expected,
            "k={k}"
        );
    }
}

#[test]
fn half_midpoints_round_to_even_on_both_sides_of_zero() {
    for lo in 0u16..0x7bff {
        let mid = (half_to_f32(lo) + half_to_f32(lo + 1)) * 0.5;
        let even = lo + (lo & 1);
        for (v, bits) in [(mid.next_down(), lo), (mid, even), (mid.next_up(), lo + 1)] {
            assert_eq!(f32_to_half(v), bits);
            assert_eq!(f32_to_half(-v), bits | 0x8000);
        }
    }
    assert_eq!(half_to_f32(0x8000).to_bits(), (-0f32).to_bits());
    assert_eq!(f32_to_half(65520.), 0x7c00);
    assert_eq!(f32_to_half(-65520.), 0xfc00);
}

#[test]
fn shared_expert_input_is_exactly_one_row_even_for_ggml_codes() {
    let input = LatentRow::new(&[0.; 64]);
    for kind in [DType::F16, DType::Q8_0, DType::MxFp4] {
        let mut w = Weight::new(kind, 32, 1, 1, vec![0; row_bytes(kind, 32).unwrap()]).unwrap();
        w.ggml = true;
        assert!(input.project(&w, 0, false).is_err());
        assert_eq!(w.linear(input.x, 0, false).unwrap().len(), 2);
    }
    assert!(input.ggml.get().is_none());
}
