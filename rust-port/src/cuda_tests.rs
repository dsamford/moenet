//! CUDA product differentials use the ordinary CPU Weight::linear path.
//! Run only on an idle device, with MOENET_CUDA_DEVICE set if not zero.
use super::{expert_validate, Bank, Cuda};
use crate::{
    execution::Executor,
    expert_wire::{Job, Profile, Session},
    math::{act, ggml_act},
    weights::{DType, Weight},
    Family, Pool, Result, Weights,
};
use std::{collections::BTreeMap, sync::Arc};

fn session(family: Family, profile: Profile) -> Session {
    Session {
        family,
        profile,
        digest: [0xc5; 32],
        epoch: 7,
    }
}

#[test]
fn full_wave_can_reuse_nonadjacent_experts_before_eviction() {
    let jobs = [0, 511, 0, 511, 64, 0, 63, 64, 511].map(|id| Job { row: 0, id });
    assert!(super::wave_size(&jobs, 0).is_err());
    for (i, want) in [1, 4, 6, 9, 9, 9, 9, 9, 9].into_iter().enumerate() {
        assert_eq!(super::wave_size(&jobs, i + 1).unwrap(), want);
    }
}

#[test]
fn grouping_is_stable_and_preserves_slot_order() {
    let jobs = [
        (0, 510),
        (0, 3),
        (1, 3),
        (1, 510),
        (2, 3),
        (2, 101),
        (3, 510),
    ]
    .map(|(row, id)| Job { row, id });
    assert!(!super::has_reuse(&jobs[..2]));
    assert!(super::has_reuse(&jobs));
    assert_eq!(
        super::group_order(&jobs),
        [(0, 1), (1, 2), (2, 4), (2, 5), (0, 0), (1, 3), (3, 6)]
    );
}

struct Denied(Session);
impl Executor for Denied {
    fn session(&self) -> Session {
        self.0
    }
    fn execute(&self, _: usize, _: &[Job], _: &[f32]) -> Result<Vec<f32>> {
        panic!("admission must not execute a product")
    }
}

#[test]
fn deny_unowned_experts_and_incompatible_arithmetic_before_launch() {
    for family in [Family::Nano, Family::Flash] {
        let d = family.config();
        let s = session(family, Profile::Ggml);
        let b = family.routed()[0];
        let banks = BTreeMap::from([(
            b,
            Bank {
                weights: Weights::new(),
                allowed: vec![1, 511],
            },
        )]);
        for dtype in [DType::Q8_0, DType::F16] {
            assert!(super::geometry(s, dtype).is_err());
            assert!(super::geometry(session(family, Profile::Cpu), dtype).is_err());
            assert!(super::geometry(session(family, Profile::Cuda), dtype).is_ok());
        }
        let input = vec![0.; d.latent];
        let j = Job { row: 0, id: 511 };
        assert!(expert_validate(s, &banks, b, &[j], &input).is_ok());
        for invalid in [
            Job { row: 0, id: 2 },
            Job { row: 1, id: 1 },
            Job { row: 0, id: 512 },
        ] {
            assert!(expert_validate(s, &banks, b, &[invalid], &input).is_err());
        }
        assert!(expert_validate(s, &banks, b, &[j, j], &input).is_err());
        assert!(expert_validate(s, &banks, family.routed()[1], &[j], &input).is_err());
        let pool = Pool::whole(512)
            .unwrap()
            .on(0, Arc::new(Denied(s)))
            .unwrap();
        assert!(pool.validate_execution(&d, b, true, false).is_ok());
        assert!(pool.validate_execution(&d, b, false, false).is_err());
        assert!(pool.validate_execution(&d, b, true, true).is_err());
        let native = Pool::whole(512)
            .unwrap()
            .on(0, Arc::new(Denied(session(family, Profile::Cuda))))
            .unwrap();
        for ggml in [false, true] {
            assert!(native.validate_execution(&d, b, ggml, false).is_err());
        }
    }
}

fn matrix(len: usize, mut seed: u32) -> Vec<u8> {
    let mut bytes = vec![0; len];
    for (i, b) in bytes.chunks_exact_mut(17).enumerate() {
        // Opposite parities use different exponents. Include both
        // subnormal scales and every signed code in each nibble.
        b[0] = match i % 37 {
            0 => 0,
            1 => 1,
            _ => 116 + (seed % 7) as u8 + (i % 2) as u8,
        };
        for (j, q) in b[1..].iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *q = if i.is_multiple_of(11) {
                (j | ((15 - j) << 4)) as u8
            } else {
                (seed >> 24) as u8
            };
        }
    }
    bytes
}

fn inputs(k: usize) -> Vec<f32> {
    (0..4 * k)
        .map(|i| {
            let unit = ((i * 97 + 43) % 251) as f32 / 125. - 1.;
            match i / k {
                0 => {
                    unit * if (i / 32).is_multiple_of(2) {
                        2.75
                    } else {
                        0.125
                    }
                }
                1 => unit / 64.,
                2 => unit * f32::MIN_POSITIVE,
                _ => {
                    if i.is_multiple_of(2) {
                        -0.
                    } else {
                        0.
                    }
                }
            }
        })
        .collect()
}

#[test]
#[ignore = "requires a native SM61+ CUDA device and available VRAM"]
fn native_pair_matches_cpu_packing() {
    let ordinal = std::env::var("MOENET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<u32>()
        .unwrap();
    let mode = Profile::Cuda as u32;
    for family in [Family::Nano, Family::Flash] {
        let d = family.config();
        let (k, n) = (d.latent, d.expert_width);
        let block = family.routed()[0];
        let size = k / 32 * 17 * n;
        let raw = vec![
            (matrix(size, 27), matrix(size, 37)),
            (matrix(size, 81), matrix(size, 93)),
        ];
        let worker = Cuda::fixture(session(family, Profile::Cuda), ordinal, block, raw).unwrap();
        let latent = inputs(k);
        let jobs = [
            (1, 1),
            (2, 0),
            (3, 1),
            (0, 0),
            (2, 1),
            (1, 0),
            (0, 1),
            (3, 0),
        ]
        .map(|(row, id)| Job { row, id });
        let executed = worker.execute(block, &jobs, &latent).unwrap();
        let state = worker.state.lock().unwrap();
        let bad_row = [(&state.memory, 0, size, latent.len() / k)];
        assert!(state
            .gpu
            .pair(moenet_cuda_driver::Format::MxFp4, &bad_row, k, n, &latent)
            .is_err());
        let unaligned = [(&state.memory, 1, 0, 0)];
        assert!(state
            .gpu
            .pair(moenet_cuda_driver::Format::Q8, &unaligned, k, n, &latent)
            .is_err());
        assert!(state
            .gpu
            .pair(moenet_cuda_driver::Format::F16, &unaligned, k, n, &latent)
            .is_err());
        // Compare an actual worker batch and a full 160-job scratch
        // allocation. Both use repeated, nonmonotonic expert addresses.
        for count in [jobs.len(), 160] {
            let mut up = Vec::new();
            let mut down = Vec::new();
            let mut pairs = Vec::new();
            let mut input = Vec::new();
            for j in jobs.iter().cycle().take(count) {
                // Fixture preloads experts consecutively at slots 0 and 1.
                let off = j.id as usize * 2 * size;
                up.push((&state.memory, off, up.len()));
                down.push((&state.memory, off + size, down.len()));
                pairs.push((&state.memory, off, off + size, j.row));
                input.extend_from_slice(&latent[j.row * k..(j.row + 1) * k]);
            }
            let (q, d) = crate::weights::quantize(&input).unwrap();
            let h = state.gpu.project(&up, k, n, &q, &d, mode).unwrap();
            let (a, b) = crate::weights::quantize(&h).unwrap();
            let expected = state.gpu.project(&down, n, k, &a, &b, mode).unwrap();
            let actual = if count == jobs.len() {
                executed.clone()
            } else {
                state
                    .gpu
                    .pair(moenet_cuda_driver::Format::MxFp4, &pairs, k, n, &latent)
                    .unwrap()
            };
            assert_eq!(actual.len(), k * count);
            assert_eq!(actual.len(), expected.len());
            assert!(expected.iter().any(|&y| y != 0.));
            for (i, (&x, y)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{family:?} count={count} element={i}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a native SM80+ CUDA device and available VRAM"]
fn tensor_fragments_match_direct_across_scattered_rows_and_partial_groups() {
    use super::Kernel;
    let ordinal = std::env::var("MOENET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    for family in [Family::Nano, Family::Flash] {
        let c = family.config();
        let k = c.latent;
        let size = k / 32 * 17 * c.expert_width;
        let block = family.routed()[0];
        let raw = vec![
            (matrix(size, 9), matrix(size, 123)),
            (matrix(size, 8), matrix(size, 425)),
        ];
        let x = inputs(k).repeat(4);
        let jobs: Vec<_> = (0..16)
            .flat_map(|row| {
                [
                    Job {
                        row,
                        id: (row % 2) as u32,
                    },
                    Job {
                        row,
                        id: 1 - (row % 2) as u32,
                    },
                ]
            })
            .collect();
        for p in [Profile::Cuda, Profile::Ggml] {
            let s = session(family, p);
            let direct = Cuda::fixture(s, ordinal, block, raw.clone()).unwrap();
            let grouped = Cuda::fixture_with_kernel(
                s,
                ordinal,
                block,
                raw.clone(),
                DType::MxFp4,
                Kernel::Grouped,
            )
            .unwrap();
            let mut count = 0;
            let mut tiles = 0;
            for take in [1, 2, 3, 5, 15, 17, 31, 32] {
                let batch = &jobs[..take];
                let expected = direct.execute(block, batch, &x).unwrap();
                let actual = grouped.execute(block, batch, &x).unwrap();
                assert_eq!(actual.len(), k * take);
                for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{family:?} profile={} take={take} element={i}",
                        p as u32
                    );
                }
                count += take;
                let width = if p == Profile::Ggml { 2 } else { 8 };
                tiles += (0..2)
                    .map(|id| batch.iter().filter(|j| j.id == id).count().div_ceil(width))
                    .sum::<usize>();
            }
            let stats = grouped.stats().unwrap();
            assert_eq!(stats.mma_jobs, count as u64);
            assert_eq!(stats.groups, tiles as u64);
            assert_eq!(stats.uploads, 2);
            let state = grouped.state.lock().unwrap();
            let group = |jobs| moenet_cuda_driver::Group {
                buffer: &state.memory,
                up: 0,
                down: size,
                jobs,
            };
            for invalid in [
                &[][..],
                &[(0, 0), (1, 0)],
                &[(0, 1)],
                &[(16, 0)],
                &[(0, usize::MAX)],
            ] {
                assert!(state
                    .gpu
                    .grouped_pair(
                        moenet_cuda_driver::Format::MxFp4,
                        &[group(invalid)],
                        k,
                        c.expert_width,
                        &x
                    )
                    .is_err());
            }
            let (codes, steps) = super::encode(&x, Profile::Ggml).unwrap();
            assert!(state
                .gpu
                .grouped_ggml(
                    &[group(&[(0, 0), (1, 1), (2, 2)])],
                    k,
                    c.expert_width,
                    &codes,
                    &steps
                )
                .is_err());
        }
    }
}

#[test]
#[ignore = "requires a native SM61+ CUDA device and available VRAM"]
fn native_products() {
    let ordinal = std::env::var("MOENET_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<u32>()
        .unwrap();
    let jobs =
        [(0, 1), (1, 1), (2, 0), (3, 1), (1, 0), (0, 0), (3, 0)].map(|(row, id)| Job { row, id });
    for family in [Family::Nano, Family::Flash] {
        let block = family.routed()[0];
        let d = family.config();
        let (k, n) = (d.latent, d.expert_width);
        let size = k / 32 * 17 * n;
        let raw = vec![
            (matrix(size, 17), matrix(size, 91)),
            (matrix(size, 311), matrix(size, 402)),
        ];
        let input = inputs(k);
        for profile in [Profile::Cpu, Profile::Ggml] {
            let worker =
                Cuda::fixture(session(family, profile), ordinal, block, raw.clone()).unwrap();
            // A bad grant cannot advance the worker or poison valid work.
            assert!(worker
                .execute(block, &[Job { row: 0, id: 2 }], &input)
                .is_err());
            assert_eq!(worker.stats().unwrap().jobs, 0);
            let actual = worker.execute(block, &jobs, &input).unwrap();
            assert_eq!(actual.len(), jobs.len() * k);
            let ggml = profile == Profile::Ggml;
            let reference = raw
                .iter()
                .map(|(u, v)| {
                    let mut up = Weight::new(DType::MxFp4, k, n, 1, u.clone()).unwrap();
                    let mut down = Weight::new(DType::MxFp4, n, k, 1, v.clone()).unwrap();
                    up.ggml = ggml;
                    down.ggml = ggml;
                    (up, down)
                })
                .collect::<Vec<_>>();
            for (slot, j) in jobs.iter().enumerate() {
                let (up, down) = &reference[j.id as usize];
                let x = &input[j.row * k..(j.row + 1) * k];
                let mut h = up.linear(x, 0, false).unwrap();
                if ggml {
                    ggml_act(&mut h, 16.).unwrap()
                } else {
                    act(&mut h, 16.).unwrap()
                }
                let expected = down.linear(&h, 0, false).unwrap();
                if j.row < 2 {
                    assert!(expected.iter().any(|&y| y != 0.))
                }
                for (col, &y) in expected.iter().enumerate() {
                    assert_eq!(
                        actual[slot * k + col].to_bits(),
                        y.to_bits(),
                        "{family:?} ggml={ggml} slot={slot} col={col}"
                    );
                }
            }
            let stats = worker.stats().unwrap();
            assert_eq!(stats.uploads, 2);
            assert_eq!(stats.jobs, jobs.len() as u64);
            assert_eq!(stats.waves, 1);
            eprintln!(
                "{family:?} ggml={ggml} matched {} product values on {}",
                actual.len(),
                worker.device_name().unwrap()
            );
        }
    }
}
