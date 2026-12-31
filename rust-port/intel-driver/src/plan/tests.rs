use super::*;

fn parse(line: &str) -> Result<Case> {
    Case::parse(
        &line
            .split_whitespace()
            .map(OsString::from)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn cuda_fixture_bounds_and_sizes() {
    for (name, mx, q8, fp) in [
        ("nano", 3_342_336, 6_684_672, 12_582_912),
        ("flash", 11_698_176, 23_396_352, 44_040_192),
    ] {
        let c = parse(&format!("{name} matrix 16 10 512 3 in out")).unwrap();
        assert_eq!((c.jobs(), c.pair(), c.device), (160, mx, 0));
        let c = parse(&format!("{name} direct 1 1 1 1 in out 2 q8_0")).unwrap();
        assert_eq!((c.jobs(), c.pair(), c.device), (1, q8, 2));
        assert!(!c.is_f16());
        let c = parse(&format!("{name} matrix 16 10 512 2 in out 1 f16")).unwrap();
        assert_eq!((c.jobs(), c.pair(), c.device), (160, fp, 1));
        assert!(c.is_f16());
    }
    for bad in [
        "flash matrix 1 1 1 1 in out 0 bf16",
        "nano matrix 1 1 1 1 in out 65536",
        "nano matrix 17 1 1 1 in out",
        "flash direct 1 3 2 2 in out",
        "nano direct 1 1 1 1 in in",
        "flash wire 1 1 1 1 in out",
        "nano matrix 1 1 513 1 in out",
    ] {
        assert!(parse(bad).is_err(), "{bad}")
    }
}

#[test]
fn f16_split_bank_keeps_original_slots_at_last_local_pair() {
    let c = parse("flash matrix 3 2 512 1 in out 0 f16").unwrap();
    let ids = [47, 48, 48, 511, 511, 48];
    let plan = Plan::make(&c, &ids, usize::MAX).unwrap();
    assert_eq!(plan.per_bank, 48);
    assert_eq!(plan.width, 4);
    assert_eq!(
        plan.spans.iter().map(|s| s.bank).collect::<Vec<_>>(),
        [0, 1, 10]
    );
    assert_eq!(&plan.records[0][..3], &[47, 1, 0]);
    assert_eq!(&plan.records[1][..6], &[0, 3, 1, 2, 5, 5]);
    assert_eq!(&plan.records[2][..6], &[31, 2, 3, 4, 4, 4]);
    // Exact last byte of either projection is inside a bank of 48 pairs.
    for (k, n) in [(c.k, c.n), (c.n, c.k)] {
        let final_row = (2 * 47 + 1) * n + (n - 1);
        let high_lane_last_column = k - 32 + 15 + 16;
        assert_eq!(
            (final_row * k + high_lane_last_column + 1) * 2,
            c.pair() * plan.per_bank
        );
    }
}

#[test]
fn span_rebases_are_exact_for_every_repeat_count() {
    for mode in ["direct", "matrix"] {
        for rows in 1..=16 {
            let c = parse(&format!("flash {mode} {rows} 10 10 1 in out 0 q8_0")).unwrap();
            let ids: Vec<_> = (0..c.jobs())
                .map(|i| ((i / c.used + i % c.used) % c.experts) as u32)
                .collect();
            for limit in [1, 3, 10] {
                let p = Plan::make(&c, &ids, limit * c.pair()).unwrap();
                let width = if mode == "direct" {
                    1
                } else {
                    match rows {
                        1 => 1,
                        2 => 2,
                        3 | 4 => 4,
                        _ => 8,
                    }
                };
                assert_eq!(p.width, width);
                assert_eq!(p.bytes().len(), p.records.len() * 40);
                let mut seen = vec![false; c.jobs()];
                let mut first = 0;
                for s in p.spans {
                    assert_eq!(s.first, first);
                    first += s.count;
                    for &[local, valid, slots @ ..] in &p.records[s.first..first] {
                        assert!((local as usize) < limit);
                        let expert = s.bank * limit + local as usize;
                        let n = valid as usize;
                        assert!((1..=width).contains(&n));
                        for &slot in &slots[..n] {
                            assert_eq!(ids[slot as usize] as usize, expert);
                            assert!(!std::mem::replace(&mut seen[slot as usize], true))
                        }
                        assert!(slots[n..].iter().all(|i| *i == slots[n - 1]));
                    }
                }
                assert_eq!(first, p.records.len());
                assert!(seen.into_iter().all(|x| x))
            }
        }
    }
}

#[test]
fn sparse_banks_and_invalid_routes() {
    let c = parse("nano matrix 2 2 512 1 in out").unwrap();
    let ids = [511, 0, 0, 511];
    let p = Plan::make(&c, &ids, 3 * c.pair()).unwrap();
    assert_eq!(p.spans.iter().map(|s| s.bank).collect::<Vec<_>>(), [0, 170]);
    assert_eq!(&p.records[1][..4], &[1, 2, 0, 3]);
    assert!(Plan::make(&c, &ids, c.pair() - 1).is_err());
    for bad in [&[1, 1, 2, 3][..], &[1, 512, 3, 1], &[0, 1, 2]] {
        assert!(Plan::make(&c, bad, c.pair()).is_err())
    }
}

#[test]
fn file_layout_checks_before_gpu_open() {
    use std::io::Write;
    let mut c = parse("nano direct 1 1 1 1 in out").unwrap();
    c.input = std::env::current_exe()
        .unwrap()
        .with_extension(format!("{}.fixture", std::process::id()));
    let mut f = File::create_new(&c.input).unwrap();
    f.seek(SeekFrom::Start(c.pair() as u64)).unwrap();
    f.write_all(&[0; 4 * 769]).unwrap();
    let (mut bank, x, ids) = c.read().unwrap();
    assert_eq!(bank.stream_position().unwrap(), 0);
    assert_eq!(x.len(), 4 * c.k);
    assert_eq!(ids, [0]);
    drop(bank);
    f.seek(SeekFrom::Start(c.pair() as u64)).unwrap();
    f.write_all(&f32::INFINITY.to_le_bytes()).unwrap();
    assert_eq!(c.read().unwrap_err(), "nonfinite latent");
    f.seek(SeekFrom::End(0)).unwrap();
    f.write_all(&[0]).unwrap();
    assert_eq!(c.read().unwrap_err(), "wrong fixture length");
    drop(f);
    std::fs::remove_file(c.input).unwrap();
}
