use super::*;
fn parse(line: &str) -> Result<Case, String> {
    Case::parse(
        &line
            .split_whitespace()
            .map(OsString::from)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn matches_cuda_fixture_pair_sizes() {
    for (family, k, n, sizes) in [
        ("nano", 768, 4096, [3_342_336, 6_684_672, 12_582_912]),
        ("flash", 1536, 7168, [11_698_176, 23_396_352, 44_040_192]),
    ] {
        for (dtype, pair) in ["mxfp4", "q8_0", "f16"].into_iter().zip(sizes) {
            let c = parse(&format!("{family} matrix 16 10 512 20 in out 0 {dtype}")).unwrap();
            assert_eq!((c.k, c.n, c.jobs(), c.repeats), (k, n, 160, 20));
            assert_eq!(c.bank_bytes(), 512 * pair);
            assert_eq!(c.output, PathBuf::from("out"));
        }
    }
}

#[test]
fn rejects_unsupported_dispatches() {
    assert_eq!(
        parse("flash direct 1 1 1 1 in out").unwrap().dtype,
        Dtype::MxFp4
    );
    for bad in [
        "nano wire 1 1 1 1 in out",
        "nano direct 17 1 1 1 in out",
        "flash matrix 8 11 12 2 in out",
        "nano direct 1 2 1 3 in out",
        "nano matrix 1 1 513 3 in out",
        "nano matrix 1 1 1 0 in out",
        "nano matrix 1 1 1 3 in in",
        "nano matrix 1 1 1 3 in out 1 f16",
        "nano matrix 1 1 1 3 in out 0 q4",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn fixture_tail_rewinds_and_rejects_nonfinite_or_trailing_bytes() {
    use std::io::Write;
    let mut c = parse("nano direct 1 2 2 1 in out").unwrap();
    // Stay inside Cargo's test build directory, even on Windows.
    c.input = std::env::current_exe()
        .unwrap()
        .with_extension(format!("{}.fixture", std::process::id()));
    let mut f = File::create_new(&c.input).unwrap();
    f.seek(SeekFrom::Start(c.bank_bytes() as u64)).unwrap();
    f.write_all(&[0; 768 * 4]).unwrap();
    f.write_all(&[1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    let (mut bank, x, ids) = c.read().unwrap();
    assert_eq!(bank.stream_position().unwrap(), 0);
    assert_eq!(x, vec![0; 768 * 4]);
    assert_eq!(ids, [1, 0]);
    drop(bank);
    f.seek(SeekFrom::Start(c.bank_bytes() as u64)).unwrap();
    f.write_all(&f32::NAN.to_le_bytes()).unwrap();
    assert_eq!(c.read().unwrap_err(), "nonfinite latent");
    f.seek(SeekFrom::End(0)).unwrap();
    f.write_all(&[0]).unwrap();
    assert_eq!(c.read().unwrap_err(), "invalid fixture size");
    drop(f);
    std::fs::remove_file(c.input).unwrap();
}

#[test]
fn exact_permutation_and_safe_padding_across_group_boundaries() {
    for rows in [1, 2, 3, 4, 5, 8, 15, 16] {
        for mode in ["direct", "matrix"] {
            let c = parse(&format!("flash {mode} {rows} 10 12 3 in out")).unwrap();
            let ids: Vec<_> = (0..c.jobs())
                .map(|j| ((j / c.used + j % c.used) % c.experts) as u32)
                .collect();
            let m = JobMap::new(&c, &ids).unwrap();
            let expected = match (mode, rows) {
                ("matrix", 2) => 2,
                ("matrix", 3..) => 4,
                _ => 1,
            };
            assert_eq!(m.width, expected);
            assert_eq!(m.bytes().len(), m.groups.len() * 24);
            let mut seen = vec![false; c.jobs()];
            for [expert, valid, slots @ ..] in m.groups {
                let n = valid as usize;
                assert!((1..=m.width).contains(&n));
                assert!(slots[n..].iter().all(|x| *x == slots[n - 1]));
                for &slot in &slots[..n] {
                    assert_eq!(ids[slot as usize], expert);
                    assert!(!std::mem::replace(&mut seen[slot as usize], true));
                }
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }
}

#[test]
fn unique_experts_use_direct_width_and_bad_ids_fail() {
    let c = parse("nano matrix 2 2 512 1 in out").unwrap();
    let m = JobMap::new(&c, &[511, 7, 1, 2]).unwrap();
    assert_eq!(m.width, 1);
    assert_eq!(m.groups[3], [511, 1, 0, 0, 0, 0]);
    for bad in [&[0, 0, 1, 2][..], &[1, 2, 0, 512], &[1, 2, 3]] {
        assert!(JobMap::new(&c, bad).is_err());
    }
}
