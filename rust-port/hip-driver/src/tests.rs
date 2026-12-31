use super::*;

#[test]
fn queue_settings_are_applied_as_a_pair_or_left_alone() {
    assert_eq!(
        queue_defaults(false, false),
        Some([("HSA_USE_SVM", "0"), ("HSA_USERPTR_FOR_PAGED_MEM", "0")])
    );
    for (svm, userptr) in [(true, false), (false, true), (true, true)] {
        assert_eq!(queue_defaults(svm, userptr), None);
    }
}

fn args(line: &str) -> Result<Args> {
    Args::parse(
        &line
            .split_whitespace()
            .map(OsString::from)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn fixture_extents_and_ordinal_are_checked() {
    for (family, bytes) in [("nano", 1_671_168), ("flash", 5_849_088)] {
        for (ty, n) in [("mxfp4", 17), ("q8_0", 34), ("f16", 64)] {
            let a = args(&format!("{family} dot 16 10 512 2 in out 7 {ty}")).unwrap();
            let s = a.shape;
            assert_eq!(s.bytes(), bytes / 17 * n);
            assert_eq!(s.bank() as u64, 1024 * s.bytes() as u64);
            assert_eq!(s.jobs(), 160);
            assert_eq!(a.ordinal, 7);
        }
    }
    assert_eq!(
        args("nano matrix 1 1 1 1 in out").unwrap().shape.format,
        Format::Mx
    );
    for bad in [
        "nano dot 17 1 1 2 in out",
        "nano dot 1 11 11 1 in out",
        "flash dot 1 2 1 1 i o",
        "nano cpu 1 1 1 1 i o",
        "nano dot 1 1 1 0 i o",
        "nano dot 1 1 1 1 i o 0 iq2",
    ] {
        assert!(args(bad).is_err());
    }
}

#[test]
fn every_slot_is_unique_and_source_mapping_survives_permutation() {
    for rows in 1..=16 {
        let s = args(&format!("nano matrix {rows} 10 10 2 i o"))
            .unwrap()
            .shape;
        let mut buf = vec![0; 4 * rows * s.k];
        for slot in 0..s.jobs() {
            buf.extend_from_slice(&(((slot + slot / s.used) % s.experts) as u32).to_le_bytes());
        }
        let b = Batch::parse(s, buf).unwrap();
        assert_eq!(b.groups.len(), 10);
        let mut seen = vec![false; s.jobs()];
        for g in b.groups {
            assert_eq!(g.count as usize, rows);
            for &slot in &g.slots[..rows] {
                let j = slot as usize;
                assert!(!std::mem::replace(&mut seen[j], true));
                assert_eq!(g.expert as usize, (j + j / s.used) % s.experts);
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
}

#[test]
fn corrupt_fixtures_are_rejected_before_launch() {
    let s = args("nano dot 2 2 2 1 in out").unwrap().shape;
    let mut buf = vec![0; s.tail()];
    assert!(Batch::parse(s, buf.clone()).is_err());
    for (i, x) in [0u32, 1, 1, 0].into_iter().enumerate() {
        let start = 4 * (s.rows * s.k + i);
        buf[start..start + 4].copy_from_slice(&x.to_le_bytes());
    }
    assert!(Batch::parse(s, buf.clone()).is_ok());
    *buf.last_mut().unwrap() = 0xff;
    assert!(Batch::parse(s, buf.clone()).is_err());
    *buf.last_mut().unwrap() = 0;
    buf[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Batch::parse(s, buf.clone()).is_err());
    buf.pop();
    assert!(Batch::parse(s, buf).is_err());
}

#[test]
fn weight_validation_covers_denormals_and_negative_zero() {
    let mut s = Shape {
        k: 32,
        n: 1,
        rows: 1,
        used: 1,
        experts: 1,
        format: Format::Mx,
        matrix: false,
    };
    let mut bytes = [0x88; 17];
    bytes[0] = 1;
    assert!(s.validate_matrix(&bytes).is_ok());
    bytes[4] = 0x18;
    assert!(s.validate_matrix(&bytes).is_err());
    bytes[0] = 2;
    assert!(s.validate_matrix(&bytes).is_ok());
    for fmt in [Format::Q8, Format::F16] {
        s.format = fmt;
        let mut bytes = vec![0; s.bytes()];
        bytes[0] = 1;
        assert!(s.validate_matrix(&bytes).is_ok());
        bytes[1] = 0xfc;
        assert!(s.validate_matrix(&bytes).is_err());
    }
}
