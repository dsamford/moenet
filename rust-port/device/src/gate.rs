//! Router weights for the gfx1201 kernels with BF16 weights.

/// The same weights as BF16, then a bound on the norm of every column as
/// binary32. None unless every value is a finite BF16 number already.
pub(crate) fn narrow(kind: u32, data: &[u8], k: usize) -> Option<Vec<u8>> {
    let mut out = match kind {
        30 => data.to_vec(),
        0 => {
            let (words, rest) = data.as_chunks::<4>();
            if !rest.is_empty() || words.iter().any(|w| w[..2] != [0, 0]) {
                return None;
            }
            words.iter().flat_map(|w| [w[2], w[3]]).collect()
        }
        _ => return None,
    };
    if k == 0 || !k.is_multiple_of(2) || out.is_empty() || !out.len().is_multiple_of(2 * k) {
        return None;
    }
    let norms = out
        .chunks_exact(2 * k)
        .map(|column| {
            let sum = column
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16)))
                .map(|v| v * v)
                .sum::<f64>();
            let bound = (sum.sqrt() * 1.000_001) as f32;
            bound.is_finite().then(|| bound.to_le_bytes())
        })
        .collect::<Option<Vec<_>>>()?;
    out.extend(norms.as_flattened());
    Some(out)
}

/// What `narrow` may add to a router of `n` columns in the file. An F32
/// router is quoted as it is: BF16 and norms are smaller, but only its
/// values tell whether they fit, and a quote reads no weights.
pub(crate) fn norm_bytes(kind: u32, n: usize) -> u64 {
    if cfg!(any(feature = "hip", test)) && kind == 30 {
        4 * n as u64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{narrow, norm_bytes};

    #[test]
    fn the_quote_covers_what_is_uploaded() {
        let (k, n) = (128, 6);
        for (kind, width) in [(30, 2), (0, 4)] {
            let data = vec![0; k * n * width];
            let quoted = data.len() as u64 + norm_bytes(kind, n);
            let uploaded = narrow(kind, &data, k).unwrap().len() as u64;
            assert!(uploaded <= quoted);
            assert_eq!(kind == 30, uploaded == quoted);
        }
    }

    #[test]
    fn only_exact_values_become_shorter() {
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let wide = bytes(&[3., 4., 1., -2.]);
        let short = narrow(0, &wide, 2).unwrap();
        let (values, norms) = short.split_at(8);
        assert_eq!(values, [0x40, 0x40, 0x80, 0x40, 0x80, 0x3f, 0x00, 0xc0]);
        let norms = norms
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v));
        for (norm, true_norm) in norms.zip([5f32, 5f32.sqrt()]) {
            assert!(norm >= true_norm && norm < true_norm * 1.00001);
        }
        assert_eq!(narrow(30, values, 2).unwrap(), short);
        assert!(narrow(0, &bytes(&[1., 0.1]), 2).is_none());
        assert!(narrow(0, &bytes(&[1., f32::INFINITY]), 2).is_none());
        assert!(narrow(0, &wide, 3).is_none());
        assert!(narrow(8, &wide, 2).is_none());
    }
}
