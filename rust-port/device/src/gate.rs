//! Router weights for the gfx1201 kernels with BF16 weights.
use std::borrow::Cow;

/// The same weights as BF16 and a bound on the norm of every column, as
/// binary32 bits. None unless every value is a finite BF16 number already.
pub(crate) fn narrow(kind: u32, data: &[u8], k: usize) -> Option<(Cow<'_, [u8]>, u32)> {
    let data = match kind {
        30 => Cow::Borrowed(data),
        0 => {
            let (words, rest) = data.as_chunks::<4>();
            if !rest.is_empty() || words.iter().any(|w| w[..2] != [0, 0]) {
                return None;
            }
            Cow::Owned(words.iter().flat_map(|w| [w[2], w[3]]).collect())
        }
        _ => return None,
    };
    if k == 0 || data.is_empty() || !data.len().is_multiple_of(2 * k) {
        return None;
    }
    let most = data
        .chunks_exact(2 * k)
        .map(|column| {
            column
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16)))
                .map(|v| v * v)
                .sum::<f64>()
        })
        .try_fold(0f64, |most, sum| sum.is_finite().then_some(most.max(sum)))?;
    let bound = (most.sqrt() * 1.000_001) as f32;
    bound.is_finite().then_some((data, bound.to_bits()))
}

#[cfg(test)]
mod tests {
    use super::narrow;

    #[test]
    fn only_exact_values_become_shorter() {
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let wide = bytes(&[3., 4., 1., -2.]);
        let (short, norm) = narrow(0, &wide, 2).unwrap();
        assert_eq!(&short[..], [0x40, 0x40, 0x80, 0x40, 0x80, 0x3f, 0x00, 0xc0]);
        assert!(f32::from_bits(norm) >= 5. && f32::from_bits(norm) < 5.0001);
        let again = narrow(30, &short, 2).unwrap();
        assert_eq!((&again.0, again.1), (&short, norm));
        assert!(narrow(0, &bytes(&[1., 0.1]), 2).is_none());
        assert!(narrow(0, &bytes(&[1., f32::INFINITY]), 2).is_none());
        assert!(narrow(0, &wide, 3).is_none());
        assert!(narrow(8, &wide, 2).is_none());
    }
}
