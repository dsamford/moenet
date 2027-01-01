//! How recorded launches are divided into command buffers and passes of an
//! Apple GPU. A serial pass runs its launches in order. A concurrent pass
//! holds one pair of launches that do not depend on each other.
//!
//! There are no barriers inside a pass. Apple describes `memoryBarrier` only
//! as an order of writes before reads, and our arenas also need later writes
//! to wait for earlier reads. Between passes, the hazard tracking of directly
//! bound buffers is documented for both:
//! https://developer.apple.com/documentation/metal/mtlhazardtrackingmode
use std::ops::Range;

/// Launches in one command buffer. The GPU starts on the first buffer while
/// the rest of the graph is still being built.
const LAUNCHES: usize = 64;

/// Whether to send the recorded launches before the next one is added. A
/// full buffer still takes the partner of its last launch.
pub(super) fn full(recorded: usize, beside: bool) -> bool {
    recorded >= LAUNCHES + usize::from(beside)
}

#[derive(Debug, PartialEq)]
pub(super) struct Pass {
    pub launches: Range<usize>,
    pub concurrent: bool,
}

/// `beside[i]` says that launch i does not depend on launch i - 1. It may
/// depend on the one before that, so no pass has more than one pair. The
/// first launch of a command buffer has no partner here.
pub(super) fn passes(beside: &[bool]) -> Vec<Pass> {
    let mut out: Vec<Pass> = Vec::new();
    let mut i = 0;
    while i < beside.len() {
        let concurrent = beside.get(i + 1) == Some(&true);
        let end = i + 1 + usize::from(concurrent);
        match out.last_mut() {
            Some(last) if !last.concurrent && !concurrent => last.launches.end = end,
            _ => out.push(Pass {
                launches: i..end,
                concurrent,
            }),
        }
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_launches_share_one_serial_pass() {
        assert!(passes(&[]).is_empty());
        let all = Pass {
            launches: 0..64,
            concurrent: false,
        };
        assert_eq!(passes(&[false; 64]), [all]);
    }

    #[test]
    fn every_order_keeps_what_may_depend_on_each_other_apart() {
        for bits in 0..1u32 << 10 {
            let beside: Vec<_> = (0..10).map(|i| bits >> i & 1 == 1).collect();
            let list = passes(&beside);
            let mut next = 0;
            for p in &list {
                assert_eq!(p.launches.start, next);
                next = p.launches.end;
                if p.concurrent {
                    assert_eq!(p.launches.len(), 2);
                    assert!(beside[p.launches.start + 1]);
                }
            }
            assert_eq!(next, 10);
            // No two serial passes in a row: each one costs an encoder.
            assert!(list.windows(2).all(|w| w[0].concurrent || w[1].concurrent));
            // A partner never stays behind while its launch is still alone.
            for p in list.iter().filter(|p| !p.concurrent) {
                let inner = p.launches.start + 1..p.launches.end;
                assert!(inner.clone().all(|i| !beside[i]), "{beside:?}");
            }
        }
    }

    #[test]
    fn a_full_buffer_takes_one_partner_more() {
        assert!(!full(63, false));
        assert!(full(64, false));
        assert!(!full(64, true));
        assert!(full(65, true));
        assert!(full(65, false));
    }
}
