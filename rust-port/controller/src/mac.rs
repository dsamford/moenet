//! What is different for a Mac's GPU: it has no PCI address, and there is only
//! one. It also has no memory of its own, so everything that a session keeps
//! in the computer's memory comes off what the GPU may use.
use crate::Result;

const BACKEND: &str = "metal";
/// The name that the driver gives the only GPU.
const ID: &str = "metal:0";

pub fn is(backend: &str) -> bool {
    backend == BACKEND
}

/// Any other card is checked by the engine.
pub fn check(backend: &str, index: usize, pci: &str) -> Result<()> {
    if is(backend) && (index != 0 || pci != ID) {
        return Err(format!("a Mac has one GPU: write \"index\": 0 and \"pci\": \"{ID}\"").into());
    }
    Ok(())
}

/// MiB that a card may use now: the owner's limit, or less if less is free.
/// `kept` is the computer's memory for the rest of the session. A card with
/// its own memory doesn't lose it, and its driver may not know what is free.
pub fn allowance(backend: &str, limit: u64, free: Option<u64>, headroom: u64, kept: u64) -> Result<u64> {
    let free = free.map(|n| n.saturating_sub(headroom) >> 20);
    let free = match (is(backend), free) {
        (true, Some(free)) => free.saturating_sub(kept),
        (true, None) => return Err("macOS doesn't say how much memory is free".into()),
        (false, free) => free.unwrap_or(limit),
    };
    match limit.min(free) {
        0 if is(backend) => Err(format!("this Mac has no free memory for layers, after {kept} MiB for batches, states and waiting chats and a reserve. Close other programs, or lower `available_mib`, `states_mib` or `chats_mib`").into()),
        0 => Err("the card has no free memory".into()),
        n => Ok(n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_mac_has_one_gpu() {
        assert!(check("metal", 0, "metal:0").is_ok());
        for (index, pci) in [(1, "metal:0"), (1, "metal:1"), (0, "metal:1"), (0, "0000:03:00.0"), (0, "Metal:0"), (0, "")] {
            assert!(check("metal", index, pci).is_err(), "{index} {pci}");
        }
        assert!(check("hip", 3, "0000:03:00.0").is_ok());
    }

    #[test]
    fn a_macs_memory_is_counted_once() {
        let mac = |limit, free: Option<u64>, kept| allowance("metal", limit, free.map(|n| n * GIB), 2 * GIB, kept).ok();
        // Much is free: the owner's limit counts.
        assert_eq!(mac(20_000, Some(90), 9216), Some(20_000));
        // 24 GiB free, without the 2 for the system and 3 for the session.
        assert_eq!(mac(99_999, Some(24), 3072), Some(19 * 1024));
        // A small Mac, or one with other large programs.
        assert_eq!(mac(8000, Some(6), 2048), Some(2048));
        assert_eq!(mac(8000, Some(4), 2048), None);
        assert_eq!(mac(8000, Some(1), 0), None);
        assert_eq!(mac(8000, Some(0), u64::MAX), None);
        // Never guess from the owner's limit.
        assert_eq!(mac(8000, None, 0), None);
    }

    #[test]
    fn other_cards_keep_their_own_memory() {
        for backend in ["hip", "cuda", "intel"] {
            let card = |limit, free: Option<u64>| allowance(backend, limit, free.map(|n| n * GIB), 2 * GIB, 9216).ok();
            assert_eq!(card(28_000, Some(31)), Some(28_000));
            assert_eq!(card(28_000, Some(12)), Some(10 * 1024));
            assert_eq!(card(28_000, None), Some(28_000));
            assert_eq!(card(28_000, Some(2)), None);
        }
    }
}
