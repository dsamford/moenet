//! Shared model identity for controller offers and remote inference contracts.
//! Individual GGUF digests are still verified by each endpoint at load time.
use crate::{Family, Result};
use sha2::{Digest, Sha256};

/// Nano keeps its original single digest. Flash binds all three ordered
/// SHA-256 values, without encoding case, file names or site-local paths.
pub fn target_pin(family: Family, pins: &[&str]) -> Result<String> {
    let needed = match family {
        Family::Nano => 1,
        Family::Flash => 3,
    };
    if pins.len() != needed {
        return Err(format!("expected {needed} ordered model digests"));
    }
    let mut aggregate = Sha256::new();
    for pin in pins {
        if pin.len() != 64 || !pin.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("invalid model digest".into());
        }
        if family == Family::Nano {
            return Ok(pin.to_ascii_lowercase());
        }
        let mut bytes = [0u8; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&pin[2 * i..2 * i + 2], 16)
                .map_err(|_| "invalid model digest")?;
        }
        aggregate.update(bytes);
    }
    Ok(format!("{:x}", aggregate.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_binds_every_shard_in_order() -> Result<()> {
        let (a, b, c) = ("00".repeat(32), "11".repeat(32), "FF".repeat(32));
        let expected = "d990803b19a35f69d337f408883a43da5a51e9c5f430ed78024e205febe92b2e";
        assert_eq!(target_pin(Family::Nano, &[&c])?, c.to_lowercase());
        assert_eq!(target_pin(Family::Flash, &[&a, &b, &c])?, expected);
        assert_ne!(target_pin(Family::Flash, &[&a, &c, &b])?, expected);
        for slot in 0..3 {
            let mut pins = [a.as_str(), b.as_str(), c.as_str()];
            let changed = "ee".repeat(32);
            pins[slot] = &changed;
            assert_ne!(target_pin(Family::Flash, &pins)?, expected);
            pins[slot] = "🔎";
            assert!(target_pin(Family::Flash, &pins).is_err());
        }
        assert!(target_pin(Family::Flash, &[&a, &b]).is_err());
        assert!(target_pin(Family::Nano, &[&a, &b, &c]).is_err());
        assert!(target_pin(Family::Nano, &[&"ñ".repeat(32)]).is_err());
        Ok(())
    }
}
