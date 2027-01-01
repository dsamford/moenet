//! What is different for a Mac's GPU: it has no PCI address, and there is only
//! one.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mac_has_one_gpu() {
        assert!(check("metal", 0, "metal:0").is_ok());
        for (index, pci) in [(1, "metal:0"), (1, "metal:1"), (0, "metal:1"), (0, "0000:03:00.0"), (0, "Metal:0"), (0, "")] {
            assert!(check("metal", index, pci).is_err(), "{index} {pci}");
        }
        assert!(check("hip", 3, "0000:03:00.0").is_ok());
    }
}
