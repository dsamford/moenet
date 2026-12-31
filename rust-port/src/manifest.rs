//! Explicit local expert placements from host/expert-place.hpp at 50d270e
//! (Git blob 38606c2d6a35ede3ccb91f46cdf4881a7afee4d8).
//! The caller supplies a trusted approval and independent local evidence.
//! This module neither authenticates those inputs nor opens any device.
use crate::{binding::Pci, Family, Pool, Result};
use std::collections::{BTreeMap, BTreeSet};

pub struct Placed<'a> {
    pub block: usize,
    pub helper: &'a str,
    pub ids: Vec<u32>,
}

/// Parsed proposals have no authority to modify a segment.
pub struct Placement<'a> {
    pub model: &'a str,
    pub route: &'a str,
    pub moves: Vec<Placed<'a>>,
}

/// Caller-verified model and route SHA256 values, worker ownership and local
/// inventory. Each local entry is an eligible backend/canonical PCI address.
pub struct Evidence<'a> {
    pub family: Family,
    pub model: &'a str,
    pub route: &'a str,
    pub owner: &'a str,
    pub loaded: &'a [usize],
    pub local: &'a [&'a str],
}

#[derive(Debug)]
pub struct Admitted {
    pub block: usize,
    /// Index into Evidence::local for lane 1. Lane 0 stays with the owner.
    pub helper: usize,
    pub pool: Pool,
}

fn hex(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'a'..=b'f')
}

fn pci(device: &str) -> Result<&str> {
    let (backend, address) = device.split_once('/').ok_or("missing backend/PCI")?;
    if !matches!(backend, "hip" | "cuda" | "sycl" | "mock") {
        return Err("invalid local backend".into());
    }
    Pci::parse(address)?;
    Ok(address)
}

fn number(s: &str) -> Result<u32> {
    if !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return Err("noncanonical placement number".into());
    }
    s.parse().map_err(|_| "invalid placement number".into())
}

/// Parse the whole list, including blocks belonging to other workers.
/// Validate the owner complement and all helper lists before admission.
pub fn placement(family: Family, list: &str) -> Result<Placement<'_>> {
    if list.len() > 1 << 20 {
        return Err("oversized expert placement".into());
    }
    let mut model = None;
    let mut route = None;
    let mut moves = Vec::new();
    let mut helpers = BTreeMap::<usize, Vec<Vec<u32>>>::new();
    let mut devices = BTreeSet::new();
    let experts = family.config().experts as u32;
    for line in list.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut words = line.split_ascii_whitespace();
        if line.starts_with("model ") || line.starts_with("route ") {
            let key = words.next();
            let field = if key == Some("model") {
                &mut model
            } else {
                &mut route
            };
            let hash = words.next().ok_or("missing placement SHA256")?;
            if hash.len() != 64
                || !hash.bytes().all(hex)
                || words.next().is_some()
                || field.is_some()
            {
                return Err("invalid or repeated placement identity".into());
            }
            *field = Some(hash);
            continue;
        }
        let (Some(block), Some(helper), Some(ids), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            return Err("expected block backend/PCI ids".into());
        };
        let block = number(block)? as usize;
        if !family.routed().contains(&block) || !devices.insert((block, pci(helper)?)) {
            return Err("unknown routed block or repeated helper".into());
        }
        let lanes = helpers.entry(block).or_default();
        if lanes.len() == 12 {
            return Err("too many explicit helpers".into());
        }
        let mut selected = Vec::new();
        for id in ids.split(',') {
            if selected.len() >= experts as usize {
                return Err("oversized expert list".into());
            }
            selected.push(number(id)?);
        }
        lanes.push(selected.clone());
        moves.push(Placed {
            block,
            helper,
            ids: selected,
        });
    }
    if moves.is_empty() {
        return Err("empty placement".into());
    }
    for lanes in helpers.values() {
        Pool::explicit(experts, lanes)?;
    }
    Ok(Placement {
        model: model.ok_or("placement lacks model identity")?,
        route: route.ok_or("placement lacks route identity")?,
        moves,
    })
}

/// Accept exactly one move across all blocks on this worker. Moves on other
/// workers remain inert. Only the independently verified roster supplies a
/// usable helper index. The approval is the launcher's v1 text record.
pub fn admitted(list: &str, approval: &str, expected: Evidence<'_>) -> Result<Admitted> {
    let plan = placement(expected.family, list)?;
    if plan.model != expected.model || plan.route != expected.route {
        return Err("placement for another model or route".into());
    }
    let mut loaded = BTreeSet::new();
    for &block in expected.loaded {
        if block >= expected.family.blocks() || !loaded.insert(block) {
            return Err("invalid worker block inventory".into());
        }
    }
    let mut active = plan.moves.into_iter().filter(|m| loaded.contains(&m.block));
    let m = active.next().ok_or("no placement for loaded blocks")?;
    if active.next().is_some() {
        return Err("additional move for loaded blocks".into());
    }
    let mut cards = BTreeSet::new();
    for &device in expected.local {
        if !cards.insert(pci(device)?) {
            return Err("duplicate physical card in local inventory".into());
        }
    }
    if !expected.local.contains(&expected.owner) || m.helper == expected.owner {
        return Err("unknown owner or self placement".into());
    }
    let helper = expected
        .local
        .iter()
        .position(|&card| card == m.helper)
        .ok_or("helper outside local inventory")?;
    let csv = m
        .ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let fields = [
        "moenet-expert-admission-v1",
        plan.model,
        plan.route,
        expected.owner,
        &m.block.to_string(),
        m.helper,
        &m.ids.len().to_string(),
        &csv,
    ];
    if approval.lines().count() != 1 || !approval.split_ascii_whitespace().eq(fields) {
        return Err("move differs from launcher approval".into());
    }
    let pool = Pool::explicit(expected.family.config().experts as u32, &[m.ids])?;
    Ok(Admitted {
        block: m.block,
        helper,
        pool,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: &str = "hip/0000:04:00.0";
    const HELPER: &str = "cuda/0000:05:00.0";
    const OTHER: &str = "sycl/0000:06:00.0";
    const LOCAL: &[&str] = &[HELPER, OWNER, OTHER];
    const MODEL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const ROUTE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn evidence(family: Family) -> Evidence<'static> {
        Evidence {
            family,
            model: MODEL,
            route: ROUTE,
            owner: OWNER,
            loaded: &[3, 4],
            local: LOCAL,
        }
    }
    fn list(entries: &str) -> String {
        format!("# local\r\nmodel {MODEL}\r\nroute {ROUTE}\r\n{entries}\n")
    }
    fn approval() -> String {
        format!("moenet-expert-admission-v1 {MODEL} {ROUTE} {OWNER} 3 {HELPER} 3 0,9,511")
    }

    #[test]
    fn one_local_move_keeps_owner_slots_packed() {
        let text = list(&format!("3 {HELPER} 0,9,511\n5 {OTHER} 0"));
        for family in [Family::Nano, Family::Flash] {
            let a = admitted(&text, &approval(), evidence(family)).unwrap();
            assert_eq!((a.block, a.helper), (3, 0));
            assert_eq!(a.pool.lanes()[0].len(), 509);
            assert_eq!(a.pool.location(10), Some((0, 8)));
            assert_eq!(a.pool.location(511), Some((1, 2)));
        }
    }

    #[test]
    fn independently_pin_both_hashes_and_the_local_inventory() {
        let text = list(&format!("3 {HELPER} 0,9,511"));
        let check = |l: &str, a: &str, e| assert!(admitted(l, a, e).is_err());
        let fresh = || evidence(Family::Nano);
        for stale in [MODEL, ROUTE] {
            let bad = "c".repeat(64);
            check(
                &text.replace(stale, &bad),
                &approval().replace(stale, &bad),
                fresh(),
            );
            check(&text, &approval().replace(stale, &bad), fresh());
        }
        for (old, new) in [
            ("v1", "v2"),
            (OWNER, OTHER),
            (HELPER, OTHER),
            (" 3 cuda", " 4 cuda"),
            (" 3 0,", " 2 0,"),
            ("0,9,511", "0,8,511"),
            ("0,9,511", "0,9,511 extra"),
        ] {
            check(&text, &approval().replace(old, new), fresh());
        }
        check(
            &text,
            &approval(),
            Evidence {
                local: &[OWNER],
                ..fresh()
            },
        );
        check(
            &text,
            &approval(),
            Evidence {
                local: &[HELPER],
                ..fresh()
            },
        );
        check(
            &text,
            &approval(),
            Evidence {
                local: &[OWNER, HELPER, "sycl/0000:04:00.0"],
                ..fresh()
            },
        );
        check(
            &text,
            &approval(),
            Evidence {
                loaded: &[4],
                ..fresh()
            },
        );
        check(
            &text,
            &approval(),
            Evidence {
                loaded: &[3, 3],
                ..fresh()
            },
        );
        check(
            &text.replace(HELPER, OWNER),
            &approval().replace(HELPER, OWNER),
            fresh(),
        );
        for block in [3, 4] {
            check(&format!("{text}{block} {OTHER} 1"), &approval(), fresh());
        }
    }

    #[test]
    fn reject_ambiguous_or_impossible_lists() {
        let invalid = |s: &str| assert!(placement(Family::Nano, s).is_err());
        for ids in [
            "", ",", "1,", "1,1", "2,1", "512", "1, 2", "+2", "0,-1", "1 extra",
        ] {
            invalid(&list(&format!("3 {HELPER} {ids}")));
        }
        for s in [
            String::new(),
            format!("3 {HELPER} 1"),
            list(""),
            list("3 hip/bad 1"),
            list(&format!("model {MODEL}\n3 {HELPER} 1")),
            list(&format!("3 {HELPER} 1")).replace(MODEL, &MODEL.to_uppercase()),
            list(&format!("6 {HELPER} 1")),
            list(&format!("3 {HELPER} 1\n3 {HELPER} 2")),
            list(&format!("3 {HELPER} 1\n3 {OTHER} 1")),
        ] {
            invalid(&s);
        }
        let all = (0..512)
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        invalid(&list(&format!("3 {HELPER} {all}")));
        let ten = list(&format!("10 {HELPER} 1"));
        assert!(placement(Family::Nano, &ten).is_ok());
        assert!(placement(Family::Flash, &ten).is_err());
    }
}
