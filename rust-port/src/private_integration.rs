//! Differential planner fixtures exercising real local quote and admission code.
use crate::nano_search::*;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        binding::Backend,
        hierarchy::{Pipeline, Topology},
        placement::IPC_BYTES,
        private::Route,
        private_quotes::{Cache, Probe},
        Family,
    };
    use crate::{
        binding::{Pci, Worker},
        hierarchy::{Endpoint, Format, Formats},
        owner_prices::tests::example,
        placement::Kernel,
        private, private_search as flash,
    };
    use serde_json::json;
    use std::ops::Range;
    const G: u64 = 1 << 30;
    fn card(id: usize, capacity: u64) -> Card<'static> {
        Card {
            probe: Probe {
                name: ["Vulkan0", "Vulkan1", "Vulkan2"][id],
                pci: Pci::parse(&format!("0000:00:{id:02x}.0")).unwrap(),
                worker: Worker {
                    backend: Backend::Hip,
                    arch: "gfx1201",
                    path: Kernel::Matrix,
                    int8: true,
                    nano_split_v1: true,
                    expert_pool_v1: true,
                    flash_ipc: true,
                },
            },
            capacity,
            nano_split: true,
            measured_ms: Some(1.),
        }
    }
    fn topology() -> Topology {
        Topology::new(
            &[Endpoint {
                id: 1,
                local: true,
                rtt_ms: 0.4,
                up_mbps: 1000.,
                down_mbps: 1000.,
                formats: Formats {
                    decode: Format::Float32,
                    prefill: Format::Float32,
                },
            }],
            &[],
        )
        .unwrap()
    }
    fn pip() -> Pipeline {
        Pipeline {
            rows: 8,
            tile: 4,
            depth: 5,
            head: true,
        }
    }
    #[test]
    fn tight_helpers_must_share_one_quote_and_replay_needs_no_messages() {
        // Seven layers on each card. The two helpers can each take 128
        // experts, but neither can take 256 after the reserve and IPC.
        let base = 14 * G;
        let sites = [
            Site {
                name: "coordinator",
                network_id: 0,
                priced: false,
                cards: &[card(0, base)],
            },
            Site {
                name: "lab",
                network_id: 1,
                priced: true,
                cards: &[card(0, base - 1), card(1, base + G), card(2, base + G)],
            },
        ];
        let sha = "a".repeat(64);
        let search = Search {
            sites: &sites,
            topology: &topology(),
            pipeline: pip(),
            model_sha256: &sha,
            inexact: false,
            spare: true,
        };
        let mut owner = example(Family::Nano, true);
        let mut cache = Cache::default();
        let stage = |i: usize, r: Range<usize>| {
            (r.start == 7 * i && r.len() == 7).then_some((base, usize::from(i > 0)))
        };
        let p = search
            .choose(
                &mut cache,
                stage,
                |s, q| {
                    assert_eq!(s, "lab");
                    owner.answer(q)
                },
                None,
            )
            .unwrap();
        assert_eq!(p.fetch, 3);
        assert_eq!(p.quote_budget, None);
        assert!(p.costs.iter().all(|c| c.decode_ms == c.prefill_ms));
        assert_eq!(p.ipc, [0, 2 * IPC_BYTES, IPC_BYTES, IPC_BYTES]);
        assert!(p.whole_round_ms.is_none());
        let moves = p.route["moves"].as_array().unwrap();
        assert_eq!(moves.len(), 2);
        assert_eq!(moves[0]["layer"], moves[1]["layer"]);
        assert!(moves
            .iter()
            .all(|m| m["experts"] == 128 && m.get("ids").is_none()));
        let again = search
            .choose(
                &mut cache,
                stage,
                |_, _| panic!("uncached question"),
                Some(&p.route),
            )
            .unwrap();
        assert!(again.kept);
        assert_eq!(p.route, again.route);
        let r = Route::parse(Family::Nano, &sha, p.route.to_string().as_bytes()).unwrap();
        let names = [
            "coordinator/Vulkan0",
            "lab/Vulkan0",
            "lab/Vulkan1",
            "lab/Vulkan2",
        ];
        let active = sites
            .iter()
            .flat_map(|s| s.cards)
            .enumerate()
            .map(|(i, d)| private::Card {
                name: names[i],
                worker: d.probe.worker,
                pci: d.probe.pci,
                ordinal: i as u16,
                admission_v2: true,
                overlap: true,
                expert_ipc: true,
                first: (7 * i + 1) as u32,
                last: (7 * i + 7) as u32,
                base,
                capacity: d.capacity,
            })
            .collect::<Vec<_>>();
        let approved = r.admit(&active).unwrap();
        assert_eq!(approved.ipc, p.ipc);
        assert_eq!(approved.offered_pools("lab", &owner).unwrap().len(), 1);
        assert!(search
            .choose(&mut cache, |_, _| None, |_, _| panic!(), Some(&p.route))
            .is_err());
    }
    #[test]
    fn fixed_chain_without_consent_never_requests_quotes() {
        let sites = [
            Site {
                name: "coordinator",
                network_id: 0,
                priced: false,
                cards: &[card(0, 24 * G)],
            },
            Site {
                name: "lab",
                network_id: 1,
                priced: false,
                cards: &[card(0, 32 * G)],
            },
        ];
        let sha = "a".repeat(64);
        let s = Search {
            sites: &sites,
            topology: &topology(),
            pipeline: pip(),
            model_sha256: &sha,
            inexact: false,
            spare: true,
        };
        let p = s
            .choose(
                &mut Cache::default(),
                |_, r| Some((2 * G * r.len() as u64, 0)),
                |_, _| panic!(),
                None,
            )
            .unwrap();
        assert_eq!(p.route["moves"], json!([]));
        assert_eq!(p.route["layers"][0][1], 12);
    }
    #[test]
    fn flash_pricer_to_approved_local_pool() {
        let base = 96 * G;
        let devs = [card(0, base), card(0, base - 1), card(1, base + 4 * G)];
        let cards = devs.each_ref().map(|c| flash::Card {
            name: c.probe.name,
            worker: c.probe.worker,
            pci: c.probe.pci,
            capacity: c.capacity,
            measured_ms: c.measured_ms,
            expert_ipc: true,
        });
        let sites = [
            flash::Site {
                name: "coord",
                network_id: 0,
                priced: false,
                required: true,
                cards: &cards[..1],
            },
            flash::Site {
                name: "lab",
                network_id: 1,
                priced: true,
                required: true,
                cards: &cards[1..],
            },
        ];
        let sha = "a".repeat(64);
        let s = flash::Search {
            sites: &sites,
            topology: &topology(),
            model_sha256: &sha,
            rows: 8,
            depth: 5,
            handoff_ms: 1.,
            inexact: false,
        };
        let mut owner = example(Family::Flash, true);
        let p = s
            .choose(
                |_, r| (r.len() <= 12).then_some(r.len() as u64 * 8 * G),
                |_, q| owner.answer(q),
                None,
            )
            .unwrap();
        let r = Route::parse(Family::Flash, &sha, p.route.to_string().as_bytes()).unwrap();
        assert!(p.costs.iter().all(|c| c.decode_ms == c.prefill_ms));
        let names = ["coord/Vulkan0", "lab/Vulkan0", "lab/Vulkan1"];
        let active = cards
            .iter()
            .enumerate()
            .map(|(i, d)| private::Card {
                name: names[i],
                worker: d.worker,
                pci: d.pci,
                ordinal: i as u16,
                admission_v2: true,
                overlap: true,
                expert_ipc: true,
                first: (12 * i + 1) as u32,
                last: (12 * i + 12) as u32,
                base,
                capacity: d.capacity,
            })
            .collect::<Vec<_>>();
        assert!(!r
            .admit(&active)
            .unwrap()
            .offered_pools("lab", &owner)
            .unwrap()
            .is_empty());
    }
}
