use super::*;

const FAST: Speed = Speed { prompt: 0.8, answer: 0.6 };
const SLOW: Speed = Speed { prompt: 3.2, answer: 2.4 };

fn card(gib: u64, speed: Speed) -> Card {
    Card { budget: gib << 30, speed }
}
fn remote(gib: u64, speed: Speed, rtt_ms: f64) -> Remote {
    Remote { card: card(gib, speed), link: Link { rtt_ms, up_mbps: 200., down_mbps: 200. }, required: false }
}
fn layers(p: &Plan) -> Vec<(usize, usize, usize)> {
    p.ranges.iter().map(|r| (r.worker, r.first, r.end)).collect()
}

#[test]
fn every_layer_has_one_card() {
    for capacity in [4096, 65536, 1 << 20] {
        let remotes = [remote(30, FAST, 42.), remote(30, FAST, 42.), remote(14, SLOW, 10.)];
        let p = choose(card(20, FAST), &remotes, capacity, true, 1).unwrap();
        // The ranges follow each other up to the last routed block.
        let ends: Vec<_> = p.ranges.iter().map(|r| r.end).collect();
        assert_eq!(ends.last(), Some(&38));
        assert!(p.ranges.windows(2).all(|w| w[0].end == w[1].first));
        for r in &p.ranges {
            let at = |b| (0..=28).find(|&l| block(l) == Some(b)).unwrap();
            assert!(need(at(r.first), at(r.end), capacity) <= remotes[r.worker].card.budget);
        }
        assert!(p.round_ms > 42.);
        assert_eq!(layers(&p), layers(&choose(card(20, FAST), &remotes, capacity, true, 1).unwrap()));
    }
}

#[test]
fn a_worker_without_use_stays_out_unless_required() {
    let mut remotes = [remote(30, FAST, 42.), remote(30, FAST, 400.)];
    let used = |p: &Plan, w| p.ranges.iter().any(|r| r.worker == w);
    let p = choose(card(30, FAST), &remotes, 65536, true, 1).unwrap();
    assert!(used(&p, 0) && !used(&p, 1));
    remotes[1].required = true;
    assert!(used(&choose(card(30, FAST), &remotes, 65536, true, 1).unwrap(), 1));
}

#[test]
fn too_little_memory_is_an_error() {
    assert!(choose(card(10, FAST), &[remote(10, FAST, 42.)], 65536, true, 1).is_err());
    assert!(choose(card(30, FAST), &[remote(1, FAST, 42.)], 65536, true, 1).is_err());
    assert!(choose(card(30, FAST), &[], 65536, true, 1).is_err());
    let broken = Remote { link: Link { rtt_ms: f64::NAN, up_mbps: 1., down_mbps: 1. }, ..remote(30, FAST, 1.) };
    assert!(choose(card(30, FAST), &[broken], 65536, true, 1).is_err());
}

#[test]
fn prompts_gain_only_from_requests_that_overlap() {
    let time = |depth| choose(card(30, FAST), &[remote(30, FAST, 42.)], 65536, true, depth).unwrap();
    // One after the other: every 16 rows wait for the whole way.
    assert!(time(1).batch_ms > 42. && time(16).batch_ms < 42.);
    assert_eq!(time(1).round_ms, time(16).round_ms);
}
