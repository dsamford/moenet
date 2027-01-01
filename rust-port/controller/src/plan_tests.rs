use super::*;

const FAST: Speed = Speed { prompt: 0.8, answer: 0.6 };
const SLOW: Speed = Speed { prompt: 3.2, answer: 2.4 };

/// About the calibrated Nano file: 1.64 GiB a layer and 1 GiB for the rest.
fn card(gib: usize, speed: Speed) -> Card {
    let most = (gib * 100 - 100) / 164;
    Card { ends: (0..28).map(|l| (l + most).min(28)).collect(), speed }
}

const INTERNET: Way = Way { local: false, format: class::Format::Int8 };

fn remote(gib: usize, speed: Speed, rtt_ms: f64) -> Remote {
    Remote { cards: vec![card(gib, speed)], link: Link { rtt_ms, up_mbps: 200., down_mbps: 200. }, way: INTERNET, required: false }
}
fn layers(p: &Plan) -> Vec<(usize, usize, usize)> {
    p.ranges.iter().map(|r| (r.worker, r.first, r.end)).collect()
}

#[test]
fn every_layer_has_one_card() {
    for gib in [14, 20, 30] {
        let remotes = [remote(30, FAST, 42.), remote(30, FAST, 42.), remote(14, SLOW, 10.)];
        let p = choose(&[card(gib, FAST)], &remotes, 512).unwrap();
        // The ranges follow each other up to the last routed block.
        let ends: Vec<_> = p.ranges.iter().map(|r| r.end).collect();
        assert_eq!(ends.last(), Some(&38));
        assert!(p.ranges.windows(2).all(|w| w[0].end == w[1].first));
        for r in &p.ranges {
            let at = |b| (0..=28).find(|&l| block(l) == Some(b)).unwrap();
            assert!(at(r.end) <= remotes[r.worker].cards[0].ends[at(r.first)]);
        }
        assert!(p.round_ms > 42.);
        assert_eq!(layers(&p), layers(&choose(&[card(gib, FAST)], &remotes, 512).unwrap()));
    }
}

#[test]
fn a_worker_without_use_stays_out_unless_required() {
    let mut remotes = [remote(30, FAST, 42.), remote(30, FAST, 400.)];
    let used = |p: &Plan, w| p.ranges.iter().any(|r| r.worker == w);
    let p = choose(&[card(30, FAST)], &remotes, 512).unwrap();
    assert!(used(&p, 0) && !used(&p, 1));
    remotes[1].required = true;
    assert!(used(&choose(&[card(30, FAST)], &remotes, 512).unwrap(), 1));
}

#[test]
fn too_little_memory_is_an_error() {
    assert!(choose(&[card(10, FAST)], &[remote(10, FAST, 42.)], 512).is_err());
    assert!(choose(&[card(30, FAST)], &[remote(1, FAST, 42.)], 512).is_err());
    assert!(choose(&[card(30, FAST)], &[], 512).is_err());
    let none = Remote { cards: vec![Card { ends: vec![], speed: FAST }], ..remote(30, FAST, 42.) };
    assert!(choose(&[card(30, FAST)], &[none], 512).is_err());
    let broken = Remote { link: Link { rtt_ms: f64::NAN, up_mbps: 1., down_mbps: 1. }, ..remote(30, FAST, 1.) };
    assert!(choose(&[card(30, FAST)], &[broken], 512).is_err());
}

#[test]
fn a_computer_with_several_cards_is_one_stop() {
    let pair = Remote { cards: vec![card(14, FAST), card(14, FAST)], ..remote(14, FAST, 42.) };
    let p = choose(&[card(14, FAST), card(14, FAST)], &[pair], 512).unwrap();
    let [r] = &p.ranges[..] else { panic!("{:?}", p.ranges) };
    let ([own], [cut]) = (&p.cuts[..], &r.cuts[..]) else { panic!("{:?}", p.ranges) };
    assert!(*own < r.first && r.first < *cut && *cut < r.end && r.end == 38);
    // One trip, and not one for each card.
    assert!(p.round_ms > 42. && p.round_ms < 84.);
}

#[test]
fn a_larger_tile_hides_the_way_there_and_back() {
    let time = |rows| choose(&[card(30, FAST)], &[remote(30, FAST, 42.)], rows).unwrap();
    // With 16 rows at once, every 16 rows wait for the whole way.
    assert!(time(16).batch_ms > 42. + 28. * FAST.prompt);
    let big = time(512).batch_ms;
    assert!(big > 28. * FAST.prompt && big < time(16).batch_ms - 30.);
    assert_eq!(time(16).round_ms, time(512).round_ms);
}
