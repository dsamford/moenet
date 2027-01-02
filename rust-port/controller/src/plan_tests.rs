use super::*;

fn choose(local: &[Card], remotes: &[Remote], rows: u32, frames: u32) -> Result<Plan> {
    super::choose(Family::Nano, local, remotes, rows, frames, 4, 0)
}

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
        let p = choose(&[card(gib, FAST)], &remotes, 512, 1).unwrap();
        // The ranges follow each other up to the last routed block.
        let ends: Vec<_> = p.ranges.iter().map(|r| r.end).collect();
        assert_eq!(ends.last(), Some(&38));
        assert!(p.ranges.windows(2).all(|w| w[0].end == w[1].first));
        for r in &p.ranges {
            let at = |b| (0..=28).find(|&l| block(Family::Nano, l) == Some(b)).unwrap();
            assert!(at(r.end) <= remotes[r.worker].cards[0].ends[at(r.first)]);
        }
        assert!(p.round_ms > 42.);
        assert_eq!(layers(&p), layers(&choose(&[card(gib, FAST)], &remotes, 512, 1).unwrap()));
    }
}

#[test]
fn a_worker_without_use_stays_out_unless_required() {
    let mut remotes = [remote(30, FAST, 42.), remote(30, FAST, 400.)];
    let used = |p: &Plan, w| p.ranges.iter().any(|r| r.worker == w);
    let p = choose(&[card(30, FAST)], &remotes, 512, 1).unwrap();
    assert!(used(&p, 0) && !used(&p, 1));
    remotes[1].required = true;
    assert!(used(&choose(&[card(30, FAST)], &remotes, 512, 1).unwrap(), 1));
}

/// A card as the engine calculated it on 1 January 2027: calibrated Nano,
/// 16,384 tokens of context, tiles of 512 rows. `first` layers fit with the
/// front of the model, or `most` anywhere, and from `rest` on all the others.
fn real(first: usize, most: usize, rest: usize) -> Card {
    let ends = (0..28).map(|l| if first > 0 { if l == 0 { first } else { l } } else if l >= rest { 28 } else { l + most });
    Card { ends: ends.collect(), speed: FAST }
}

#[test]
fn two_real_cards_hold_nano() {
    // 29,700 MiB of a 32 GB card, and 25,200 beside a drafter.
    let (whole, drafted, worker) = (|| real(15, 0, 0), || real(12, 0, 0), || real(0, 16, 12));
    // 22,500 and 23,300 MiB of a 24 GB card, 30,700 and 31,400 of a 32 GB card.
    let (small, smaller) = (|| real(11, 0, 0), || real(0, 12, 16));
    let link = Link { rtt_ms: 0.2, up_mbps: 9000., down_mbps: 9000. };
    let way = Way { local: true, format: class::Format::Float32 };
    let split = |local: Card, card: Card| {
        let remote = Remote { cards: vec![card], link, way, required: true };
        choose(&[local], &[remote], 512, 1).map(|p| layers(&p)).map_err(|e| e.to_string())
    };
    // Counted in blocks: 15 is the block after 10 routed layers, and so on.
    for (local, card, most_here) in [(whole(), worker(), 15), (drafted(), worker(), 12), (small(), real(0, 17, 11), 11), (real(16, 0, 0), smaller(), 16)] {
        let least_here = (0..=28).find(|&l| l == 28 || card.ends[l] == 28).unwrap();
        let got = split(local, card).unwrap();
        let at = (0..=28).find(|&l| block(Family::Nano, l) == Some(got[0].1)).unwrap();
        assert!(got.len() == 1 && got[0].2 == 38 && (least_here..=most_here).contains(&at), "{got:?}");
    }
    // One layer too many, in each direction.
    let why = split(small(), worker()).unwrap_err();
    assert!(why.contains("the first 11 of 28") && why.contains("at most 16."), "{why}");
    assert!(split(whole(), smaller()).is_err());
    // A third machine closes the gap.
    let all = [worker(), smaller()].map(|card| Remote { cards: vec![card], link, way, required: false });
    assert_eq!(choose(&[small()], &all, 512, 1).unwrap().ranges.len(), 2);
}

#[test]
fn too_little_memory_is_an_error() {
    assert!(choose(&[card(10, FAST)], &[remote(10, FAST, 42.)], 512, 1).is_err());
    assert!(choose(&[card(30, FAST)], &[remote(1, FAST, 42.)], 512, 1).is_err());
    assert!(choose(&[card(30, FAST)], &[], 512, 1).is_err());
    let none = Remote { cards: vec![Card { ends: vec![], speed: FAST }], ..remote(30, FAST, 42.) };
    assert!(choose(&[card(30, FAST)], &[none], 512, 1).is_err());
    let broken = Remote { link: Link { rtt_ms: f64::NAN, up_mbps: 1., down_mbps: 1. }, ..remote(30, FAST, 1.) };
    assert!(choose(&[card(30, FAST)], &[broken], 512, 1).is_err());
}

#[test]
fn a_computer_with_several_cards_is_one_stop() {
    let pair = Remote { cards: vec![card(14, FAST), card(14, FAST)], ..remote(14, FAST, 42.) };
    let p = choose(&[card(14, FAST), card(14, FAST)], &[pair], 512, 1).unwrap();
    let [r] = &p.ranges[..] else { panic!("{:?}", p.ranges) };
    let ([own], [cut]) = (&p.cuts[..], &r.cuts[..]) else { panic!("{:?}", p.ranges) };
    assert!(*own < r.first && r.first < *cut && *cut < r.end && r.end == 38);
    // One trip, and not one for each card.
    assert!(p.round_ms > 42. && p.round_ms < 84.);
}

#[test]
fn a_larger_tile_hides_the_way_there_and_back() {
    let time = |rows| choose(&[card(30, FAST)], &[remote(30, FAST, 42.)], rows, 1).unwrap();
    // With 16 rows at once, every 16 rows wait for the whole way.
    assert!(time(16).batch_ms > 42. + 28. * FAST.prompt);
    let big = time(512).batch_ms;
    assert!(big > 28. * FAST.prompt && big < time(16).batch_ms - 30.);
    assert_eq!(time(16).round_ms, time(512).round_ms);
}

#[test]
fn the_estimate_counts_the_bytes_that_are_sent() {
    // 200 Mbit/s are 25,000 bytes per ms. A frame of 16 rows has 589,840 bytes
    // with 32-bit values and 165,904 with 8-bit values, and goes both ways.
    let time = |format| {
        let way = Way { local: false, format };
        choose(&[card(30, FAST)], &[Remote { way, ..remote(30, FAST, 42.) }], 16, 1).unwrap()
    };
    let (float32, int8) = (time(class::Format::Float32), time(class::Format::Int8));
    assert!((float32.batch_ms - int8.batch_ms - 2. * (589_840. - 165_904.) / 25_000.).abs() < 0.01);
    assert!(float32.round_ms > int8.round_ms);
}

#[test]
fn with_several_tiles_on_the_way_the_slowest_part_counts() {
    let time = |rows, frames| choose(&[card(30, FAST)], &[remote(30, FAST, 42.)], rows, frames).unwrap();
    let (one, usual) = (time(512, 1), time(512, 128));
    // Each card's own time instead of the sum and the way.
    assert!(one.batch_ms > 28. * FAST.prompt && usual.batch_ms < one.batch_ms * 0.7);
    assert!(usual.batch_ms >= 14. * FAST.prompt);
    assert_eq!(one.round_ms, usual.round_ms);
    // Fewer messages than one tile has still send whole tiles.
    assert_eq!(time(512, 8).batch_ms, one.batch_ms);
    assert!(time(16, u32::MAX).batch_ms.is_finite());
}

#[test]
fn flash_covers_the_full_middle_and_costs_its_actual_residual_width() {
    let card = |n: usize| Card { ends: (0..36).map(|l| (l + n).min(36)).collect(), speed: FAST };
    let w = |n| Remote { cards: vec![card(n)], required: true, ..remote(10, FAST, 42.) };
    let run = |workers: &[Remote], decode| super::choose(Family::Flash, &[card(0)], workers, 256, 1, decode, 0);
    assert!(run(&[w(17),w(18)],1).is_err());
    let mut workers = [w(18),w(18)];
    let p = run(&workers,1).unwrap();
    assert_eq!(p.ranges.len(), 2);
    assert_eq!((p.ranges[0].first, p.ranges[0].end, p.ranges[1].first, p.ranges[1].end), (3,27,27,50));
    // One INT8 residual row in each direction, request and reply headers
    // per worker. Both 200 Mbit/s paths transfer 25,000 bytes per ms.
    let expected = 36. * FAST.answer + 2. * (42. + (2. * 19008. + 16. + 48.) / 25000.);
    assert!((p.round_ms - expected).abs() < 1e-9);
    let mtp = run(&workers,4).unwrap();
    assert!(mtp.round_ms > p.round_ms);
    for w in &mut workers {
        w.way.format = class::Format::Float32;
    }
    let float = run(&workers,4).unwrap();
    assert!(float.round_ms > mtp.round_ms && float.batch_ms > mtp.batch_ms);
}

#[test]
fn helper_blocks_cannot_be_assigned_to_a_worker() {
    let local = [Card { ends: (0..36).map(|l| if l == 0 { 8 } else { l }).collect(), speed: SLOW }];
    let worker = Remote { cards: vec![Card { ends: vec![36; 36], speed: FAST }], ..remote(10,FAST,42.) };
    let workers = [worker];
    let run = |n| super::choose(Family::Flash, &local, &workers, 256, 1, 1, n);
    assert_eq!(run(0).unwrap().ranges[0].first,3);
    assert_eq!(run(8).unwrap().ranges[0].first,13);
    assert!(run(9).is_err());
}

#[test]
fn only_one_local_card_may_go_without_flash_layers() {
    let card = |n: usize| Card { ends: (0..36).map(|l| (l + n).min(36)).collect(), speed: FAST };
    let workers = [Remote { cards: vec![card(18), card(18)], ..remote(10, FAST, 42.) }];
    let run = |local: &[Card]| super::choose(Family::Flash, local, &workers, 256, 1, 1, 0);
    let p = run(&[card(0)]).unwrap();
    assert_eq!(p.ranges, [Range { worker: 0, first: 3, end: 50, cuts: vec![27] }]);
    assert!(run(&[card(0), card(0)]).is_err() && run(&[card(4), card(0)]).is_err());
    let p = run(&[card(4), card(4)]).unwrap();
    assert!(p.cuts.len() == 1 && p.ranges[0].cuts.len() == 1 && p.ranges[0].end == 50);
}

/// A worker with all files, and one with those from routed layer `from` on.
fn some_files(whole: usize, from: usize, most: usize) -> [Remote; 2] {
    let ends = |from: usize, most: usize| (0..36).map(|l| if l < from { l } else { (l + most).min(36) }).collect();
    let card = |from, most| vec![Card { ends: ends(from, most), speed: FAST }];
    [Remote { cards: card(0, whole), ..remote(30, FAST, 30.) }, Remote { cards: card(from, most), ..remote(30, FAST, 60.) }]
}

#[test]
fn single_layers_only_go_where_their_files_are() {
    let local = || [Card { ends: (0..36).map(|l| (l + 5).min(36)).collect(), speed: FAST }];
    for turned in [false, true] {
        let mut all = some_files(29, 32, 2);
        if turned {
            all.reverse();
        }
        let p = super::choose(Family::Flash, &local(), &all, 256, 1, 1, 0).unwrap();
        let [a, b] = &p.ranges[..] else { panic!("{:?}", p.ranges) };
        assert_eq!((a.worker, b.worker), if turned { (1, 0) } else { (0, 1) });
        assert!(a.end == b.first && b.first >= 48 && b.end == 50, "{:?}", p.ranges);
    }
}

#[test]
fn a_refusal_names_the_blocks_that_nobody_has() {
    let local = [Card { ends: (0..36).map(|l| (l + 5).min(36)).collect(), speed: FAST }];
    let [whole, some] = some_files(29, 32, 2);
    let why = |all: &[Remote]| super::choose(Family::Flash, &local, all, 256, 1, 1, 0).err().unwrap();
    let e = why(&[some]);
    assert!(e.is::<Absent>() && e.to_string().contains("the blocks 9-44. This machine can hold the first 5 of 36"), "{e}");
    // Each block is there, but not all at once.
    let e = why(&[whole]);
    assert!(!e.is::<Absent>() && e.to_string().contains("don't fit"), "{e}");
    let hole = Remote { cards: vec![Card { ends: (0..36).map(|l| if [7, 20, 21].contains(&l) { l } else { l + 1 }).collect(), speed: FAST }], ..remote(30, FAST, 1.) };
    let e = why(&[hole]).to_string();
    assert!(e.contains("the blocks 12, 29-31. "), "{e}");
}

#[test]
fn a_slow_link_leaves_the_layers_evenly_divided() {
    // With 32-bit values, the link is slower than any division of the layers.
    // So many plans take the same time, and the cards should work equally.
    let way = Way { local: false, format: class::Format::Float32 };
    let two = || vec![card(30, FAST), card(30, FAST)];
    let p = choose(&two(), &[Remote { cards: two(), way, ..remote(30, FAST, 42.) }], 512, 128).unwrap();
    let [r] = &p.ranges[..] else { panic!("{:?}", p.ranges) };
    let layer = |b: &usize| (0..=28).find(|&l| block(Family::Nano, l) == Some(*b)).unwrap();
    assert_eq!([&p.cuts[0], &r.first, &r.cuts[0], &r.end].map(layer), [7, 14, 21, 28]);
}

/// One or several machines with many cards, for Flash. Each card gets layers.
#[test]
fn sixteen_cards_in_one_machine() {
    let c = |most: usize| Card { ends: (0..36).map(|l| (l + most).min(36)).collect(), speed: FAST };
    let many = |n: usize, most, rtt_ms| Remote { cards: vec![c(most); n], ..remote(30, FAST, rtt_ms) };
    let began = std::time::Instant::now();
    let p = super::choose(Family::Flash, &[c(2)], &[many(16, 3, 1.)], 256, 1, 4, 0).unwrap();
    assert_eq!((p.ranges.len(), p.ranges[0].cuts.len()), (1, 15));
    let all: Vec<_> = (0..5).map(|i| many(crate::offer::CARDS, 1, 10. + f64::from(i))).collect();
    // Two of them are needed here, and then there's work for 32 cards and ours.
    assert!(super::choose(Family::Flash, &[c(4)], &all, 256, 1, 4, 0).is_ok());
    println!("planned in {:?}", began.elapsed());
}
