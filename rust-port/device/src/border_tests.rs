use super::*;
use moenet_reference::hierarchy::Padding;

fn session(layer: usize) -> Session {
    Session::new(layer, [0; 16], Padding::Bucket16, &[2, 5, 511]).unwrap()
}

fn stage(first: usize, end: usize) -> Stage {
    serde_json::from_value(serde_json::json!({
        "first":first, "end":end,
        "device":{"backend":"cuda","index":0,"product":"GPU","budget_mib":4096,"path":"matrix"}
    }))
    .unwrap()
}

#[test]
fn worker_edges_are_external_and_distinct() -> Result<()> {
    let mut edges = Borders {
        incoming: Some(session(2)),
        outgoing: Some(session(3)),
    };
    let mut s = stage(4, 5);
    edges.check(&s, Family::Flash)?;
    assert!(edges.check(&s, Family::Nano).is_err());
    assert!(edges.check(&stage(3, 5), Family::Flash).is_err());
    assert!(edges.check(&stage(4, 7), Family::Flash).is_err());
    assert!(edges.check(&stage(4, 4), Family::Flash).is_err());
    s.device.path = Some("direct".into());
    assert!(edges.check(&s, Family::Flash).is_err());
    s.device.path = Some("auto".into());
    edges.check(&s, Family::Flash)?;
    edges.check_position(true, true)?;
    assert!(edges.check_position(false, true).is_err());
    assert!(edges.check_position(true, false).is_err());
    let outgoing = Borders {
        incoming: None,
        outgoing: edges.outgoing.take(),
    };
    edges.check_position(true, false)?;
    outgoing.check_position(false, true)?;
    assert!(outgoing.check_position(true, false).is_err());
    assert!(edges.check_position(false, true).is_err());
    Borders::default().check_position(false, false)?;
    Ok(())
}

#[test]
fn sender_adds_no_mixer_and_owner_skips_gate() -> Result<()> {
    let f = Family::Flash;
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    // One recurrent and one attention block.
    for (layer, block) in [(2, 4), (4, 7)] {
        let tx = Borders {
            incoming: None,
            outgoing: Some(session(layer)),
        };
        let rx = Borders {
            incoming: Some(session(layer)),
            outgoing: None,
        };
        let first = f.routed()[layer - 2];
        let normal = layout(first..block, f, limits)?;
        let extra = layout_for(first..block, f, limits, &tx)?;
        assert_eq!(extra.state, normal.state);
        let tail = extra.layers.last().unwrap();
        assert_eq!(tail.block.id, block);
        assert_eq!(tail.persistent, [0; 3]);
        assert_eq!(tail.vectors.len(), 3);
        assert!(tail.vectors.contains_key("exp_probs_b.bias"));
        let b = f.block(block)?;
        let shapes = |edges: &Borders| -> Result<BTreeSet<&'static str>> {
            Ok(edges
                .shapes(&f.config(), b)?
                .into_iter()
                .map(|s| s.name)
                .collect())
        };
        let first_set = shapes(&tx)?;
        let second_set = shapes(&rx)?;
        assert_eq!(first_set.len(), 7);
        assert_eq!(
            first_set
                .union(&second_set)
                .copied()
                .collect::<BTreeSet<_>>(),
            shapes(&Borders::default())?
        );
        assert_eq!(
            first_set
                .difference(&second_set)
                .copied()
                .collect::<Vec<_>>(),
            ["exp_probs_b.bias", "ffn_gate_inp.weight"]
        );
        let owner = layout_for(block..block + 1, f, limits, &rx)?;
        let ordinary = layout(block..block + 1, f, limits)?;
        assert_eq!(owner.state, ordinary.state);
        assert!(owner.words < ordinary.words);
    }
    Ok(())
}

#[test]
fn validates_exact_jobs_before_dispatch() -> Result<()> {
    let owner = Borders {
        incoming: Some(session(2)),
        outgoing: None,
    };
    let mut m = Message {
        ids: (0..10).cycle().take(20).collect(),
        weights: vec![0.316; 20],
        places: vec![2, 5, 12, 15],
        products: vec![-0.0; 4 * 1536],
    };
    owner.check_message(2, Some(&m))?;
    assert!(owner.check_message(2, None).is_err());
    assert!(owner.check_message(1, Some(&m)).is_err());
    assert!(Borders::default().check_message(2, Some(&m)).is_err());
    m.places.swap(0, 1);
    assert!(owner.check_message(2, Some(&m)).is_err());
    m.places.swap(0, 1);
    m.products[1536] = f32::NAN;
    assert!(owner.check_message(2, Some(&m)).is_err());
    m.ids = (10..20).cycle().take(20).collect();
    m.places.clear();
    m.products.clear();
    owner.check_message(2, Some(&m))?;
    Ok(())
}

#[test]
fn helpers_keep_only_their_complement() -> Result<()> {
    let f = Family::Flash;
    let mut s = stage(4, 5);
    let edges = Borders {
        incoming: Some(session(2)),
        outgoing: Some(session(3)),
    };
    s.helpers.push(
        serde_json::from_value(serde_json::json!({
            "device":{"backend":"cuda","index":1,"product":"GPU","budget_mib":4096,"path":"matrix"},
            "blocks":{"4":[0,1,6]}
        }))
        .unwrap(),
    );
    let mut splits = Split::prepare(&s, f, &edges)?;
    assert_eq!(
        splits.remove(&4).unwrap().shares().collect::<Vec<_>>(),
        [(0, 506), (1, 3)]
    );
    assert_eq!(
        splits.remove(&5).unwrap().shares().collect::<Vec<_>>(),
        [(0, 3)]
    );
    s.expert_slots = Some(2);
    let mut splits = Split::prepare(&s, f, &edges)?;
    assert_eq!(
        splits.remove(&4).unwrap().shares().collect::<Vec<_>>(),
        [(0, 2), (1, 3)]
    );
    assert_eq!(
        splits.remove(&5).unwrap().shares().collect::<Vec<_>>(),
        [(0, 2)]
    );
    s.helpers[0].blocks.insert(4, vec![2]);
    assert!(Split::prepare(&s, f, &edges).is_err());
    s.helpers[0]
        .blocks
        .insert(4, (0..512).filter(|id| ![2, 5, 511].contains(id)).collect());
    assert!(Split::prepare(&s, f, &edges).is_err());
    Ok(())
}
