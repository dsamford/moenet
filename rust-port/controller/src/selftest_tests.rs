use super::*;

#[test]
fn the_blocks_fit_the_file() {
    let all: Vec<usize> = (0..40).collect();
    for (file, blocks) in [
        (&all[..], &[3, 4][..]), (&[7], &[7]), (&[5, 6], &[5]), (&[17, 18, 19], &[17, 18]), (&[0, 1, 2], &[]), (&[], &[]), (&[99], &[]),
    ] {
        assert_eq!(choose(file), blocks, "{file:?}");
    }
}

#[test]
fn every_kind_of_attention_is_tested() {
    let both = json!({"attention": ["exact", "precise"]});
    assert_eq!(kinds(&both, "auto", None), [Some("exact"), Some("precise")]);
    for (path, owner) in [("direct", None), ("auto", Some(Attention::Exact))] {
        assert_eq!(kinds(&both, path, owner), [Some("exact")]);
    }
    assert_eq!(kinds(&json!({"attention": ["exact"]}), "auto", None), [Some("exact")]);
    assert_eq!(kinds(&json!({}), "auto", None), [None]);
    assert!(attends(3) != attends(4));
}

#[test]
fn planted_errors_are_found() {
    let x = inputs(ROWS);
    let rms = (x.iter().map(|v| f64::from(v * v)).sum::<f64>() / x.len() as f64).sqrt();
    assert!((0.99..1.01).contains(&rms), "{rms}");
    // The blocks' change is a quarter of the input, as measured.
    let right: Vec<f32> = x.iter().zip(x.iter().skip(7).chain(&x)).map(|(a, b)| a + b / 4.).collect();
    judge(&x, &right, &right).unwrap();
    let near: Vec<f32> = right.iter().zip(x.iter().skip(99).chain(&x)).map(|(a, b)| a + b / 1000.).collect();
    let (middle, worst) = judge(&x, &right, &near).unwrap();
    assert!(middle > 0.003 && worst < 0.005);

    let bad = |change: &dyn Fn(&mut Vec<f32>)| {
        let mut y = right.clone();
        change(&mut y);
        judge(&x, &right, &y).unwrap_err().to_string()
    };
    let last = (ROWS - 1) * ROW;
    for (name, change) in [
        ("rows of the neighbour", &(|y: &mut Vec<f32>| y.rotate_left(ROW)) as &dyn Fn(&mut Vec<f32>)),
        ("one row unchanged", &|y| y[last..].copy_from_slice(&x[last..])),
        ("one value isn't a number", &|y| y[last] = f32::NAN),
        ("one value is infinite", &|y| y[5] = f32::INFINITY),
        ("a part of one row", &|y| y[last..last + 64].fill(0.)),
        ("a small error everywhere", &|y| y.iter_mut().for_each(|v| *v *= 1.01)),
    ] {
        assert!(bad(change).contains("differ too much"), "{name}");
    }
    for n in [0, 1, last, ROWS * ROW - 1] {
        assert!(bad(&|y| y.truncate(n)).contains("missing"), "{n}");
    }
}

#[test]
fn a_pass_is_for_one_engine_model_card_and_driver() {
    let file = |c: &str| offer::File { file: "/x".into(), sha256: c.repeat(64) };
    let (a, b) = (file("a"), file("b"));
    let device = json!({"backend": "hip", "index": 0, "pci": "1"});
    let card = json!({"product": "Card", "free": 5, "driver": "1"});
    let id = |engine, model, device: &Value, card: &Value, system: &str| {
        identity(&Subject { engine, model, device: device.clone(), attention: None, skip: false }, card, &[system.into()]).unwrap()
    };
    let first = id(&a, &a, &device, &card, "6.1");
    assert_eq!(first, id(&a, &a, &device, &json!({"product": "Card", "free": 9, "driver": "1"}), "6.1"));
    for other in [
        id(&b, &a, &device, &card, "6.1"), id(&a, &b, &device, &card, "6.1"), id(&a, &a, &json!({"pci": "2"}), &card, "6.1"),
        id(&a, &a, &device, &json!({"product": "Card", "driver": "2"}), "6.1"), id(&a, &a, &device, &card, "6.2"),
    ] {
        assert_ne!(first, other);
    }
    #[cfg(unix)]
    assert!(system().unwrap().iter().any(|s| !s.is_empty()));
}
