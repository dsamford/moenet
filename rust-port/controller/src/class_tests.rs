use super::*;

const A: u128 = 0xa;

/// Before the two sides agree. 0: no limit.
pub fn limited_line(mbps: u32) -> Arc<Line> {
    Links::new(Rules { internet_mbps: (mbps > 0).then_some(mbps), ..Rules::default() }).line(A)
}

fn ends(here: &str, there: &str) -> Ends {
    Ends { here: here.parse().ok(), there: there.parse().ok() }
}

fn rules(local: &[&str], internet: &[&str]) -> Rules {
    let list = |l: &[&str]| l.iter().map(|s| s.to_string()).collect();
    Rules { local: list(local), internet: list(internet), ..Rules::default() }.check().unwrap()
}

#[test]
fn the_owner_comes_first_then_the_address_then_the_delay() {
    use Class::*;
    use Reason::*;
    let (near, far) = (Duration::from_millis(1), Duration::from_millis(6));
    let code = crypto::code_text(A);
    let view = |r: &Rules, e, d| {
        let v = r.view(A, e, d).check().unwrap();
        (v.class, v.reason)
    };
    let none = Rules::default();
    let lan = ends("192.168.1.2", "192.168.1.3");
    assert_eq!(view(&none, lan, near), (Local, PrivateNear));
    assert_eq!(view(&none, lan, far), (Internet, PrivateFar));
    for (a, b) in [("192.168.1.2", "8.8.8.8"), ("8.8.8.8", "10.0.0.1"), ("10.0.0.1", "100.64.0.1"), ("10.0.0.1", "172.32.0.1"), ("x", "10.0.0.1")] {
        assert_eq!(view(&none, ends(a, b), near), (Internet, PublicAddress), "{a} {b}");
    }
    for (a, b) in [("127.0.0.1", "127.0.0.1"), ("::1", "::1"), ("fd00::1", "fe80::2"), ("::ffff:10.0.0.1", "169.254.3.3"), ("172.31.0.1", "10.9.9.9")] {
        assert_eq!(view(&none, ends(a, b), near), (Local, PrivateNear), "{a} {b}");
    }
    // The most exact entry wins.
    let public = ends("10.0.0.2", "8.8.8.8");
    for (local, internet, class) in [
        (vec!["all"], vec!["8.8.8.0/24"], Internet),
        (vec!["8.8.8.0/24"], vec!["8.0.0.0/8"], Local),
        (vec!["8.8.8.8"], vec!["8.8.8.8/32"], Local),
        (vec!["8.8.8.8"], vec![code.as_str()], Internet),
        (vec![code.as_str()], vec!["all"], Local),
        (vec!["::ffff:8.8.8.8"], vec![], Local),
        (vec!["0.0.0.0/0"], vec!["::/0"], Local),
        // Two spellings of the same subnet.
        (vec!["8.8.8.0/24"], vec!["8.8.8.9/24"], Internet),
    ] {
        assert_eq!(view(&rules(&local, &internet), public, far), (class, Peer), "{local:?} {internet:?}");
    }
    assert_eq!(view(&rules(&["9.0.0.0/8"], &[]), public, near), (Internet, PublicAddress));
    let bound = Rules { local_address: "10.0.0.2".parse().ok(), internet_address: "10.0.0.3".parse().ok(), ..Rules::default() };
    assert_eq!(view(&bound, ends("10.0.0.2", "8.8.8.8"), far), (Local, Bound));
    assert_eq!(view(&bound, ends("10.0.0.3", "10.0.0.9"), near), (Internet, Bound));
}

/// Carries the notes between two sides in both orders.
fn talk(a: &Line, b: &Line, ea: Ends, eb: Ends, a_first: bool) {
    let mut to_b = vec![a.start(ea)];
    let mut to_a = vec![b.start(eb)];
    while !to_a.is_empty() || !to_b.is_empty() {
        for side in [a_first, !a_first] {
            let (from, to, line) = if side { (&mut to_b, &mut to_a, b) } else { (&mut to_a, &mut to_b, a) };
            for s in std::mem::take(from) {
                // As text, like over the connection.
                let s = serde_json::from_str(&json!(s).to_string()).unwrap();
                to.extend(line.take(s).unwrap());
            }
        }
    }
}

#[test]
fn both_sides_reach_the_same_class_and_keep_their_own_limits() {
    let mine = |r: Rules| Rules { local_mbps: Some(900), internet_mbps: Some(40), ..r };
    let (lan, public) = (ends("10.0.0.1", "10.0.0.2"), ends("10.0.0.1", "8.8.8.8"));
    let cases = [
        (rules(&[], &[]), rules(&[], &[]), lan, Class::Local, true),
        (rules(&[], &[]), rules(&[], &[]), public, Class::Internet, false),
        (rules(&[], &[]), rules(&[], &["all"]), lan, Class::Internet, false),
        (rules(&["all"], &[]), rules(&[], &[]), public, Class::Local, true),
        // The other owner says local, but this side sees the internet. Its
        // own limit stays.
        (rules(&[], &[]), rules(&["all"], &[]), public, Class::Local, false),
        // Nobody overrules an owner who says internet.
        (rules(&[], &["all"]), rules(&["all"], &[]), lan, Class::Internet, false),
    ];
    for (ours, theirs, seen, class, lifted) in cases {
        for a_first in [true, false] {
            let a = Links::new(mine(ours.clone())).line(A);
            let b = Links::new(theirs.clone()).line(0xb);
            assert_eq!(a.class(), None);
            talk(&a, &b, seen, lan, a_first);
            assert_eq!((a.class(), b.class()), (Some(class), Some(class)));
            assert!(std::ptr::eq(a.budget(), &*a.budgets[usize::from(lifted)]));
            // A new connection begins again.
            a.start(seen);
            assert_eq!(a.class(), None);
            assert!(std::ptr::eq(a.budget(), &*a.budgets[0]));
        }
    }
}

#[test]
fn a_hostile_side_cant_send_more_than_its_part() {
    let good = View { class: Class::Local, reason: Reason::Peer };
    let bad = |first: &[Say], last: Say| {
        let l = limited_line(0);
        l.start(ends("10.0.0.1", "10.0.0.2"));
        for s in first {
            l.take(*s).unwrap();
        }
        assert!(l.take(last).is_err(), "{first:?} {last:?}");
    };
    bad(&[], Say::Ping(1));
    bad(&[], Say::Pong(1));
    bad(&[Say::Ping(0)], Say::Ping(0));
    bad(&[Say::Ping(0), Say::Ping(1), Say::Ping(2)], Say::Ping(3));
    bad(&[Say::Pong(0)], Say::Pong(0));
    bad(&[Say::Pong(0), Say::Pong(1), Say::Pong(2)], Say::Pong(3));
    bad(&[Say::View(good)], Say::View(good));
    for reason in [Reason::PrivateFar, Reason::PublicAddress] {
        bad(&[], Say::View(View { class: Class::Local, reason }));
    }
    bad(&[], Say::View(View { class: Class::Internet, reason: Reason::PrivateNear }));
    for text in [r#"{"view":{"class":"lan","reason":"peer"}}"#, r#"{"view":{"class":"local","reason":"peer","x":1}}"#, r#"{"ping":-1}"#, r#"{"ping":4294967296}"#, "null", r#""ping""#] {
        assert!(serde_json::from_str::<Say>(text).is_err(), "{text}");
    }
}

#[test]
fn the_owners_file() {
    let dir = std::env::temp_dir().join(format!("moenet-links-{}", crypto::hex(&crypto::random::<8>().unwrap())));
    let set = |pairs: &[(&str, &str)]| change(&dir, &pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect());
    assert_eq!(set(&[]).unwrap(), Rules::default());
    // 8-bit values aren't proven yet.
    for c in [Class::Local, Class::Internet] {
        assert_eq!(Rules::default().formats(c), Formats::both(Format::Float32));
    }
    assert!(set(&[("local", "all")]).is_err());
    std::fs::create_dir_all(state::folder(&dir)).unwrap();
    set(&[("local", "192.168.1.0/24, FD00::/8"), ("internet-mbps", "50"), ("internet-address", "192.168.1.7")]).unwrap();
    let r = set(&[("local-format", "int8"), ("internet-format", "int8,float32")]).unwrap();
    assert_eq!(r, Rules::open(&dir).unwrap());
    assert_eq!((r.local.len(), r.internet_mbps, r.local_formats), (2, Some(50), Formats::both(Format::Int8)));
    assert_eq!(r.formats(Class::Internet), Formats { prompt: Format::Int8, answer: Format::Float32 });
    for wrong in [
        ("internet", "192.168.1.0/24"), ("local", "10.0.0.0/33"), ("local", "::ffff:10.0.0.0/8"), ("local", "house"), ("local", ""),
        ("internet-mbps", "0"), ("internet-mbps", "100001"), ("internet-mbps", "1.5"), ("local-address", "192.168.1.7"),
        ("local-address", "host"), ("local-format", "int4"), ("x", "1"),
    ] {
        assert!(set(&[wrong]).is_err(), "{wrong:?}");
        assert_eq!(r, Rules::open(&dir).unwrap());
    }
    assert_eq!(set(&FLAGS.map(|f| (f, "auto"))).unwrap(), Rules::default());
    std::fs::remove_dir_all(dir).unwrap();
}
