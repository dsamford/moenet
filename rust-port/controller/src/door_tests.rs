use super::*;

fn door() -> (Here, crate::state::tests::Folder) {
    let f = crate::state::tests::Folder::new();
    crate::state::Lock::take(&f.0).unwrap();
    let shared = Shared::new(&Identity::open(&f.0).unwrap()).unwrap();
    (Rc::new(RefCell::new(Door::new(shared))), f)
}
fn v4(n: u32) -> IpAddr {
    IpAddr::V4(std::net::Ipv4Addr::from_bits(0x0a00_0000 + n))
}
fn v6(home: u128, rest: u128) -> IpAddr {
    IpAddr::V6(std::net::Ipv6Addr::from_bits(0x2001_0db8 << 96 | home << 64 | rest))
}

#[test]
fn strangers_cannot_take_members_places() {
    let (d, _f) = door();
    // Every place for strangers is taken, and all their handshakes are used up.
    let seats: Vec<_> = (0..200).filter_map(|i| Seat::take(&d, v4(i / 5), false)).collect();
    assert_eq!(seats.len(), 64);
    assert!(Seat::take(&d, v4(999), false).is_none());
    let given = (0..200).filter(|i| d.borrow_mut().may_shake(v4(*i), false)).count();
    assert!((40..45).contains(&given), "{given}");
    // A home with several workers still gets in.
    let member: Vec<_> = (0..20).filter_map(|_| Seat::take(&d, v4(7), true)).collect();
    assert_eq!(member.len(), 16);
    assert!((0..16).all(|_| d.borrow_mut().may_shake(v4(7), true)));
    drop(seats);
    drop(member);
    assert!((0..4).all(|i| Seat::take(&d, v4(i), i % 2 == 0).is_some()));
}

#[test]
fn one_address_or_network_has_its_own_limits() {
    let (d, _f) = door();
    let seats: Vec<_> = (0..9).map(|_| Seat::take(&d, v4(1), false)).collect();
    assert_eq!(seats.iter().flatten().count(), 4);
    // The same /64, then other homes in the same /48.
    let six: Vec<_> = (0..100).map(|i| Seat::take(&d, v6(i / 10, i), false)).collect();
    assert!(six[..4].iter().all(Option::is_some) && six[4..10].iter().all(Option::is_none));
    assert_eq!(six.iter().flatten().count(), 16);
    // A refused one leaves no place behind.
    drop((seats, six));
    assert_eq!((0..100).filter_map(|i| Seat::take(&d, v4(i), false)).collect::<Vec<_>>().len(), 64);
    let given = |f: &dyn Fn(u128) -> IpAddr| (0..30).filter(|i| d.borrow_mut().may_shake(f(*i), false)).count();
    assert!((10..12).contains(&given(&|_| v4(1))));
    assert!((10..12).contains(&given(&|i| v6(i, i))));
}

/// Too many addresses to remember don't cost more memory.
#[test]
fn the_list_of_addresses_has_an_end() {
    let (d, _f) = door();
    for i in 0..3 * ADDRESSES as u32 {
        d.borrow_mut().may_shake(v4(i), false);
    }
    assert!(d.borrow().addresses.len() <= ADDRESSES);
    // Members have a list of their own.
    assert!(!d.borrow_mut().may_shake(v4(999_999), false) && d.borrow_mut().may_shake(v4(999_999), true));
}

#[test]
fn no_address_hides_the_others_lines() {
    let mut n = Noise::default();
    let mut shown = |ip| (0..50).filter(|_| n.may(ip) == Some(true)).count();
    assert_eq!([shown(v4(1)), shown(v4(2)), shown(v6(1, 1)), shown(v6(2, 1))], [4, 4, 4, 0]);
    assert_eq!((3..100).map(|i| shown(v4(i))).sum::<usize>(), 30 - 12);
    let mut n = Noise::default();
    assert_eq!((0..50).filter(|_| n.may(v4(1)) == Some(false)).count(), 1);
}
