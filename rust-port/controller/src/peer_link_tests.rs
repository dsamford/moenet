use super::*;
use crate::crypto::Key;
use moenet_transport::relay;

struct Party { code: u128, key: Key, cert: Vec<u8> }

fn party(code: u128) -> Party {
    let key = Key::new().unwrap();
    let cert = crypto::for_session(&key).unwrap();
    Party { code, key, cert }
}

fn meeting(session: u128, own: &Party, other: &Party) -> Meeting {
    Meeting::new(session, (own.code, &own.cert, &own.key), (other.code, &other.cert)).unwrap()
}

fn free() -> SocketAddr {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap()
}

fn linked(e: End) -> Option<Open> {
    match e {
        End::Said(a, b, o) if same(a, b) => o.map(|o| *o),
        _ => None,
    }
}

/// Both ends of one ordinary connection, as if they had met.
async fn joined(ma: &Meeting, mb: &Meeting) -> (End, End) {
    let port = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (x, y) = tokio::join!(TcpStream::connect(port.local_addr().unwrap()), port.accept());
    tokio::join!(check(ma, x.unwrap(), true), check(mb, y.unwrap().0, false))
}

pub async fn pair() -> (Open, Open) {
    let (a, b, at) = (party(1), party(2), free());
    let (ma, mb) = (meeting(5, &a, &b), meeting(5, &b, &a));
    let (x, y) = tokio::join!(
        meet(&ma, Approach::Dial { to: at }, Duration::ZERO),
        meet(&mb, Approach::Listen { at }, Duration::from_millis(50)),
    );
    (linked(x).unwrap(), linked(y).unwrap())
}

#[tokio::test]
async fn both_ends_report_the_same_link() {
    let (x, y) = pair().await;
    assert!(same(x.tag, y.tag) && x.rtt == y.rtt);
}

#[tokio::test]
async fn another_certificate_is_refused_on_both_sides() {
    let (a, b, c) = (party(1), party(2), party(2));
    let m = [(meeting(5, &a, &b), meeting(5, &c, &a)), (meeting(5, &a, &b), meeting(5, &b, &c))];
    for (ma, mb) in m {
        assert!(matches!(joined(&ma, &mb).await, (End::Refused, End::Refused)));
        assert!(matches!(joined(&mb, &ma).await, (End::Refused, End::Refused)));
    }
}

#[tokio::test]
async fn another_session_or_name_never_agrees() {
    let (a, b) = (party(1), party(2));
    let other = Party { code: 3, key: a.key.clone(), cert: a.cert.clone() };
    for mb in [meeting(6, &b, &a), meeting(5, &b, &other)] {
        let (x, y) = joined(&meeting(5, &a, &b), &mb).await;
        for e in [x, y] {
            assert!(matches!(e, End::Said(p, q, None) if !same(p, q)));
        }
    }
}

#[tokio::test]
async fn strangers_on_an_open_port_change_nothing() {
    let (a, b, c, at) = (party(1), party(2), party(3), free());
    let (ma, mb) = (meeting(5, &a, &b), meeting(5, &b, &a));
    let noise = async {
        sleep(Duration::from_millis(100)).await;
        let silent: Vec<_> = futures(at, 4).await;
        let wrong = meet(&meeting(5, &c, &b), Approach::Dial { to: at }, Duration::ZERO).await;
        assert!(matches!(wrong, End::Refused));
        drop(silent);
        meet(&ma, Approach::Dial { to: at }, Duration::ZERO).await
    };
    let (x, y) = tokio::join!(noise, meet(&mb, Approach::Listen { at }, Duration::ZERO));
    assert!(linked(x).is_some() && linked(y).is_some());
    // The port is closed again.
    assert!(TcpStream::connect(at).await.is_err());
}

async fn futures(at: SocketAddr, n: usize) -> Vec<TcpStream> {
    let mut v = vec![];
    for _ in 0..n {
        v.push(TcpStream::connect(at).await.unwrap());
    }
    v
}

#[tokio::test]
async fn nobody_there() {
    let (a, b, at) = (party(1), party(2), free());
    let m = meeting(5, &a, &b);
    let t = Instant::now();
    let (x, y) = tokio::join!(
        meet(&m, Approach::Dial { to: at }, Duration::ZERO),
        meet(&m, Approach::Listen { at: free() }, Duration::ZERO),
    );
    assert!(matches!((x, y), (End::Missed, End::Missed)) && t.elapsed() < MEET + Duration::from_secs(1));
}

/// Signs of life while it waits, one side begins first, then both use the
/// engine's framing up to an ordered end.
#[tokio::test(flavor = "current_thread")]
async fn a_waiting_link_keeps_early_bytes() {
    let (a, b) = pair().await;
    let (a, b) = (a.hold(), b.hold());
    sleep(Duration::from_millis(3500)).await;
    assert!(!a.lost() && !b.lost());
    let timing = || relay::Timing { idle: Duration::from_secs(5), heartbeat: Some(Duration::from_millis(50)), peer: None };
    let (up, down) = (vec![3u8; 200_000], vec![4u8; 70_000]);
    let (mut got_up, mut got_down) = (vec![], vec![]);
    let (a, _keep) = a.take().await.unwrap();
    let late = async {
        sleep(Duration::from_millis(300)).await;
        let (b, _keep) = b.take().await.unwrap();
        relay::run(b, down.as_slice(), &mut got_up, timing(), None).await
    };
    let (x, y) = tokio::join!(relay::run(a, up.as_slice(), &mut got_down, timing(), None), late);
    x.unwrap();
    y.unwrap();
    assert!(got_up == up && got_down == down);
}

#[tokio::test]
async fn a_lost_or_cut_link_ends_on_both_sides() {
    let (a, b) = pair().await;
    let (a, b) = (a.hold(), b.hold());
    drop(a);
    sleep(Duration::from_millis(200)).await;
    assert!(b.lost() && b.take().await.is_err());
    let (a, b) = pair().await;
    let ((mut a, cut), (mut b, _keep)) = (a.hold().take().await.unwrap(), b.hold().take().await.unwrap());
    let ends = async {
        let mut x = vec![];
        a.read_to_end(&mut x).await.unwrap_err()
    };
    let (e, ()) = tokio::join!(ends, async {
        sleep(Duration::from_millis(50)).await;
        drop(cut);
    });
    assert_eq!(e.kind(), io::ErrorKind::ConnectionAborted);
    drop(a);
    let mut x = vec![];
    let _ = b.read_to_end(&mut x).await;
    assert!(x.chunks(4).all(|c| c == [0; 4]));
}
