//! What a stranger can send before anybody approved it.
use super::*;
use crate::{state::Identity, tls};
use rustls::ServerConnection;

/// xorshift64*. A failure repeats.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
    /// Changed, cut, repeated or inserted bytes.
    fn damage(&mut self, good: &[u8]) -> Vec<u8> {
        let mut b = good.to_vec();
        for _ in 0..=self.below(3) {
            let at = self.below(b.len().max(1));
            match self.below(5) {
                0 if !b.is_empty() => b[at] = self.next() as u8,
                1 if !b.is_empty() => b[at] ^= 1 << self.below(8),
                2 => b.truncate(at),
                3 => {
                    let n = self.below(40);
                    let extra = self.bytes(n);
                    b.splice(at..at, extra);
                }
                _ => {
                    let end = (at + self.below(40)).min(b.len());
                    let part = b[at.min(end)..end].to_vec();
                    b.splice(at..at, part);
                }
            }
        }
        b
    }
}

fn request() -> Request {
    Request::new(&crypto::Key::new().unwrap().spki(), "gpu-1", &["Vulkan0".into(), "Vulkan1".into()]).unwrap()
}

#[test]
fn requests_are_checked_field_by_field() {
    let good = request();
    good.check().unwrap();
    let bad: [fn(&mut Request); 12] = [
        |r| r.version = 1,
        |r| r.suite = "X25519 ECDSA-P256 AES-128-GCM-SHA256".into(),
        |r| r.suite.push(' '),
        |r| r.name = "x\u{1b}[2J".into(),
        |r| r.name = "a".repeat(64),
        |r| r.name = String::new(),
        |r| r.devices = vec![],
        |r| r.devices = vec!["Vulkan0".into(), "Vulkan0".into()],
        |r| r.devices = vec!["Vulkan0\n".into()],
        |r| r.devices = (0..29).map(|i| format!("Vulkan{i}")).collect(),
        |r| r.public_key.truncate(2628),
        |r| r.public_key.replace_range(0..1, "\n"),
    ];
    for (i, change) in bad.iter().enumerate() {
        let mut r = good.clone();
        change(&mut r);
        assert!(r.check().is_err(), "case {i}");
    }
}

/// The largest request fits into a stranger's message, twice the size doesn't.
#[test]
fn limits_fit_the_keys() {
    let mut r = request();
    r.name = ["a".repeat(63), "b".repeat(63), "c".repeat(63), "d".repeat(61)].join(".");
    r.devices = (0..28).map(|i| format!("{:0>24}", i)).collect();
    r.check().unwrap();
    let signature = crypto::to_base64(&[255; crypto::SIGNATURE]);
    let n = serde_json::to_vec(&Enrol { request: r, signature }).unwrap().len();
    assert!(n < STRANGER as usize && 2 * n > STRANGER as usize, "{n}");
}

#[tokio::test(flavor = "current_thread")]
async fn damaged_requests_change_their_digest_and_never_panic() {
    let mut noise = Noise(0x6d6f656e6574);
    let good = request();
    let body = serde_json::to_vec(&good).unwrap();
    let frame = [&(body.len() as u32).to_be_bytes()[..], &body].concat();
    for k in 0..frame.len() {
        assert!(get::<Request>(&mut &frame[..k], STRANGER).await.is_err());
    }
    let (mut parsed, mut refused) = (0, 0);
    for i in 0..60_000 {
        let b = match i % 3 {
            0 => noise.damage(&frame),
            1 => {
                let b = noise.damage(&body);
                [&(b.len() as u32).to_be_bytes()[..], &b].concat()
            }
            _ => {
                let n = noise.below(300);
                noise.bytes(n)
            }
        };
        match get::<Request>(&mut b.as_slice(), STRANGER).await {
            Ok(r) => {
                parsed += 1;
                // The signature covers this digest.
                let same = rules::same(r.digest().unwrap(), good.digest().unwrap());
                assert_eq!(same, r == good);
                refused += usize::from(r.check().is_err());
            }
            Err(e) => assert!(e.to_string().len() < 100),
        }
    }
    assert!(parsed > 1000 && refused > 1000, "{parsed} parsed, {refused} refused");
}

/// Deep nesting must not exhaust the stack.
#[test]
fn nesting_is_limited() {
    for open in ["[", "{\"suite\":"] {
        let b = open.repeat(STRANGER as usize / open.len());
        assert!(parse::<Request>(b.as_bytes()).is_err());
        assert!(parse::<serde_json::Value>(b.as_bytes()).is_err());
    }
    // RUSTSEC-2026-0650: a marker for nested text got past the limit.
    let mut text = "1".to_string();
    while text.len() < 1 << 20 {
        let inner = format!("{}{text}{}", "[".repeat(120), "]".repeat(120));
        text = format!("{{\"$serde_json::private::RawValue\":{}}}", serde_json::to_string(&inner).unwrap());
    }
    let _ = parse::<serde_json::Value>(text.as_bytes());
    assert!(parse::<Request>(text.as_bytes()).is_err());
}

#[test]
fn damaged_handshakes_never_finish_or_panic() {
    let dir = std::env::temp_dir().join(crypto::hex(&crypto::random::<8>().unwrap()));
    crate::platform::private_dir(&dir).unwrap();
    crate::state::Lock::take(&dir).unwrap();
    let id = Identity::open(&dir).unwrap();
    let server = tls::server(&id).unwrap().enrol;
    let client = tls::client(crypto::sha(&id.cert_der), None).unwrap();
    let hello = || {
        let name = crypto::COORDINATOR.try_into().unwrap();
        let mut c = rustls::ClientConnection::new(client.clone(), name).unwrap();
        let mut b = vec![];
        c.write_tls(&mut b).unwrap();
        b
    };
    let feed = |mut b: &[u8]| {
        let mut s = ServerConnection::new(server.clone()).unwrap();
        let mut failed = false;
        while !b.is_empty() {
            if s.read_tls(&mut b).is_err() || s.process_new_packets().is_err() {
                failed = true;
                break;
            }
        }
        assert!(s.is_handshaking());
        // Both ways of reading the same state, as the program does.
        assert!(s.peer_certificates().is_none());
        failed
    };
    let good = hello();
    assert!(!feed(&good));
    let mut noise = Noise(0x746c73);
    let mut failures = 0;
    for i in 0..4000 {
        let b = match i % 4 {
            0 => {
                let n = noise.below(2000);
                noise.bytes(n)
            }
            // A valid record header with noise inside.
            1 => {
                let n = noise.below(500);
                let inner = noise.bytes(n);
                [&[22, 3, 1][..], &(n as u16).to_be_bytes(), &inner].concat()
            }
            _ => noise.damage(&good),
        };
        failures += usize::from(feed(&b));
    }
    assert!(failures > 1500, "{failures}");
    std::fs::remove_dir_all(dir).unwrap();
}
