use super::*;
use crate::{state::{Credentials, Identity}, tls};
use rustls::{crypto::CryptoProvider, ClientConfig, ServerConfig};

/// FIPS 180-4 and RFC 4231 (2). Node checks ML-DSA and the certificates in
/// tests/loopback.mjs.
#[test]
fn known_answers() {
    assert_eq!(text(sha(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let mut mac = Hmac::<Sha256>::new_from_slice(b"Jefe").unwrap();
    mac.update(b"what do ya want for nothing?");
    let expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
    assert_eq!(hex(&mac.finalize().into_bytes()), expected);
    let key = Key::from_seed(&[7; 32]);
    assert_eq!(key.spki(), Key::from_pem(&key.pem()).unwrap().spki());
}

#[test]
fn nothing_but_the_chosen_algorithms() {
    let p = provider();
    let suites: Vec<_> = p.cipher_suites.iter().map(|s| s.suite()).collect();
    assert_eq!(suites, [CipherSuite::TLS13_AES_256_GCM_SHA384]);
    let groups: Vec<_> = p.kx_groups.iter().map(|g| g.name()).collect();
    assert_eq!(groups, [NamedGroup::X25519MLKEM768]);
    let schemes = p.signature_verification_algorithms.supported_schemes();
    assert_eq!(schemes, [SignatureScheme::ML_DSA_65]);
}

#[test]
fn signatures_belong_to_key_text_and_purpose() {
    let (a, b) = (Key::new().unwrap(), Key::new().unwrap());
    let (spki, other) = (a.spki(), b.spki());
    let key = raw(&spki).unwrap();
    let good = a.sign(ENROL, b"request").unwrap();
    assert_eq!(good.len(), SIGNATURE);
    assert!(verify(key, ENROL, b"request", &good));
    assert!(!verify(raw(&other).unwrap(), ENROL, b"request", &good));
    assert!(!verify(key, ENROL, b"Request", &good));
    // A handshake's signature isn't an enrolment's, and the other way round.
    assert!(!verify(key, &[], b"request", &good));
    for i in (0..good.len()).step_by(37).chain(good.len() - 70..good.len()) {
        let mut bad = good.clone();
        bad[i] ^= 1;
        assert!(!verify(key, ENROL, b"request", &bad), "byte {i}");
        assert!(!verify(key, ENROL, b"request", &good[..i]));
    }
    assert!(!verify(key, ENROL, b"request", &[&good[..], &[0]].concat()));
    for i in 0..30 {
        let mut bad = spki.clone();
        bad[i] ^= 1;
        assert!(raw(&bad).map_or(true, |k| !verify(k, ENROL, b"request", &good)));
    }
    assert!(raw(&spki[..spki.len() - 1]).is_err());
    assert!(raw(&[&spki[..], &[0]].concat()).is_err());
}

struct Pair {
    coordinator: Identity,
    worker: Credentials,
    _folder: crate::state::tests::Folder,
}

impl Pair {
    fn new() -> Self {
        let folder = crate::state::tests::Folder::new();
        crate::state::Lock::take(&folder.0).unwrap();
        let coordinator = Identity::open(&folder.0).unwrap();
        let key = Key::new().unwrap();
        let cert = coordinator.authority.issue(Role::Worker, &key.spki()).unwrap();
        let secret = Secret(Zeroizing::new([1; 32]));
        let worker = Credentials::check(key, &coordinator.authority.ca, &cert, secret).unwrap();
        Self { coordinator, worker, _folder: folder }
    }
    fn ids(&self) -> (Digest, Digest) {
        (sha(&self.coordinator.cert_der), sha(&self.worker.cert_der))
    }
    fn connect(&self) -> (ClientConnection, ServerConnection) {
        let client = tls::client(self.ids().0, Some(&self.worker)).unwrap();
        shake(client, tls::server(&self.coordinator).unwrap()).unwrap()
    }
}

/// A whole handshake in memory.
fn shake(client: Arc<ClientConfig>, server: Arc<ServerConfig>) -> Result<(ClientConnection, ServerConnection)> {
    let mut c = ClientConnection::new(client, COORDINATOR.try_into().unwrap())?;
    let mut s = ServerConnection::new(server)?;
    for _ in 0..4 {
        let mut b = vec![];
        while c.wants_write() {
            c.write_tls(&mut b)?;
        }
        let mut rest = b.as_slice();
        while !rest.is_empty() {
            s.read_tls(&mut rest)?;
            s.process_new_packets()?;
        }
        b.clear();
        while s.wants_write() {
            s.write_tls(&mut b)?;
        }
        let mut rest = b.as_slice();
        while !rest.is_empty() {
            c.read_tls(&mut rest)?;
            c.process_new_packets()?;
        }
    }
    if c.is_handshaking() || s.is_handshaking() {
        return Err("no end".into());
    }
    Ok((c, s))
}

#[test]
fn both_sides_get_the_secret_of_their_connection() {
    let p = Pair::new();
    let (pin, cert) = p.ids();
    let (c, s) = p.connect();
    assert_eq!(c.negotiated_key_exchange_group().unwrap().name(), NamedGroup::X25519MLKEM768);
    let (a, b) = (Secret::agree(&c, pin, cert).unwrap(), Secret::agree(&s, pin, cert).unwrap());
    assert!(equal_secrets(&a.text(), &b.text()));
    assert!(equal_secrets(&Secret::from_text(&a.text()).unwrap().text(), &a.text()));
    // Another connection, or other certificates.
    let (c2, _) = p.connect();
    for other in [Secret::agree(&c2, pin, cert), Secret::agree(&c, cert, pin), Secret::agree(&c, pin, pin)] {
        assert!(!equal_secrets(&a.text(), &other.unwrap().text()));
    }
}

/// Each planted fault has to be found.
#[test]
fn a_proof_fits_one_secret_one_side_and_one_connection() {
    let p = Pair::new();
    let (pin, cert) = p.ids();
    let (c, s) = p.connect();
    let (c2, s2) = p.connect();
    let secret = Secret::agree(&c, pin, cert).unwrap();
    let wrong = Secret::agree(&c2, pin, cert).unwrap();
    let all = [Says::WorkerSaved, Says::CoordinatorSaved, Says::WorkerLogin, Says::CoordinatorLogin];
    for (i, says) in all.into_iter().enumerate() {
        let proof = secret.prove(&c, says, pin, cert).unwrap();
        secret.check(&s, says, pin, cert, &proof).unwrap();
        // The wrong secret on either side.
        assert!(wrong.check(&s, says, pin, cert, &proof).is_err());
        assert!(secret.check(&s, says, pin, cert, &wrong.prove(&c, says, pin, cert).unwrap()).is_err());
        // Recorded on another connection of the same pair.
        assert!(secret.check(&s2, says, pin, cert, &proof).is_err());
        // Reflected, or used for another step.
        for (k, other) in all.into_iter().enumerate() {
            assert_eq!(secret.check(&s, other, pin, cert, &proof).is_ok(), i == k);
        }
        // Other identities.
        assert!(secret.check(&s, says, cert, pin, &proof).is_err());
        assert!(secret.check(&s, says, pin, pin, &proof).is_err());
        // Damaged text.
        let mut damaged = proof.clone().into_bytes();
        damaged[63] = if damaged[63] == b'0' { b'1' } else { b'0' };
        for bad in [std::str::from_utf8(&damaged).unwrap(), &proof[1..], "", &proof.to_uppercase()] {
            if bad != proof {
                assert!(secret.check(&s, says, pin, cert, bad).is_err());
            }
        }
    }
}

#[test]
fn a_signed_request_fits_one_connection() {
    let p = Pair::new();
    let (pin, cert) = p.ids();
    let ((c, s), (_, s2)) = (p.connect(), p.connect());
    let key = &p.worker.key;
    let request = sha(b"request");
    let signature = sign_request(key, &c, pin, request).unwrap();
    check_request(&key.spki(), &s, pin, request, &signature).unwrap();
    assert!(check_request(&key.spki(), &s2, pin, request, &signature).is_err());
    assert!(check_request(&key.spki(), &s, cert, request, &signature).is_err());
    assert!(check_request(&key.spki(), &s, pin, sha(b"other"), &signature).is_err());
    assert!(check_request(&Key::new().unwrap().spki(), &s, pin, request, &signature).is_err());
}

/// Neither side falls back, whatever the other one offers.
#[test]
fn a_side_without_the_hybrid_is_refused() {
    let p = Pair::new();
    let ours = || tls::client(p.ids().0, Some(&p.worker)).unwrap();
    let weak = |keep: fn(&mut CryptoProvider)| {
        let mut w = (*provider()).clone();
        let all = rustls_pure::provider();
        (w.kx_groups, w.cipher_suites) = (all.kx_groups, all.cipher_suites);
        keep(&mut w);
        Arc::new(w)
    };
    let changes: [(fn(&mut CryptoProvider), bool); 6] = [
        (|p| p.kx_groups.retain(|g| g.name() == NamedGroup::X25519), false),
        (|p| p.kx_groups.retain(|g| g.name() == NamedGroup::secp256r1), false),
        (|p| p.kx_groups.retain(|g| g.name() == NamedGroup::secp384r1), false),
        (|p| p.kx_groups.retain(|g| g.name() != NamedGroup::X25519MLKEM768), false),
        (|p| p.cipher_suites.retain(|s| s.suite() == CipherSuite::TLS13_AES_128_GCM_SHA256), false),
        // More groups than needed are fine. The hybrid is used.
        (|_| (), true),
    ];
    for (i, (keep, ok)) in changes.into_iter().enumerate() {
        let w = weak(keep);
        if w.kx_groups.is_empty() {
            continue; // this library doesn't have the group
        }
        let mut client = (*ours()).clone();
        client = {
            let mut c = ClientConfig::builder_with_provider(w.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .unwrap()
                .with_root_certificates(tls::roots(p.worker.ca_der.clone()).unwrap())
                .with_client_cert_resolver(client.client_auth_cert_resolver.clone());
            c.alpn_protocols = client.alpn_protocols.clone();
            c
        };
        let got = shake(Arc::new(client), tls::server(&p.coordinator).unwrap());
        assert_eq!(got.is_ok(), ok, "client {i}");
        if let Ok((c, _)) = got {
            assert_eq!(c.negotiated_key_exchange_group().unwrap().name(), NamedGroup::X25519MLKEM768);
        }
        let strong = tls::server(&p.coordinator).unwrap();
        let mut server = ServerConfig::builder_with_provider(w)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(strong.cert_resolver.clone());
        server.alpn_protocols = strong.alpn_protocols.clone();
        assert_eq!(shake(ours(), Arc::new(server)).is_ok(), ok, "server {i}");
    }
}

#[test]
fn leaves_have_one_role_and_their_authority() {
    let a = Authority::create().unwrap();
    let key = Key::new().unwrap();
    let pem = a.issue(Role::Worker, &key.spki()).unwrap();
    let der = cert_der(&pem).unwrap();
    has_role(&der, Role::Worker).unwrap();
    assert!(has_role(&der, Role::Coordinator).is_err());
    in_force(&der).unwrap();
    assert!((29..=30).contains(&days_left(&der).unwrap()));
    let cert = parse(&der).unwrap();
    assert!(!cert.is_ca());
    assert_eq!(code(&spki_of(&der).unwrap()), code(&key.spki()));
    // Wrong pairs and damaged text.
    let again = Key::from_pem(&a.key_pem()).unwrap();
    Authority::load(again, a.ca.clone()).unwrap();
    assert!(Authority::load(Key::new().unwrap(), a.ca.clone()).is_err());
    assert!(Authority::load(key, pem.clone()).is_err());
    assert!(cert_der(&(pem.clone() + &pem)).is_err());
    assert!(cert_der(&pem[..pem.len() / 2]).is_err());
    assert!(Key::from_pem(&pem).is_err());
}

#[test]
fn digests_and_codes_have_one_spelling() {
    let d = sha(b"x");
    assert!(digest(&text(d)).is_ok_and(|e| crate::rules::same(d, e)));
    for bad in ["", "0", &text(d).to_uppercase(), &text(d)[1..], &format!("{}0", text(d))] {
        assert!(digest(bad).is_err());
    }
    assert_eq!(parse_code("000000000000000000000000000000ff").unwrap(), 255);
    for bad in ["", "ff", "000000000000000000000000000000FF", "+00000000000000000000000000000ff", "../../../../../../../etc/password"] {
        assert!(parse_code(bad).is_err(), "{bad}");
    }
    assert!(equal_secrets("abc", "abc") && !equal_secrets("abc", "abd") && !equal_secrets("abc", "ab"));
}
