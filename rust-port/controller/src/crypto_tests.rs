use super::*;
use crate::{state::{Credentials, Identity}, tls};
use rustls::{CipherSuiteCommon, ClientConfig, ServerConfig, Tls13CipherSuite};
use rustls::{CipherSuite, NamedGroup, SignatureScheme, SupportedCipherSuite};

/// FIPS 180-4 and RFC 4231 (2). Node checks ML-DSA and the certificates in
/// tests/loopback.mjs.
#[test]
fn known_answers() {
    assert_eq!(text(sha(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let mut mac = Hmac::<Sha256>::new_from_slice(b"Jefe").unwrap();
    mac.update(b"what do ya want for nothing?");
    let expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
    assert_eq!(hex(&mac.finalize().into_bytes()), expected);
    let key = Key::new().unwrap();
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
        (self.coordinator.pin(), identity(&self.worker.cert_der).unwrap())
    }
    fn connect(&self) -> (ClientConnection, ServerConnection) {
        let client = tls::client(self.ids().0, Some(&self.worker)).unwrap();
        shake(client, tls::server(&self.coordinator).unwrap().member).unwrap()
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
    let all = [Says::WorkerSaved, Says::CoordinatorSaved, Says::WorkerLogin, Says::CoordinatorLogin, Says::Connected, Says::Revoked];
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

/// What is left of a revoked worker's secret can't log in.
#[test]
fn a_farewell_is_not_the_secret() {
    let p = Pair::new();
    let (pin, cert) = p.ids();
    let (c, s) = p.connect();
    let secret = Secret::agree(&c, pin, cert).unwrap();
    let farewell = secret.farewell().unwrap();
    let proof = farewell.prove(&s, Says::Revoked, pin, cert).unwrap();
    secret.farewell().unwrap().check(&c, Says::Revoked, pin, cert, &proof).unwrap();
    assert!(secret.check(&c, Says::Revoked, pin, cert, &proof).is_err());
    assert!(secret.check(&s, Says::WorkerLogin, pin, cert, &farewell.prove(&c, Says::WorkerLogin, pin, cert).unwrap()).is_err());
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

/// A day of batches is more than one key may encrypt. rustls then changes the
/// key in the running connection. 20 records per key instead of 2^24.
#[test]
fn a_connection_outlives_its_keys() {
    let p = Pair::new();
    let mut few = (*provider()).clone();
    let s = few.cipher_suites[0].tls13().unwrap();
    few.cipher_suites = vec![SupportedCipherSuite::Tls13(Box::leak(Box::new(Tls13CipherSuite {
        common: CipherSuiteCommon { suite: s.common.suite, hash_provider: s.common.hash_provider, confidentiality_limit: 20 },
        hkdf_provider: s.hkdf_provider,
        aead_alg: s.aead_alg,
        quic: None,
    })))];
    let client = tls::client(p.ids().0, Some(&p.worker)).unwrap();
    let mut short = ClientConfig::builder_with_provider(Arc::new(few))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(tls::roots(p.worker.ca_der.clone()).unwrap())
        .with_client_cert_resolver(client.client_auth_cert_resolver.clone());
    short.alpn_protocols = client.alpn_protocols.clone();
    let (mut c, mut s) = shake(Arc::new(short), tls::server(&p.coordinator).unwrap().member).unwrap();
    for i in 0..1000u32 {
        use std::io::{Read, Write};
        c.writer().write_all(&i.to_be_bytes()).unwrap();
        let mut b = vec![];
        while c.wants_write() {
            c.write_tls(&mut b).unwrap();
        }
        s.read_tls(&mut b.as_slice()).unwrap();
        s.process_new_packets().unwrap();
        let mut got = [0; 4];
        s.reader().read_exact(&mut got).unwrap();
        assert_eq!(got, i.to_be_bytes());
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

/// From the independent review of this login.
#[test]
fn wrong_certificates_never_finish() {
    let (p, q) = (Pair::new(), Pair::new());
    let server = || tls::server(&p.coordinator).unwrap();
    let pin = p.ids().0;
    let with = |cert: Vec<u8>, key: &Key| {
        let (ca_der, secret) = (p.worker.ca_der.clone(), p.worker.secret.clone());
        let c = Credentials { key: key.clone(), cert_der: cert, ca_der, secret };
        shake(tls::client(pin, Some(&c)).unwrap(), server().member).is_ok()
    };
    let (a, key) = (&p.coordinator.authority, &p.worker.key);
    assert!(with(p.worker.cert_der.clone(), key));
    assert!(!with(q.worker.cert_der.clone(), &q.worker.key), "other authority");
    assert!(!with(p.coordinator.cert_der.clone(), &p.coordinator.key), "the coordinator's");
    assert!(!with(p.worker.cert_der.clone(), &Key::new().unwrap()), "other key");
    let mut bad = p.worker.cert_der.clone();
    let n = bad.len();
    bad[n - 1000] ^= 1;
    assert!(!with(bad, key), "damaged signature");
    assert!(!with(p.worker.ca_der.clone(), &a.key), "the authority's");
    let usage = |usage: u8| {
        vec![
            extension(19, true, &tlv(SEQ, &[])),
            extension(15, true, &[3, 2, 7, 0x80]),
            extension(37, false, &tlv(SEQ, &[&tlv(OID, &[&[0x2b, 6, 1, 5, 5, 7, 3, usage]])])),
            extension(17, false, &tlv(SEQ, &[&tlv(0x82, &[WORKER.as_bytes()])])),
        ]
    };
    let spki = key.spki();
    let made = |signer: &Key, issuer: &[u8], spki: &[u8], days, ext: &[_]| {
        certificate(signer, issuer, WORKER, spki, Duration::days(days), ext).unwrap()
    };
    // An old one may come in to be renewed. Everything else still counts.
    assert!(with(made(&a.key, &a.issuer, &spki, -179, &usage(2)), key));
    assert!(!with(made(&a.key, &a.issuer, &spki, -181, &usage(2)), key), "too old");
    assert!(!with(made(&a.key, &a.issuer, &spki, -1, &usage(1)), key), "old, for servers");
    assert!(!with(made(key, &a.issuer, &spki, -1, &usage(2)), key), "old, self-signed");
    assert!(!with(made(&a.key, &a.issuer, &spki, 30, &usage(1)), key), "for servers");
    assert!(!with(made(key, &a.issuer, &spki, 30, &usage(2)), key), "self-signed");
    // TLS accepts one without extensions. The door refuses it then.
    let bare = made(&a.key, &a.issuer, &spki, 30, &[]);
    assert!(with(bare.clone(), key) && has_role(&bare, Role::Worker).is_err());
    let other = Key::new().unwrap();
    assert!(!with(made(key, &name(WORKER), &other.spki(), 30, &usage(2)), &other), "issued by a worker");

    // The worker's side.
    let member = || tls::client(pin, Some(&p.worker)).unwrap();
    assert!(shake(member(), tls::server(&q.coordinator).unwrap().member).is_err());
    let fake = Identity {
        authority: Authority::load(a.key.clone(), a.ca.clone()).unwrap(),
        key: Key::new().unwrap(),
        cert: p.coordinator.cert.clone(),
        cert_der: p.coordinator.cert_der.clone(),
    };
    let fake = tls::server(&fake).unwrap();
    assert!(shake(member(), fake.member).is_err(), "a certificate without its key");
    assert!(shake(tls::client(pin, None).unwrap(), fake.enrol).is_err());
    assert!(shake(tls::client(pin, None).unwrap(), server().enrol).is_ok());
    // Each protocol has its own rules.
    assert!(shake(tls::client(pin, None).unwrap(), server().member).is_err());
    assert!(shake(member(), server().enrol).is_err());

    // A granted authority has to have signed the certificate, and itself.
    let cert = a.issue(Role::Worker, &spki).unwrap();
    let check = |ca: &str| Credentials::check(key.clone(), ca, &cert, p.worker.secret.clone()).is_ok();
    assert!(check(&a.ca) && !check(&q.coordinator.authority.ca));
    let mut ca = cert_der(&a.ca).unwrap();
    let n = ca.len();
    ca[n - 1000] ^= 1;
    assert!(!check(&armor("CERTIFICATE", &ca)));
    assert!(signed_by(&p.coordinator.cert_der, &q.worker.ca_der).is_err());
}

/// Same keys, new certificates. Everybody stays connected to the same pin.
#[test]
fn renewed_certificates_keep_the_identity() {
    let mut p = Pair::new();
    let state = p._folder.0.clone();
    let (pin, cert) = p.ids();
    assert!(!p.coordinator.renew(&state).unwrap());
    let secret = Secret::agree(&p.connect().0, pin, cert).unwrap();
    for days in [-3, 14] {
        let id = &mut p.coordinator;
        id.cert = id.authority.issue_for(Duration::days(days), Role::Coordinator, &id.key.spki()).unwrap();
        id.cert_der = cert_der(&id.cert).unwrap();
        crate::state::write(&crate::state::folder(&state).join("authority/coordinator.crt"), &id.cert).unwrap();
        p.coordinator = Identity::open(&state).unwrap();
        assert!(days_left(&p.coordinator.cert_der).unwrap() >= 29);
        // A worker that still has the older certificate of the authority.
        assert_eq!(text(p.ids().0), text(pin));
        let (c, s) = p.connect();
        let proof = secret.prove(&c, Says::WorkerLogin, pin, cert).unwrap();
        secret.check(&s, Says::WorkerLogin, pin, cert, &proof).unwrap();
    }
    // The authority's own one.
    let a = &p.coordinator.authority;
    let next = Authority::certify(a.key.clone()).unwrap();
    assert_ne!(next.ca, a.ca);
    signed_by(&p.worker.cert_der, &cert_der(&next.ca).unwrap()).unwrap();

    // The worker's. Its key, its authority and a later end are required.
    let spki = p.worker.key.spki();
    let old = a.issue_for(Duration::days(10), Role::Worker, &spki).unwrap();
    let c = Credentials::check(p.worker.key.clone(), &a.ca, &old, secret).unwrap();
    let grant = |a: &Authority, days, spki: &[u8]| crate::wire::Granted {
        ca: a.ca.clone(),
        certificate: a.issue_for(Duration::days(days), Role::Worker, spki).unwrap(),
    };
    let q = Pair::new();
    for bad in [
        grant(&q.coordinator.authority, 30, &spki),
        grant(a, 30, &q.worker.key.spki()),
        grant(a, 9, &spki),
        crate::wire::Granted { ca: next.ca.clone(), ..grant(&q.coordinator.authority, 30, &spki) },
        crate::wire::Granted { certificate: p.coordinator.cert.clone(), ..grant(a, 30, &spki) },
    ] {
        assert!(c.renew(&state, &bad).is_err());
    }
    assert!(!Credentials::path(&state).exists());
    c.renew(&state, &grant(&next, 30, &spki)).unwrap();
    assert!(Credentials::path(&state).exists());
}
