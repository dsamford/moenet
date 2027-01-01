use crate::{exchange::*, record::*, signature::*, *};
use rustls::{
    crypto::{
        cipher::{InboundOpaqueMessage, Iv, MessageDecrypter, MessageEncrypter, OutboundChunks, OutboundPlainMessage},
        hmac::Hmac as _,
        ActiveKeyExchange, SupportedKxGroup,
    },
    ContentType, NamedGroup, PeerMisbehaved, ProtocolVersion,
};
use serde_json::Value;
use std::collections::HashSet;
use zeroize::ZeroizeOnDrop;

/// Runs one file of Project Wycheproof (`tests/vectors.mjs` fetches them).
/// `check` says if the input was accepted with the right result, or None if
/// this crate never sees such an input. Returns (valid, invalid, other, left out).
fn wycheproof(file: &str, mut check: impl FnMut(&Value, &Value) -> Option<bool>) -> [usize; 4] {
    let dir = std::env::var_os("MOENET_VECTORS").expect("MOENET_VECTORS, see tests/vectors.mjs");
    let text = std::fs::read(std::path::Path::new(&dir).join(file)).unwrap();
    let all: Value = serde_json::from_slice(&text).unwrap();
    let mut n = [0; 4];
    for group in all["testGroups"].as_array().unwrap() {
        for t in group["tests"].as_array().unwrap() {
            let Some(ok) = check(group, t) else {
                n[3] += 1;
                continue;
            };
            let what = || format!("{file} {}: {} {}", t["tcId"], t["comment"], t["flags"]);
            match t["result"].as_str().unwrap() {
                "valid" => (n[0] += 1, assert!(ok, "{}", what())),
                "invalid" => (n[1] += 1, assert!(!ok, "{}", what())),
                _ => (n[2] += 1, ()),
            };
        }
    }
    assert_eq!(n.iter().sum::<usize>() as u64, all["numberOfTests"].as_u64().unwrap());
    println!("{file}: valid {}, invalid {}, other {}, left out {}", n[0], n[1], n[2], n[3]);
    n
}

fn hex(v: &Value) -> Vec<u8> {
    let s = v.as_str().unwrap_or_default();
    assert!(s.len().is_multiple_of(2));
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn array<const N: usize>(v: &Value) -> Option<Zeroizing<[u8; N]>> {
    hex(v).try_into().ok().map(Zeroizing::new)
}

fn curve(byte: u8) -> Curve {
    Curve::new([byte; 32].into())
}

/// The public half, from a whole share.
fn public(byte: u8) -> Vec<u8> {
    Started::new([0; 64].into(), curve(byte)).share[CLIENT..].to_vec()
}

#[test]
#[ignore = "needs MOENET_VECTORS"]
fn vectors_aes_256_gcm() {
    let n = wycheproof("aes_gcm_test.json", |_, t| {
        let (key, tag) = (hex(&t["key"]), hex(&t["tag"]));
        let iv = array::<12>(&t["iv"])?;
        if key.len() != 32 || tag.len() != TAG {
            return None;
        }
        // Any record number with the IV that leads to the vector's nonce.
        let seq = t["tcId"].as_u64().unwrap().wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut iv = *iv;
        iv[4..].iter_mut().zip(seq.to_be_bytes()).for_each(|(a, b)| *a ^= b);
        let c = Crypter::new(&key, Iv::from(iv));
        let (aad, msg, ct) = (hex(&t["aad"]), hex(&t["msg"]), hex(&t["ct"]));
        let (mut opened, mut sealed) = (ct.clone(), msg.clone());
        let ok = c.open(seq, &aad, &mut opened, &tag).is_ok() && opened == msg;
        let made = c.seal(seq, &aad, &mut sealed).unwrap();
        // Sealing never gives a wrong tag, nor another result than opening.
        assert_eq!(ok, sealed == ct && made[..] == tag[..]);
        Some(ok)
    });
    assert!(n[0] > 30 && n[1] > 20, "{n:?}");
}

#[test]
#[ignore = "needs MOENET_VECTORS"]
fn vectors_x25519() {
    let n = wycheproof("x25519_test.json", |_, t| {
        let got = Curve::new(array(&t["private"])?).agree(hex(&t["public"]).try_into().ok()?);
        let want = hex(&t["shared"]);
        if want.iter().all(|b| *b == 0) {
            assert!(got.is_err(), "low order, {}", t["tcId"]);
        } else {
            assert_eq!(got.unwrap().as_bytes()[..], want, "{}", t["tcId"]);
        }
        Some(true)
    });
    assert!(n[0] > 200 && n[3] == 0, "{n:?}");
}

#[test]
#[ignore = "needs MOENET_VECTORS"]
fn vectors_ml_kem_768() {
    let n = wycheproof("mlkem_768_keygen_seed_test.json", |_, t| {
        let started = Started::new(array(&t["seed"])?, curve(1));
        Some(started.share[..CLIENT] == hex(&t["ek"]))
    });
    assert!(n[0] > 50 && n[3] == 0, "{n:?}");

    let n = wycheproof("mlkem_768_encaps_test.json", |_, t| {
        let share = [hex(&t["ek"]), public(1)].concat();
        let got = respond(&share, &array(&t["m"])?, curve(2));
        Some(got.is_ok_and(|g| g.pub_key[..SERVER] == hex(&t["c"]) && g.secret.secret_bytes()[..32] == hex(&t["K"])))
    });
    // Unreduced keys and keys of another length.
    assert!(n[0] > 0 && n[1] > 50 && n[3] == 0, "{n:?}");

    let n = wycheproof("mlkem_768_test.json", |_, t| {
        let started = Box::new(Started::new(array(&t["seed"])?, curve(1)));
        let same = started.share[..CLIENT] == hex(&t["ek"]);
        let got = started.complete(&[hex(&t["c"]), public(2)].concat());
        // Damaged ciphertexts are valid too: the vectors hold their secrets.
        Some(same && got.is_ok_and(|s| s.secret_bytes()[..32] == hex(&t["K"])))
    });
    assert!(n[0] > 50 && n[1] > 0, "{n:?}");
}

#[test]
#[ignore = "needs MOENET_VECTORS"]
fn vectors_hmac_and_hkdf_sha_384() {
    let n = wycheproof("hmac_sha384_test.json", |g, t| {
        let bytes = g["tagSize"].as_u64()? as usize / 8;
        let tag = Hmac.with_key(&hex(&t["key"])).sign(&[&hex(&t["msg"])]);
        Some(tag.as_ref()[..bytes] == hex(&t["tag"]))
    });
    assert!(n[0] > 50 && n[1] > 50, "{n:?}");
    let hkdf = SUITE.tls13().unwrap().hkdf_provider;
    let n = wycheproof("hkdf_sha384_test.json", |_, t| {
        let mut okm = vec![0; t["size"].as_u64()? as usize];
        let salted = hkdf.extract_from_secret(Some(&hex(&t["salt"])), &hex(&t["ikm"]));
        Some(salted.expand_slice(&[&hex(&t["info"])], &mut okm).is_ok() && okm == hex(&t["okm"]))
    });
    assert!(n[0] > 50 && n[1] > 0, "{n:?}");
}

#[test]
#[ignore = "needs MOENET_VECTORS"]
fn vectors_ml_dsa_65() {
    let n = wycheproof("mldsa_65_verify_test.json", |g, t| {
        let (key, ctx) = (hex(&g["publicKey"]), hex(&t["ctx"]));
        let raw = raw_key(&hex(&g["publicKeyDer"])).map(<[u8]>::to_vec);
        assert!(raw.is_none_or(|r| r == key));
        Some(verify(&key, &ctx, &hex(&t["msg"]), &hex(&t["sig"])))
    });
    assert!(n[0] > 30 && n[1] > 50 && n[3] == 0, "{n:?}");

    let n = wycheproof("mldsa_65_sign_seed_test.json", |g, t| {
        // Vectors with only the digest of a message don't concern TLS.
        t.get("msg")?;
        let Some(seed) = array::<32>(&g["privateSeed"]) else { return Some(false) };
        let key = Key::from_seed(&seed);
        assert_eq!(key.to_spki()[22..], hex(&g["publicKey"]));
        let der = hex(&g["privateKeyPkcs8"]);
        assert!(der.is_empty() || key.to_pkcs8()[..] == der);
        let noise = t.get("rnd").map_or([0; 32], |r| *array(r).unwrap());
        let signed = key.sign_with(&noise, &hex(&t["ctx"]), &hex(&t["msg"]));
        Some(signed.is_ok_and(|s| s == hex(&t["sig"])))
    });
    assert!(n[0] > 30, "{n:?}");
}

#[test]
fn one_choice_of_everything() {
    let p = provider();
    assert_eq!(p.cipher_suites.len(), 1);
    assert_eq!(p.cipher_suites[0].suite(), rustls::CipherSuite::TLS13_AES_256_GCM_SHA384);
    assert_eq!(p.kx_groups.len(), 1);
    assert_eq!(p.kx_groups[0].name(), NamedGroup::X25519MLKEM768);
    assert!(!p.kx_groups[0].usable_for_version(ProtocolVersion::TLSv1_2));
    let schemes = p.signature_verification_algorithms.supported_schemes();
    assert_eq!(schemes, [rustls::SignatureScheme::ML_DSA_65]);
    // X25519 is not offered on its own either.
    assert!(p.kx_groups[0].start().unwrap().hybrid_component().is_none());
    let der = PrivateKeyDer::Pkcs8(vec![0; 54].into());
    assert!(p.key_provider.load_private_key(der).is_err());
}

#[test]
fn shares_and_secret_have_their_order() {
    let client = Box::new(Started::new([7; 64].into(), curve(1)));
    let server = respond(&client.share, &[9; 32].into(), curve(2)).unwrap();
    assert_eq!((client.share.len(), server.pub_key.len()), (CLIENT + 32, SERVER + 32));
    assert_eq!(client.share[CLIENT..], public(1));
    assert_eq!(server.pub_key[SERVER..], public(2));
    let secret = server.secret.secret_bytes().to_vec();
    let plain = curve(1).agree(public(2).try_into().unwrap()).unwrap();
    assert_eq!(secret.len(), 64);
    assert_eq!(secret[32..], plain.as_bytes()[..]);
    assert_eq!(client.complete(&server.pub_key).unwrap().secret_bytes(), secret);
}

fn refused<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::PeerMisbehaved(PeerMisbehaved::InvalidKeyShare)))
}

#[test]
fn shares_of_another_length_or_low_order_are_refused() {
    let client = || Box::new(Started::new([7; 64].into(), curve(1)));
    let (a, m) = (client().share, [9; 32].into());
    let b = respond(&a, &m, curve(2)).unwrap().pub_key;
    for n in (0..1400).filter(|n| *n != a.len()) {
        let mut x = a.clone();
        x.resize(n, 1);
        assert!(refused(respond(&x, &m, curve(2))), "client {n}");
    }
    for n in (0..1400).filter(|n| *n != b.len()) {
        let mut x = b.clone();
        x.resize(n, 1);
        assert!(refused(client().complete(&x)), "server {n}");
    }
    // 0, 1 and points of order 8, which all lead to zeros.
    let eight = "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800";
    for point in [vec![0; 32], [&[1][..], &[0; 31]].concat(), hex(&eight.into())] {
        assert!(refused(respond(&[&a[..CLIENT], &point].concat(), &m, curve(2))));
        assert!(refused(client().complete(&[&b[..SERVER], &point].concat())));
    }
}

/// Small, fast and repeatable. Not for keys.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Nothing a stranger can send may panic or pass.
#[test]
fn random_and_damaged_input() {
    let mut d = Dice(1);
    let client = || Box::new(Started::new([7; 64].into(), curve(1)));
    let (a, m) = (client().share, [9; 32].into());
    let good = respond(&a, &m, curve(2)).unwrap();
    let secret = good.secret.secret_bytes().to_vec();
    for _ in 0..300 {
        // Random coefficients are almost never all below the modulus.
        assert!(refused(respond(&d.bytes(CLIENT + 32), &m, curve(2))));
        // Any ciphertext gives some secret, but never the right one.
        let random = client().complete(&d.bytes(SERVER + 32)).unwrap();
        let mut x = good.pub_key.clone();
        x[d.below(SERVER)] ^= 1 << d.below(8);
        let damaged = client().complete(&x).unwrap();
        for s in [random, damaged] {
            assert_ne!(s.secret_bytes()[..32], secret[..32]);
        }
    }

    let key = Key::new().unwrap();
    let spki = key.to_spki();
    let signature = key.sign(b"c", b"text").unwrap();
    assert_eq!(signature.len(), SIGNATURE_LEN);
    let raw = raw_key(&spki).unwrap();
    assert!(verify(raw, b"c", b"text", &signature));
    assert!(raw_key(&spki[..spki.len() - 1]).is_none() && raw_key(&[&spki[..], &[0]].concat()).is_none());
    for n in 0..200 {
        let mut x = signature.clone();
        x[d.below(SIGNATURE_LEN)] ^= 1 << d.below(8);
        let length = d.below(5000);
        let (k, s) = (d.bytes(1952), d.bytes(length));
        assert!(!verify(raw, b"c", b"text", &x));
        assert!(!verify(raw, b"c", b"text", &s));
        assert!(!verify(raw, b"c", b"text", &d.bytes(SIGNATURE_LEN)));
        assert!(!verify(&k, b"c", b"text", &signature));
        assert!(!verify(&k[n..], b"c", b"text", &signature) && raw_key(&k).is_none());
    }
    assert!(!verify(raw, &[1; 256], b"text", &signature));
    assert!(key.sign(&[1; 256], b"text").is_err());

    let der = key.to_pkcs8();
    assert_eq!(Key::from_pkcs8(&der[..]).unwrap().to_spki(), spki);
    for n in 0..der.len() {
        assert!(Key::from_pkcs8(&der[..n]).is_none());
        if n < 22 {
            let mut x = der.clone();
            x[n] ^= 1;
            assert!(Key::from_pkcs8(&x[..]).is_none());
        }
    }
    assert!(Key::from_pkcs8(&[&der[..], &[0]].concat()).is_none());
    assert_eq!(format!("{key:?}"), "Key");

    let mut c = Crypter::new(&[3; 32], Iv::from([4; 12]));
    for _ in 0..2000 {
        let n = d.below(600);
        let mut b = d.bytes(n);
        let m = InboundOpaqueMessage::new(ContentType::ApplicationData, ProtocolVersion::TLSv1_2, &mut b);
        assert!(matches!(c.decrypt(m, d.next()), Err(Error::DecryptError)));
    }
}

#[test]
fn a_record_belongs_to_its_place() {
    let iv = [5; 12];
    let (mut a, mut b) = (Crypter::new(&[6; 32], Iv::from(iv)), Crypter::new(&[6; 32], Iv::from(iv)));
    let mut seal = |seq, text: &[u8]| {
        let typ = ContentType::ApplicationData;
        let m = OutboundPlainMessage { typ, version: ProtocolVersion::TLSv1_2, payload: OutboundChunks::Single(text) };
        let n = a.encrypted_payload_len(text.len());
        let sealed = a.encrypt(m, seq).unwrap();
        assert_eq!(sealed.payload.as_ref().len(), n);
        sealed.payload.as_ref().to_vec()
    };
    let mut open = |seq, record: &[u8]| {
        let mut x = record.to_vec();
        let m = InboundOpaqueMessage::new(ContentType::ApplicationData, ProtocolVersion::TLSv1_2, &mut x);
        b.decrypt(m, seq).map(|p| p.payload.to_vec())
    };
    for n in [0, 1, 15, 16, 17, 16384] {
        let text = vec![8; n];
        assert_eq!(open(n as u64, &seal(n as u64, &text)).unwrap(), text);
    }
    let first = seal(1, b"hello");
    assert_ne!(first, seal(2, b"hello"));
    for seq in [0, 2, u64::MAX] {
        assert!(open(seq, &first).is_err());
    }
    for bit in 0..first.len() * 8 {
        let mut x = first.clone();
        x[bit / 8] ^= 1 << (bit % 8);
        assert!(open(1, &x).is_err() && open(1, &first[..bit / 8]).is_err());
    }
    let c = Crypter::new(&[6; 32], Iv::from(iv));
    let mut seen = HashSet::new();
    for seq in (0..100_000).chain([1 << 32, u64::MAX - 1, u64::MAX]) {
        let mut expected = iv;
        expected[4..].iter_mut().zip(seq.to_be_bytes()).for_each(|(a, b)| *a ^= b);
        let nonce: [u8; 12] = c.nonce(seq).into();
        assert_eq!(nonce, expected);
        assert!(seen.insert(nonce));
    }
}

#[test]
fn nobody_gets_the_keys_of_a_connection() {
    let aead = SUITE.tls13().unwrap().aead_alg;
    assert!(aead.extract_keys([0; 32].into(), Iv::from([0; 12])).is_err());
}

/// The types wipe themselves. Copies on the stack are another matter, see REVIEW.md.
#[test]
fn secrets_are_wiped() {
    fn wiped<T: ZeroizeOnDrop>() {}
    wiped::<aes_gcm::Aes256Gcm>();
    wiped::<x25519_dalek::StaticSecret>();
    wiped::<x25519_dalek::SharedSecret>();
    wiped::<ml_kem::DecapsulationKey<ml_kem::MlKem768>>();
    wiped::<ml_dsa::SigningKey<ml_dsa::MlDsa65>>();
    // HMAC consists of two of these.
    wiped::<sha2::Sha384>();
    wiped::<Zeroizing<[u8; 64]>>();
}

#[test]
fn random_numbers_differ() {
    let (a, b) = (random::<32>().unwrap(), random::<32>().unwrap());
    assert!(*a != *b && *a != [0; 32]);
    // Each of the four parts is new every time, also for the same client.
    let client = Hybrid.start().unwrap().pub_key().to_vec();
    let mut seen = HashSet::new();
    for _ in 0..8 {
        let a = Hybrid.start().unwrap().pub_key().to_vec();
        let b = Hybrid.start_and_complete(&client).unwrap().pub_key;
        for part in [&a[..CLIENT], &a[CLIENT..], &b[..SERVER], &b[SERVER..]] {
            assert!(seen.insert(part.to_vec()));
        }
    }
    let key = Key::new().unwrap();
    assert_ne!(key.to_spki(), Key::new().unwrap().to_spki());
    assert_ne!(key.sign(&[], b"text").unwrap(), key.sign(&[], b"text").unwrap());
}

/// RFC 6979 A.2.5, P-256 with SHA-256: two messages and their signatures.
#[test]
fn former_signatures() {
    let n = |s: &str| (0..64).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect::<Vec<_>>();
    let secret = n("C9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721");
    let mut der = vec![0x30, 0x41, 2, 1, 0, 0x30, 0x13, 6, 7, 0x2a, 0x86, 0x48, 0xce, 0x3d, 2, 1];
    der.extend([6, 8, 0x2a, 0x86, 0x48, 0xce, 0x3d, 3, 1, 7, 4, 0x27, 0x30, 0x25, 2, 1, 1, 4, 0x20]);
    der.extend(&secret);
    let key = former::FormerKey::from_pkcs8(&der).unwrap();
    let public = key.public();
    assert_eq!(public[1..33], n("60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6"));
    assert_eq!(public[33..], n("7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299"));
    for (message, r, s) in [
        ("sample", "EFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716", "F7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8"),
        ("test", "F1ABB023518351CD71D881567B1EA663ED3EFCF6C5132B354F28D3B0B7D38367", "019F4113742A2B14BD25926B49C649155F267E60D3814B4C0CC84250E46F0083"),
    ] {
        let signature = rustls::sign::Signer::sign(&key, message.as_bytes()).unwrap();
        let mut wanted = vec![];
        for x in [n(r), n(s)] {
            let x: Vec<u8> = x.into_iter().skip_while(|b| *b == 0).collect();
            wanted.extend([2, x.len() as u8 + (x[0] >> 7)]);
            wanted.extend((x[0] >> 7 == 1).then_some(0));
            wanted.extend(x);
        }
        assert_eq!(signature, [&[0x30, wanted.len() as u8], &wanted[..]].concat());
        assert!(former::verify(&public, message.as_bytes(), &signature));
        assert!(!former::verify(&public, b"other", &signature));
        for i in 0..signature.len() {
            let mut bad = signature.clone();
            bad[i] ^= 1;
            assert!(!former::verify(&public, message.as_bytes(), &bad), "{i}");
        }
        assert!(!former::verify(&public, message.as_bytes(), &[&signature[..], &[0]].concat()));
    }
    assert!(former::FormerKey::from_pkcs8(&der[..der.len() - 1]).is_none());
    // Neither set accepts the other's signatures.
    let schemes = |p: rustls::crypto::CryptoProvider| p.signature_verification_algorithms.supported_schemes();
    assert_eq!(schemes(former::provider()), [rustls::SignatureScheme::ECDSA_NISTP256_SHA256]);
    assert_eq!(schemes(provider()), [rustls::SignatureScheme::ML_DSA_65]);
}
