//! TLS13_AES_256_GCM_SHA384: the hash, the key derivation and the records.
//!
//! From rustls-pure 0.15.6, see lib.rs.
use aes_gcm::{
    aead::{AeadInOut, KeyInit, Nonce as AeadNonce, Tag as AeadTag},
    Aes256Gcm,
};
use hmac::Mac;
use rustls::{
    crypto::{
        cipher::{
            make_tls13_aad, AeadKey, InboundOpaqueMessage, InboundPlainMessage, Iv,
            MessageDecrypter, MessageEncrypter, Nonce, OutboundOpaqueMessage, OutboundPlainMessage,
            PrefixedPayload, Tls13AeadAlgorithm, UnsupportedOperationError,
        },
        hash, hmac as tls_hmac,
        tls13::HkdfUsingHmac,
    },
    CipherSuite, CipherSuiteCommon, ConnectionTrafficSecrets, ContentType, Error, ProtocolVersion,
    SupportedCipherSuite, Tls13CipherSuite,
};
use sha2::{Digest, Sha384};

pub(crate) const SUITE: SupportedCipherSuite = SupportedCipherSuite::Tls13(&Tls13CipherSuite {
    common: CipherSuiteCommon {
        suite: CipherSuite::TLS13_AES_256_GCM_SHA384,
        hash_provider: &Sha,
        // 2^24.5 full records per key (RFC 8446 5.5), rounded down. rustls
        // then changes the key and the connection goes on.
        confidentiality_limit: 1 << 24,
    },
    hkdf_provider: &HkdfUsingHmac(&Hmac),
    aead_alg: &Aead,
    quic: None,
});

struct Sha;

impl hash::Hash for Sha {
    fn start(&self) -> Box<dyn hash::Context> {
        Box::new(Running(Sha384::new()))
    }
    fn hash(&self, data: &[u8]) -> hash::Output {
        hash::Output::new(&Sha384::digest(data))
    }
    fn output_len(&self) -> usize {
        48
    }
    fn algorithm(&self) -> hash::HashAlgorithm {
        hash::HashAlgorithm::SHA384
    }
}

struct Running(Sha384);

impl hash::Context for Running {
    fn fork_finish(&self) -> hash::Output {
        hash::Output::new(&self.0.clone().finalize())
    }
    fn fork(&self) -> Box<dyn hash::Context> {
        Box::new(Running(self.0.clone()))
    }
    fn finish(self: Box<Self>) -> hash::Output {
        hash::Output::new(&self.0.finalize())
    }
    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}

pub(crate) struct Hmac;

impl tls_hmac::Hmac for Hmac {
    fn with_key(&self, key: &[u8]) -> Box<dyn tls_hmac::Key> {
        Box::new(HmacKey(
            hmac::Hmac::<Sha384>::new_from_slice(key).expect("HMAC takes keys of any length"),
        ))
    }
    fn hash_output_len(&self) -> usize {
        48
    }
}

struct HmacKey(hmac::Hmac<Sha384>);

impl tls_hmac::Key for HmacKey {
    fn sign_concat(&self, first: &[u8], middle: &[&[u8]], last: &[u8]) -> tls_hmac::Tag {
        let mut mac = self.0.clone();
        mac.update(first);
        middle.iter().for_each(|part| mac.update(part));
        mac.update(last);
        tls_hmac::Tag::new(&mac.finalize().into_bytes())
    }
    fn tag_len(&self) -> usize {
        48
    }
}

struct Aead;

impl Tls13AeadAlgorithm for Aead {
    fn encrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageEncrypter> {
        Box::new(Crypter::new(key.as_ref(), iv))
    }
    fn decrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageDecrypter> {
        Box::new(Crypter::new(key.as_ref(), iv))
    }
    fn key_len(&self) -> usize {
        32
    }
    /// Nobody gets the keys of a connection.
    fn extract_keys(&self, _: AeadKey, _: Iv) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        Err(UnsupportedOperationError)
    }
}

pub(crate) const TAG: usize = 16;

pub(crate) struct Crypter {
    cipher: Aes256Gcm,
    iv: Iv,
}

impl Crypter {
    pub(crate) fn new(key: &[u8], iv: Iv) -> Self {
        // rustls derives keys of key_len().
        Self { cipher: Aes256Gcm::new_from_slice(key).expect("a key of 32 bytes"), iv }
    }

    /// The IV xor the record's number (RFC 8446 5.3), so no two records under
    /// one key share a nonce. rustls never uses a number twice.
    pub(crate) fn nonce(&self, seq: u64) -> AeadNonce<Aes256Gcm> {
        Nonce::new(&self.iv, seq).0.into()
    }

    /// Encrypts in place.
    pub(crate) fn seal(&self, seq: u64, aad: &[u8], text: &mut [u8]) -> Result<AeadTag<Aes256Gcm>, Error> {
        self.cipher
            .encrypt_inout_detached(&self.nonce(seq), aad, text.into())
            .map_err(|_| Error::EncryptError)
    }

    /// Decrypts in place. The cipher compares the tag first, in constant time.
    pub(crate) fn open(&self, seq: u64, aad: &[u8], text: &mut [u8], tag: &[u8]) -> Result<(), Error> {
        let tag = tag.try_into().map_err(|_| Error::DecryptError)?;
        self.cipher
            .decrypt_inout_detached(&self.nonce(seq), aad, text.into(), tag)
            .map_err(|_| Error::DecryptError)
    }
}

impl MessageEncrypter for Crypter {
    fn encrypt(&mut self, msg: OutboundPlainMessage<'_>, seq: u64) -> Result<OutboundOpaqueMessage, Error> {
        let n = self.encrypted_payload_len(msg.payload.len());
        let mut payload = PrefixedPayload::with_capacity(n);
        payload.extend_from_chunks(&msg.payload);
        // The content, then its real type (RFC 8446 5.2).
        payload.extend_from_slice(&msg.typ.to_array());
        let tag = self.seal(seq, &make_tls13_aad(n), payload.as_mut())?;
        payload.extend_from_slice(&tag);
        // The outer type and version are the same for every record (5.1).
        Ok(OutboundOpaqueMessage::new(ContentType::ApplicationData, ProtocolVersion::TLSv1_2, payload))
    }

    fn encrypted_payload_len(&self, content: usize) -> usize {
        content + 1 + TAG
    }
}

impl MessageDecrypter for Crypter {
    fn decrypt<'a>(&mut self, mut msg: InboundOpaqueMessage<'a>, seq: u64) -> Result<InboundPlainMessage<'a>, Error> {
        let payload = &mut msg.payload;
        let n = payload.len().checked_sub(TAG).ok_or(Error::DecryptError)?;
        let aad = make_tls13_aad(payload.len());
        let (text, tag) = payload.split_at_mut(n);
        self.open(seq, &aad, text, tag)?;
        payload.truncate(n);
        msg.into_tls13_unpadded_message()
    }
}
