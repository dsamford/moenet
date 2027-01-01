# Review of moenet-tls

First review: 2027-01-01, by the author of this version, who is an AI agent. The next one should be done by somebody else, from the code and not from this page. Neither replaces a professional audit. None exists for this crate, `rustls-pure`, `ml-kem` or `ml-dsa`.

Every line under `src/` was read against the standards named in the comments, and against the source of the library functions it calls.

## src/exchange.rs (from rustls-pure, cut down)

**Checked**

- Both shares must have exactly 1,216 and 1,120 bytes. All other lengths up to 1,399 are refused (test).
- The order is ML-KEM, then X25519, in both shares and in the secret (test, and OpenSSL agrees).
- A client key with coefficients that aren't reduced is refused, as FIPS 203 7.2 wants (132 published wrong keys).
- A damaged ciphertext gives another secret and no error, so an attacker learns nothing from it. ML-KEM compares in constant time.
- X25519 results of zero are refused. That check is x25519-dalek's, in constant time.
- Every exchange takes fresh numbers from the operating system: 96 bytes for the client, 64 for the server. An error there ends the handshake. An exchange can't be used twice, because `complete` consumes it.
- The X25519 half is never offered alone. rustls-pure did that, and it was removed.

**Not checked**

- The arithmetic inside `ml-kem` and `x25519-dalek`, beyond the published vectors. `ml-kem` has `unsafe` code for AVX2 and NEON. The vectors ran on x86-64 only.
- Timing. Nothing was measured here. rustls-pure's authors measured earlier versions of the libraries and found no difference.
- Seeds and scalars pass through the libraries by value. Copies can stay on the stack until something overwrites them.

## src/record.rs (from rustls-pure, cut down)

**Checked**

- The nonce is the IV xor the record number (test over 100,000 numbers and the largest ones). rustls counts up, and changes the key long before the counter could wrap.
- The header is authenticated, the real type is inside, and the lengths can't underflow. Short, moved, repeated and damaged records are refused (test, every bit of a record).
- The tag is compared in constant time and before decryption (source of `aes-gcm`).
- One key encrypts at most 2^24 records (RFC 8446 5.5). After that the connection changes its key and goes on: tested with 20 and 100 records per key, also against OpenSSL, in both directions.
- rustls-pure let a program take a connection's keys out if it asked for that. Here this always fails.

**Not checked**

- The arithmetic inside `aes-gcm`, `ghash` and `sha2`, beyond the vectors. Without AES instructions they use a slower constant-time version, which wasn't run.
- **Found:** `hmac` 0.13 leaves one copy of the padded key on the stack, although its own state is wiped. It concerns keys of the running handshake. Reading it takes access to the memory of this process. Not fixed here.

## src/signature.rs (new)

**Checked**

- Certificates and handshakes accept only ML-DSA-65. Ed25519, P-256, ML-DSA-44 and ML-DSA-87 are refused, both as certificates and as handshake signatures (OpenSSL).
- The context is part of what is signed, with its length in front. So an enrolment signature never passes as a handshake's (test).
- Keys and signatures have one length and one encoding. The private key is accepted only in the seed form.
- Signatures with and without added randomness equal the published ones byte by byte. Real ones always take fresh randomness.
- `==` is used only on public data.

**Not checked**

- The arithmetic inside `ml-dsa`, beyond the vectors.
- Signing needs a varying number of attempts. That is part of ML-DSA and reveals nothing about the key according to FIPS 204. It wasn't measured.
- `ml-dsa` panics after about 13,000 failed attempts in a row. With a chance of roughly 1 in 5 for each attempt, that doesn't happen by accident.

## src/former.rs (new, P-256 for one purpose)

A provider of its own for taking an older enrolment over. The usual provider doesn't know it, and the controller uses it only for the protocol `moenet-upgrade/1`.

**Checked**

- It adds ECDSA P-256 with SHA-256 and nothing else. Key exchange, cipher and random numbers are the same as above (test).
- The usual configuration still refuses P-256 certificates and signatures (OpenSSL).
- Signatures work in both directions between this crate and Node with OpenSSL (the controller's upgrade test).

**Not checked**

- The arithmetic inside `p256`, `ecdsa` and `elliptic-curve`. Their authors say that it takes constant time, and that no one has audited it.
- P-256 doesn't protect from quantum computers. Here it only proves who somebody is, at the moment of the upgrade. The exchange that protects the new secret is X25519MLKEM768.

## src/lib.rs (new, random numbers from rustls-pure)

**Checked:** one suite, one exchange, one signature (test). Random numbers come from `getrandom`, and an error is never ignored. Encoded private keys can't reach rustls by accident. `unsafe` is forbidden in this crate.

**Not checked:** the quality of the operating system's generator.

## Dependencies

- `aes-gcm`, `getrandom`, `hmac`, `ml-dsa`, `ml-kem`, `p256`, `rustls`, `sha2`, `x25519-dalek` and `zeroize` have exact versions in `Cargo.toml`, and all others in `Cargo.lock`. Only the functions called from here were read.
- RustSec database 1b4cf146 (2027-01-01): no known fault after an update. It found three in `serde_json` 1.0.149, one of them a stack overflow through crafted input. The controller and the transport now have 1.0.158, and the controller has a test for it.
- rustls itself was not reviewed.

## Published vectors

[Project Wycheproof](https://github.com/C2SP/wycheproof) at cb2308fa. "Left out" are inputs that TLS never leads to, such as other key and nonce lengths.

| File | Valid | Invalid | Left out |
|---|---|---|---|
| AES-GCM | 39 | 27 | 250 |
| X25519 | 264 and 254 that a library may refuse | 0 | 0 |
| ML-KEM-768 keys | 100 | 0 | 0 |
| ML-KEM-768 encapsulation | 133 | 132 | 0 |
| ML-KEM-768 decapsulation | 161 | 20 | 20 |
| HMAC-SHA-384 | 66 | 108 | 0 |
| HKDF-SHA-384 | 80 | 3 | 0 |
| ML-DSA-65 verification | 79 | 131 | 0 |
| ML-DSA-65 signing | 84 | 4 | 17 |

## Against OpenSSL 3.5.9

As client and as server, with certificates on both sides: 24 MB each way, key changes started by either side, a client that guesses the wrong exchange first, and refusals of every other exchange, cipher, signature and certificate type named above, as well as of a foreign authority.
