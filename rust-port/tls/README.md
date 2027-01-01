# moenet-tls

TLS 1.3 for moenet computers with one set of algorithms, in pure Rust: X25519MLKEM768 for the key exchange, ML-DSA-65 for certificates, and AES-256-GCM with SHA-384 for the data. Nothing else is offered or accepted. [rustls](https://docs.rs/rustls/0.23.49/rustls/) runs the protocol, and the [RustCrypto](https://github.com/RustCrypto) and [dalek](https://github.com/dalek-cryptography) crates do the arithmetic.

**Not for the internet yet.** This crate waits for a second, independent review. [REVIEW.md](REVIEW.md) says what was checked so far and what wasn't.

`exchange.rs` and `record.rs` come from [rustls-pure 0.15.6](https://docs.rs/crate/rustls-pure/0.15.6), Copyright (c) 2025 Furnace Contributors, [MIT License](LICENSE-rustls-pure). All other algorithms were removed.

## Checks

```sh
# From the repository root. Once, with internet access: published test vectors.
node rust-port/tls/tests/vectors.mjs VECTORS
MOENET_VECTORS="$PWD/VECTORS" cargo +1.97.1 test --locked --manifest-path rust-port/tls/Cargo.toml -- --include-ignored
# Against OpenSSL 3.5 or later, on Linux, over loopback.
cargo +1.97.1 build --release --locked --manifest-path rust-port/tls/Cargo.toml --example peer
python3 rust-port/tls/tests/openssl.py rust-port/tls/target/release/examples/peer
# Known faults in all dependencies. Repeat this regularly.
cargo install --locked cargo-audit
cargo audit -f rust-port/tls/Cargo.lock
cargo audit -f rust-port/controller/Cargo.lock
```
