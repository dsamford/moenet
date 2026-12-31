# Rust mTLS link

`moenet-transport LINK.json` handles one connection and then exits. It is a separate Cargo package. The device worker and reference engine keep their own lockfiles and do not link transport dependencies. This is a qualification build. There is no deployment, registration, NAT traversal, routing or automatic reconnect.

## Build and test

From the repository root in PowerShell, choose a fresh build directory.

```powershell
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) '.cache/transport-check'
$manifest = 'rust-port/transport/Cargo.toml'
cargo +1.97.1 fetch --locked --manifest-path $manifest
cargo +1.97.1 build --release --locked --offline --manifest-path $manifest
cargo +1.97.1 test --release --locked --offline --manifest-path $manifest
node rust-port/transport/tests/loopback.mjs "$env:CARGO_TARGET_DIR/release/moenet-transport.exe" .
```

The last argument is the path to an unchanged fork checkout containing `runtime/wan`. The cross-check uses Node 22+ and the fork's OpenSSL 3 lab fixture to issue disposable ECDSA credentials. On Windows with Git's OpenSSL, set `$env:PATH="C:\Program Files\Git\mingw64\bin;$env:PATH"` in this shell if OpenSSL is missing. On Unix use the release binary without the `.exe` suffix.

The test connects exclusively to loopback. It exercises both directions against the fork's `dialChain` and `listenChain`, then two Rust peers and a synthetic worker subprocess with 24 readiness bytes, a 1,048,593-byte binary payload and EOF. It checks refusal of wrong peer names, leaf pins, client trust, ALPN and admission. This measures neither GPU correctness nor WAN throughput.

## Trust and scope

Both ends require TLS 1.3, the configured CA, a valid peer certificate with the right usage, the exact expected DNS SAN and matching ALPN. No common-name fallback, wildcard match or plaintext mode is available. `peer_sha256` optionally restricts the **DER leaf certificate** by SHA-256, independently of CA validation. All digests are 64 lowercase hexadecimal characters. Each hop can read the inference data it carries. Treat each peer as an authorized model operator.

The binary uses [rustls](https://docs.rs/rustls/0.23.49/rustls/) with the [rustls-pure provider](https://docs.rs/crate/rustls-pure/0.15.6), selected explicitly. Use ECDSA P-256, P-384 or Ed25519 chains, PEM certificate files with leaf first and a matching unencrypted PEM private key. The provider excludes RSA. It reports no external audit. The TLS code, dependency implementations and operating system are outside the engine's Verus proofs. No C crypto provider is enabled. Cargo can still include inactive optional packages in the lockfile.

Protect credentials, link plans, the worker executable, its environment, dependencies and worker plan against local modification throughout the session. Read plans only from trusted local storage. The transport never accepts a path, device setting or command from the peer. It verifies the worker and admission file hashes before listening. Protect the launcher too. These checks cannot make a mutable deployment directory safe.

## Chain mode

A local supervisor starts the following listener. Replace example identities and paths with actual site credentials.

```json
{
  "direction": "listen",
  "address": "127.0.0.1:46431",
  "peer_name": "coordinator.example",
  "ca": "/private/ca.pem",
  "cert": "/private/worker.pem",
  "key": "/private/worker.key",
  "timeout_ms": 180000,
  "protocol": "moenet-chain/1"
}
```

The other endpoint uses `"direction": "dial"`, the listener's explicit IP and port, its own credentials and the worker DNS name as `peer_name`. Addresses must be literal IP endpoints. Port zero is available for a listener, which reports `moenet_listening,PORT` to stderr. Binary stdin flows to the TLS stream and peer bytes flow to binary stdout. Use a direct pipe API that preserves raw bytes and drains both directions concurrently. An EOF closes that direction while allowing the final reply to drain.

This mode matches the TLS transport of [chain-tls.mjs](../../runtime/wan/chain-tls.mjs). The enclosing application still owns the chain hello, role, nonce and deployment checks, frame validation, heartbeat and shutdown. Do not attach raw prefill pipes to the chain protocol.

## Pinned prefill mode

On both Rust endpoints change `protocol` to `moenet-prefill/1` and set `plan_sha256` to the SHA-256 of the **exact worker admission file bytes**, including whitespace. This digest is configured locally at both sites. The dialer sends its 32-byte digest after authentication. The listener compares it and echoes it only on a match. Both sides check it before forwarding application traffic. This dedicated ALPN is separate from the fork's chain handshake.

The listener may also set this top-level field.

```json
"worker": {
  "exe": "/opt/moenet/moenet-gpu",
  "sha256": "<SHA-256 of the local worker executable>",
  "plan": "/private/worker-admission.json"
}
```

With this field the listener starts the pinned executable with the fixed arguments `prefill PLAN` only after authentication and admission. Worker stdout and stdin go to the authenticated channel and diagnostics remain local on stderr. Without this field the local supervisor owns both binary pipes and must independently enforce the admission. The dialer's controller must consume the worker readiness record and follow [the binary prefill protocol](../ADAPTIVE-PREFILL.md). It must check frame sizes, sequence numbers, reply counts and exit status before accepting results.

`timeout_ms` is in 1–600000. It bounds the overall connection and authentication phase, idle time with no successful transfer in either direction, and the final wait for a child. Choose a value covering cold worker loading. An application-level deadline for each request remains the controller's responsibility. On a failed link discard the session and any incomplete results.
