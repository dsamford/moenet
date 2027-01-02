# Rust mutual TLS link

`moenet-transport LINK.json` accepts **one authorized session** and exits after it ends. The listener can reject multiple candidates before granting that session. The device worker and reference engine keep independent Cargo lockfiles. Registration, route selection, NAT traversal, reconnect and request scheduling remain with the controller. [`moenet-net`](../controller/README.md) uses this crate's relay and worker launcher as a library, and covers registration and reconnects.

**For loopback and lab runs only, not for the internet.** The program uses classical key exchange and P-256 certificates, without protection against quantum computers. [`moenet-net`](../controller/README.md) replaces it.

## Upgrade from 51a3d8b

* Supply `peer_sha256` on **both** ends. Old plans with a missing or null pin fail before opening the socket. The value is the lowercase SHA-256 of the peer's DER leaf certificate. Keep the CA, exact DNS SAN and key usage checks as well.
* For two updated Rust endpoints use `moenet-prefill/2` for a prefill link or `moenet-chain/2` for a controller-owned chain. Match the protocol and timing settings on both ends. These versions add encrypted liveness records without inserting data into application pipes. An older peer must use the explicit legacy protocol. There is no automatic downgrade.
* Keep `moenet-chain/1` when connecting to the fork's [chain endpoint](../../runtime/wan/chain-tls.mjs). Its controller owns the hello, roles, nonce, heartbeat, frame validation and shutdown. Configure `peerSha256` on the Node side too.
* Allocate enough `shutdown_ms` for the slowest legitimate in-flight batch and final output. The worker gets EOF before forced termination. Do not run link-loss drills against a real GPU.

## Build and test

Use a fresh cache. The following PowerShell commands run from the repository root.

```powershell
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) '.cache/transport-check'
$manifest = 'rust-port/transport/Cargo.toml'
cargo +1.97.1 fetch --locked --manifest-path $manifest
cargo +1.97.1 build --release --locked --offline --manifest-path $manifest
cargo +1.97.1 test --release --locked --offline --manifest-path $manifest
node rust-port/transport/tests/loopback.mjs "$env:CARGO_TARGET_DIR/release/moenet-transport.exe" .
```

On Linux or macOS use a fresh target directory and the executable without a suffix.

```bash
set -euo pipefail
mkdir -p .cache
export CARGO_TARGET_DIR="$(mktemp -d "$PWD/.cache/transport.XXXXXXXX")"
manifest=rust-port/transport/Cargo.toml
cargo +1.97.1 fetch --locked --manifest-path "$manifest"
cargo +1.97.1 build --release --locked --offline --manifest-path "$manifest"
cargo +1.97.1 test --release --locked --offline --manifest-path "$manifest"
node rust-port/transport/tests/loopback.mjs "$CARGO_TARGET_DIR/release/moenet-transport" .
```

The last argument points at an unchanged fork checkout containing `runtime/wan`. The harness uses Node 22+ and the fork's OpenSSL 3 lab fixture to issue disposable ECDSA credentials. On Windows with Git's OpenSSL, set `$env:PATH="C:\Program Files\Git\mingw64\bin;$env:PATH"` in the current shell if needed.

The harness uses only loopback and a synthetic worker. It checks both Node/Rust chain directions, Rust chain version 2, prefill versions 1 and 2, exact 24-byte readiness and 1,048,593-byte payloads, pin and identity failures, concurrent and expired logins, worker crashes, graceful and forced shutdown, process reaping and heartbeats. These checks do not measure GPU correctness or WAN performance.

## Credentials

Obtain the intended adjacent host's public certificate over a trusted channel. The following local helper prints its leaf digest. Do not derive the expected pin from an unverified network connection.

```sh
node -e "const c=require('node:crypto'),fs=require('node:fs');console.log(c.createHash('sha256').update(new c.X509Certificate(fs.readFileSync(process.argv[1])).raw).digest('hex'))" peer.pem
```

All digests use 64 lowercase hexadecimal characters. The digest of PEM text differs from the certificate's DER digest. Coordinate pin changes when rotating a leaf. Both ends require TLS 1.3, a trusted certificate with the correct usage, an exact DNS SAN, the pinned leaf and matching ALPN. Wildcard or common-name substitution and plaintext are unavailable. Each hop can read the inference data it carries. Treat each peer as an authorized model operator.

The binary explicitly selects [rustls](https://docs.rs/rustls/0.23.49/rustls/) with [rustls-pure](https://docs.rs/crate/rustls-pure/0.15.6). Use ECDSA P-256, P-384 or Ed25519 chains, PEM certificate files with leaf first and a matching unencrypted PEM private key. This provider excludes RSA and reports no independent security audit. No C crypto provider is enabled. The engine's Verus proofs exclude the TLS stack, dependencies and OS. Keep qualification endpoints restricted to approved peers.

Protect credentials, link plans, worker executables, environment and dependencies against local modification throughout the session. The transport reads only locally configured paths and verifies the worker and admission file hashes before listening. These checks cannot make a mutable deployment directory safe.

## Pinned prefill

Replace the example values with actual credentials, pins and absolute local paths. The listener uses the coordinator's certificate digest as `peer_sha256`. On the dialer use the worker site's certificate digest, name and address, the dialer's own credentials and `"direction":"dial"`. Omit `worker` on the dialer.

```json
{
  "direction": "listen",
  "address": "127.0.0.1:46431",
  "peer_name": "coordinator.example",
  "peer_sha256": "<coordinator DER leaf SHA-256>",
  "ca": "/private/ca.pem",
  "cert": "/private/worker.pem",
  "key": "/private/worker.key",
  "timeout_ms": 30000,
  "establishment_timeout_ms": 180000,
  "handshake_ms": 3000,
  "shutdown_ms": 30000,
  "heartbeat_ms": 5000,
  "protocol": "moenet-prefill/2",
  "plan_sha256": "<worker admission file SHA-256>",
  "worker": {
    "exe": "/opt/moenet/moenet-gpu",
    "sha256": "<worker executable SHA-256>",
    "plan": "/private/worker-admission.json"
  }
}
```

Use literal IP endpoints. A listener with port zero reports `moenet_listening,PORT` on stderr. Both peers configure the SHA-256 of the exact admission file bytes, including whitespace. After authentication the dialer sends the 32-byte admission digest. The listener checks it and acknowledges only the selected candidate by echoing the digest. Both peers check admission before forwarding application bytes.

If configured, the prefill listener starts the pinned executable with fixed arguments `prefill PLAN` only after admission. Worker stdout and stdin use the authenticated link. Diagnostics stay local on stderr. Without the `worker` field the supervisor owns both binary pipes and the worker lifecycle. Preserve binary bytes in both directions. The dialer must consume the readiness record, check frame sizes, sequence numbers and reply counts, and enforce the [application protocol](../ADAPTIVE-PREFILL.md).

For [distributed DFlash2](../DISTRIBUTED-DFLASH2.md), use `moenet-prefill/2` and set `dflash2_target_sha256` **inside the pinned worker admission file** to the SHA-256 of the Nano target GGUF. The transport plan contains the hash of that file. It is independent of the worker admission digest and the draft model file hash. Use the dedicated coordinator to validate and assemble returned features.

## Rust chain links

For two Rust transports wrapping a controller stream, set `"protocol":"moenet-chain/2"` on both ends. Use the same credentials and mandatory peer pins as above. Omit `worker` and `plan_sha256`. The first application bytes belong to the controller's chain hello. The controller still validates the application protocol, roles, nonce and route, and manages both pipes. Close each input after sending the final application message and keep reading until the other side finishes. Use `moenet-chain/1` when talking directly to the fork's Node endpoint.

## Timing and shutdown

| Field | Bounds and default | Meaning |
|---|---|---|
| `timeout_ms` | Required, 1–600000 | Idle and delivery budget after admission. Version 2 needs at least 3 ms. |
| `establishment_timeout_ms` | Optional, 1–600000, defaults to `timeout_ms` | Overall time to establish an authorized session. Covers waiting for a peer or connecting, TLS and admission. |
| `handshake_ms` | 1–10000, default 3000 | Per-candidate TLS and admission deadline inside the overall budget. |
| `shutdown_ms` | 1–60000, default 30000 | Grace for child completion and cleanup. |
| `heartbeat_ms` | Version 2 only, 1 through floor(`timeout_ms` / 3) | Defaults to the smaller of 5000 ms and floor(`timeout_ms` / 3). |

The listener processes up to eight pending candidates concurrently. A failed, incomplete or unauthorized connection does not take the session slot. The overall establishment deadline is fixed. Only one authorized connection can launch the worker.

For a coordinator that loads weights before dialing, give the listener enough time to cover that startup. The example allows three minutes for establishment and 30 seconds of inactivity after admission. The dialer has its own establishment budget. Neither budget changes the heartbeat cadence or extends the per-candidate TLS handshake. Once admitted, worker loading is covered by the coordinator's separate readiness timeout. Omitting `establishment_timeout_ms` retains the previous behavior on both ends. The field is local to the updated transport and does not change the wire format.

The supervisor monitors worker exit while forwarding data. It reports a crash and withholds a clean end-of-stream until the worker exits successfully. On link failure it closes the worker input and drains its output while allowing a pending batch to finish. On Unix, when at least 25 seconds of grace remain after a link error, it allows five seconds for ordinary EOF before requesting shutdown with SIGTERM. This leaves at least 20 seconds to drain active GPU work. With a shorter allowance or on Windows, it waits for the applicable deadline after EOF. Only an unresponsive worker exceeding its grace is forcibly terminated and reaped.

**Forced termination is still a risk to an active GPU.** Size the grace for the deployment, keep an external supervisor, and retire unhealthy workers rather than retrying a partial request. The [HIP watchdog](../HIP-SAFETY.md) is a separate last resort for blocked driver calls.

After admission, version 2 carries authenticated records with a four-byte big-endian length. Lengths 1 through 65536 carry that many payload bytes, 0 is a heartbeat and `0xffffffff` ends that direction before TLS close notification. The transport strips these records before forwarding bytes. Normal EOF permits the opposite direction to finish its reply. A live but idle link can remain open across many idle intervals. Without a single byte from a peer for 20 seconds, the link counts as lost, even if `timeout_ms` is longer. That starts once the peer has sent two heartbeats in a row, less than 10 seconds apart; with rarer ones, `timeout_ms` applies. Any bytes count, so a slow transfer isn't silence, and neither is time in which this computer was asleep or the local consumer didn't read. Local writes do not prove that the remote endpoint is alive. The controller must separately bound each inference request because a responding transport cannot certify worker progress.

## Legacy transparent modes

For `moenet-prefill/1` omit `heartbeat_ms`. Admission and worker pinning still apply. After admission bytes flow without a transport envelope. For `moenet-chain/1` omit `heartbeat_ms`, `plan_sha256` and `worker`, and keep the mandatory peer pin. These modes preserve their original byte streams and rely on application traffic for liveness. A fully idle version 1 link still expires after `timeout_ms`.
