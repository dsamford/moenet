#!/usr/bin/env python3
"""This crate against OpenSSL 3.5 or later, as client and as server.

python3 openssl.py PEER    (PEER is the built example `peer`)
"""
import hashlib, os, subprocess, sys, tempfile, threading, time

peer = os.path.abspath(sys.argv[1])
dir = tempfile.mkdtemp()
port = 20000 + os.getpid() % 20000
N = 24_000_000  # bytes each way
data = bytes(((i * 0x9E3779B1) >> 13) & 255 for i in range(N))
sha = hashlib.sha256(data).hexdigest()


def sh(*args, ok=True, **kw):
    r = subprocess.run(args, cwd=dir, capture_output=True, timeout=60, **kw)
    assert not ok or r.returncode == 0, (args, r.stderr.decode())
    return r


def identity(name, algorithm="ML-DSA-65", ca="ca"):
    seed = ["-provparam", "ml-dsa.output_formats=seed-only"] if algorithm.startswith("ML-DSA") else []
    sh("openssl", "genpkey", *seed, "-algorithm", *algorithm.split(), "-outform", "DER", "-out", name + ".key")
    x = ["openssl", "req", "-x509", "-new", "-key", name + ".key", "-subj", "/CN=" + name, "-days", "2"]
    if name.startswith("ca"):
        x += ["-addext", "keyUsage=critical,keyCertSign"]
    else:
        x += ["-CA", ca + ".crt", "-CAkey", ca + ".key", "-addext", f"subjectAltName=DNS:{name}.test",
              "-addext", "basicConstraints=critical,CA:false"]
    sh(*x, "-outform", "DER", "-out", name + ".crt")
    sh("openssl", "x509", "-in", name + ".crt", "-out", name + ".pem")


def until(state):
    """Waits for a socket on our port: 0A listens, 01 is connected."""
    for _ in range(500):
        with open("/proc/net/tcp") as f:
            if any(x[1].endswith(f":{port:04X}") and x[3] == state for x in map(str.split, f)):
                return
        time.sleep(0.02)


def run(side, flags=(), limit=1 << 24, text=data, send=N, commands=False):
    """side is ours. Returns (our output, our messages, what OpenSSL printed)."""
    global port
    port += 1
    other = "dial" if side == "listen" else "listen"
    cert = ["-cert", other + ".crt", "-key", other + ".key", "-CAfile", "ca.pem", "-tls1_3"]
    tool = (["openssl", "s_client", "-connect", f"127.0.0.1:{port}", "-servername", "listen.test", "-verify_hostname", "listen.test",
             "-verify_return_error"] if side == "listen" else
            ["openssl", "s_server", "-accept", f"127.0.0.1:{port}", "-Verify", "3", "-verify_return_error", "-naccept", "1", "-nbio"])
    # -quiet: every byte of stdin is data.
    tool += cert + ([] if commands else ["-quiet"]) + list(flags)
    ours = [peer, side, str(port), dir, str(len(text) if not commands else commands), str(send), str(limit)]
    pipes = dict(cwd=dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    first, second = (ours, tool) if side == "listen" else (tool, ours)
    a = subprocess.Popen(first, **pipes)
    until("0A")
    b = subprocess.Popen(second, **pipes)
    we, they = (a, b) if side == "listen" else (b, a)

    def feed():
        if commands:
            until("01")  # OpenSSL takes a command only as a read of its own
            time.sleep(1)
        try:
            for part in (text if commands else [text]):
                they.stdin.write(part)
                they.stdin.flush()
                if commands:
                    time.sleep(0.3)
        except OSError:
            pass  # a refused connection
    threading.Thread(target=feed, daemon=True).start()
    got = []
    drain = threading.Thread(target=lambda: got.append(they.stdout.read()))
    complaints = []
    errors = threading.Thread(target=lambda: complaints.append(they.stderr.read().decode()))
    drain.start(), errors.start()
    try:
        out, err = we.communicate(timeout=30)
        drain.join(5)
    except subprocess.TimeoutExpired:
        we.kill(), they.kill()
        errors.join(5)
        raise SystemExit(f"no end: {side} {flags}\n{we.stderr.read().decode()}\n{complaints}")
    finally:
        for p in (we, they):
            p.kill(), p.wait()
    drain.join(5)
    return we.returncode, out.decode().strip(), err.decode(), b"".join(x for x in got if x)


version = sh("openssl", "version").stdout.decode().split()[1]
assert tuple(map(int, version.split(".")[:2])) >= (3, 5), version
for name in ("ca", "listen", "dial"):
    identity(name)
for side in ("listen", "dial"):
    # 100 records per key: both directions change keys many times.
    for limit in (1 << 24, 100):
        code, digest, err, got = run(side, limit=limit)
        assert code == 0 and digest == sha and got == data, (side, limit, code, err, len(got))
        assert "group X25519MLKEM768" in err
    # OpenSSL changes its key and asks for ours.
    parts = [b"one\n", b"K\n", b"two\n", b"k\n", b"three\n"]
    code, digest, err, got = run(side, text=parts, commands=len("one\ntwo\nthree\n"), send=5000)
    assert code == 0 and digest == hashlib.sha256(b"one\ntwo\nthree\n").hexdigest(), (side, err)
    assert data[:5000] in got
    # It offers or takes the hybrid only after a retry, or never.
    assert run(side, ["-groups", "*X25519:X25519MLKEM768"] if side == "listen" else [], text=b"x", send=1)[0] == 0
    for flags in (["-groups", "X25519"], ["-groups", "P-256:P-384"], ["-groups", "SecP256r1MLKEM768"], ["-groups", "MLKEM768"],
                  ["-ciphersuites", "TLS_AES_128_GCM_SHA256:TLS_CHACHA20_POLY1305_SHA256"],
                  ["-sigalgs", "ecdsa_secp256r1_sha256:ed25519:mldsa44:mldsa87"]):
        code, _, err, got = run(side, flags, text=b"x", send=1)
        assert code != 0 and "group" not in err, (side, flags, err)
why = set()
identity("dial")  # a new one from the right authority is fine
assert run("listen", text=b"x", send=1)[0] == 0
# Another authority, and certificates with other algorithms.
for algorithm in ("ML-DSA-65", "ML-DSA-44", "ML-DSA-87", "ED25519", "EC -pkeyopt ec_paramgen_curve:P-256"):
    for side in ("listen", "dial"):
        other = "dial" if side == "listen" else "listen"
        keep = {x: open(f"{dir}/{other}.{x}", "rb").read() for x in ("key", "crt")}
        identity("ca2", algorithm)
        identity(other, algorithm, "ca2" if algorithm == "ML-DSA-65" else "ca")
        code, _, err, _ = run(side, ["-CAfile", "ca.pem"], text=b"x", send=1)
        assert code != 0 and "error" in err.lower(), (side, algorithm)
        why.add(err.strip().splitlines()[-1])
        for x, b in keep.items():
            open(f"{dir}/{other}.{x}", "wb").write(b)
subprocess.run(["rm", "-rf", dir])
print(f"OpenSSL {version}: both directions, {N // 10**6} MB each way, key changes, refusals")
print(*sorted(why), sep="\n")
