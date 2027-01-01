// Test-only Node peers and mock workers. Neither ships in the Rust worker.
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {copyFileSync, existsSync, readFileSync} from 'node:fs';
import {connect, createServer} from 'node:net';
import {join, resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {connect as tlsConnect} from 'node:tls';
import {pathToFileURL} from 'node:url';
import {withTransport} from './fixture.mjs';

const [, , binary, baseline = '.'] = process.argv;
const exe = resolve(binary);
const wan = name => import(pathToFileURL(resolve(baseline, 'runtime/wan', name)));
const {dialChain, listenChain} = await wan('chain-tls.mjs');
const {labTls} = await wan('lab-tls.mjs');
const host = '127.0.0.1';
const payload = Buffer.alloc(1_048_593);
for (let i = 0; i < payload.length; i++) payload[i] = i * 19 + 11;
const reply = Buffer.from('hello from the adjacent layer');
const readiness = Buffer.alloc(24, 19);

async function exchange(child, socket) {
  const got = [];
  socket.on('data', x => got.push(x));
  const closed = once(socket, 'end');
  socket.write(reply);
  child.stdin.end(payload);
  await closed;
  socket.end();
  const result = await child.done;
  assert.equal(result.code, 0, result.log);
  assert.deepEqual(result.bytes, reply);
  assert.deepEqual(Buffer.concat(got), payload);
}

async function until(ready, ms, label) {
  const start = performance.now();
  while (!ready()) {
    if (performance.now() - start >= ms) throw Error(label);
    await delay(10);
  }
}

await withTransport(baseline, async fixture => {
  const {listen: listener, dial, dir, pin, sha, client, server, lab: {clientName}, save, track} = fixture;
  const launch = config => fixture.launch(exe, config);
  const script = join(dir, 'prefill');
  copyFileSync(new URL('mock-worker.cjs', import.meta.url), script);
  track(script);
  const workerPin = sha(readFileSync(process.execPath));
  function worker(mode) {
    const bytes = JSON.stringify({mode});
    const plan = save('worker', bytes);
    const trace = plan + '.events';
    track(trace);
    const config = {worker: {exe: process.execPath, sha256: workerPin, plan}, plan_sha256: sha(bytes)};
    const reaped = (...events) => {
      const [line, ...actual] = readFileSync(trace, 'utf8').trim().split('\n');
      assert.match(line, /^pid [1-9]\d*$/);
      assert.deepEqual(actual, events);
      // Signal 0 probes existence only. A zombie still has a PID on Unix.
      assert.throws(() => process.kill(Number(line.slice(4)), 0), {code: 'ESRCH'});
    };
    return {config, reaped, unopened: () => assert(!existsSync(trace), 'worker started before admission')};
  }

  const a = launch(listener);
  await exchange(a, await dialChain({...client, host, port: await a.port(), servername: server.name,
    peerSha256: pin(server), timeoutMs: 10_000}));
  console.log('Passed Node dial to Rust listener with mTLS and binary pipes.');
  const node = await listenChain({...server, host, port: 0, clientName, peerSha256: pin(client), timeoutMs: 10_000});
  try {
    const b = launch(dial(node.port));
    await exchange(b, await node.accept());
  } finally { await node.close(); }
  console.log('Passed Rust dial to Node listener with mTLS and binary pipes.');

  // No prefill admission bytes are sent on either chain version. Prove a
  // mismatched legacy ALPN cannot take the v2 session or force a downgrade.
  const framed = {protocol: 'moenet-chain/2', timeout_ms: 3000, heartbeat_ms: 300};
  const chain = launch({...listener, ...framed});
  const chainPort = await chain.port();
  const legacy = launch(dial(chainPort));
  legacy.stdin.end(reply);
  const mismatch = await legacy.done;
  assert.equal(mismatch.code, 1, mismatch.log);
  assert.equal(mismatch.bytes.length, 0);
  const caller = launch({...dial(chainPort), ...framed});
  chain.stdin.write(reply);
  caller.stdin.write(readiness);
  await until(() => chain.received() >= readiness.length && caller.received() >= reply.length,
    10_000, 'framed chain did not open');
  await delay(2 * framed.timeout_ms + 200);
  assert.equal(chain.received(), readiness.length);
  assert.equal(caller.received(), reply.length);
  caller.stdin.end(payload);
  await until(() => chain.received() >= readiness.length + payload.length, 10_000, 'chain payload timeout');
  chain.stdin.end(payload);
  const [sent, returned] = await Promise.all([chain.done, caller.done]);
  assert.equal(sent.code, 0, sent.log);
  assert.equal(returned.code, 0, returned.log);
  assert.deepEqual(sent.bytes, Buffer.concat([readiness, payload]));
  assert.deepEqual(returned.bytes, Buffer.concat([reply, payload]));
  console.log('Kept Rust chain/2 idle across two timeouts with exact binary pipes and no downgrade.');

  // Missing pins must fail before bind or connect. A malformed one must
  // never silently restore CA-only authentication.
  for (const plan of [listener, dial(node.port)]) {
    for (const peer_sha256 of [undefined, null, 'FF'.repeat(32)]) {
      const denied = await launch({...plan, peer_sha256}).done;
      assert.equal(denied.code, 1, denied.log);
      assert.match(denied.log, /peer_sha256|SHA-256|pin|expected a string/i);
      assert.doesNotMatch(denied.log, /moenet_listening/);
    }
  }
  console.log('Refused missing, null and noncanonical peer certificate pins in both directions.');

  function session(mode, protocol = 'moenet-prefill/1', fields = {}, serverOnly = {}) {
    const mock = worker(mode);
    const config = {protocol, plan_sha256: mock.config.plan_sha256, ...fields};
    const service = launch({...listener, ...config, ...mock.config, ...serverOnly});
    const peer = async (changes = {}) => launch({...dial(await service.port()), ...config, ...changes});
    return {...mock, service, peer};
  }

  async function roundTrip(s, idleMs = 0) {
    const peer = await s.peer();
    if (idleMs) {
      await until(() => peer.received() >= readiness.length, 10_000, 'worker readiness timeout');
      await delay(idleMs);
      assert.equal(peer.received(), readiness.length, 'heartbeat leaked onto worker stream');
    }
    peer.stdin.end(payload);
    const [tx, rx] = await Promise.all([s.service.done, peer.done]);
    assert.equal(tx.code, 0, tx.log);
    assert.equal(rx.code, 0, rx.log);
    assert.deepEqual(rx.bytes, Buffer.concat([readiness, payload]));
    s.reaped();
  }

  // Match listener-side SAN and pin errors independently, with the other
  // check correct. Neither server can admit this combination of credentials.
  for (const [label, changes] of [
    ['client certificate pin', {peer_sha256: pin(server)}],
    ['client DNS name', {peer_name: 'elsewhere.example'}],
  ]) {
    const bad = session('echo', 'moenet-prefill/1', {}, {...changes, timeout_ms: 2500});
    const peer = await bad.peer();
    peer.stdin.end(reply);
    const [tx, rx] = await Promise.all([bad.service.done, peer.done]);
    assert.equal(tx.code, 1, tx.log);
    assert.match(tx.log, /transport admission timeout/);
    assert.equal(rx.code, 1, rx.log);
    assert.equal(rx.bytes.length, 0);
    bad.unopened();
    console.log('Refused mismatched ' + label + ' before worker data.');
  }

  const alternate = await labTls(1);
  const s = session('echo', 'moenet-prefill/1', {timeout_ms: 30_000, handshake_ms: 9000});
  try {
    for (const [label, changes] of [
      ['server certificate pin', {peer_sha256: pin(client)}],
      ['server DNS name', {peer_name: 'elsewhere.example'}],
      ['client CA', {cert: alternate.client.cert, key: alternate.client.key}],
      ['ALPN', {protocol: 'moenet-chain/1', plan_sha256: undefined}],
      ['admission', {plan_sha256: sha('different')}],
    ]) {
      const refused = await s.peer(changes);
      refused.stdin.end(reply);
      const rx = await refused.done;
      assert.equal(rx.code, 1, label + ' dialer ' + rx.log);
      assert.equal(rx.bytes.length, 0);
      s.unopened();
      console.log('Refused mismatched ' + label + ' before worker data.');
    }
  } finally { await alternate.close(); }
  const silent = connect({host, port: await s.service.port()});
  silent.on('error', () => {});
  try {
    await once(silent, 'connect');
    const start = performance.now();
    await roundTrip(s);
    assert(performance.now() - start < 9000, 'silent connection blocked the legitimate login');
  } finally { silent.destroy(); }
  console.log('Passed prefill/1 on the same listener after refusals and alongside a silent connection.');

  const short = session('echo', 'moenet-prefill/1', {handshake_ms: 700});
  const waiting = connect({host, port: await short.service.port()});
  waiting.on('error', () => {});
  waiting.resume();
  try {
    await once(waiting, 'connect');
    await until(() => waiting.destroyed, 5000, 'login used the overall session timeout');
    short.unopened();
    await roundTrip(short);
  } finally { waiting.destroy(); }
  console.log('Expired a silent login separately and accepted the next valid peer.');

  const v2 = 'moenet-prefill/2';
  const idle = {timeout_ms: 3000, heartbeat_ms: 300};
  // A local coordinator may need to load a model before it can dial.
  const delayed = session('echo', v2, {...idle, establishment_timeout_ms: 15_000});
  await delayed.service.port();
  await delay(idle.timeout_ms + 500);
  delayed.unopened();
  await roundTrip(delayed, 2 * idle.timeout_ms + 200);
  console.log('Accepted a pinned worker after waiting longer than the idle budget.');
  console.log('Kept prefill/2 idle for two timeouts with exact readiness, payload and EOF.');

  // A short establishment budget also caps both sides of a login, even
  // with a much longer idle and per-candidate handshake allowance.
  const deadline = {establishment_timeout_ms: 2000, timeout_ms: 15_000, handshake_ms: 10_000};
  const early = session('echo', v2, deadline);
  const quietPort = await early.service.port();
  const establishedAt = performance.now();
  const candidate = connect({host, port: quietPort});
  candidate.on('error', () => {});
  try {
    await once(candidate, 'connect');
    const result = await early.service.done;
    assert.equal(result.code, 1, result.log);
    assert.match(result.log, /transport admission timeout/);
    assert(performance.now() - establishedAt < 9000, 'listener used the idle budget for admission');
    early.unopened();
  } finally { candidate.destroy(); }
  console.log('Listener enforced the establishment deadline while a candidate was silent.');

  const quietServer = createServer(socket => {
    socket.on('error', () => {});
    socket.resume();
  });
  quietServer.listen(0, host);
  await once(quietServer, 'listening');
  try {
    const service = launch({...dial(quietServer.address().port), ...deadline});
    const result = await service.done;
    assert.equal(result.code, 1, result.log);
    assert.match(result.log, /transport admission timeout/);
    assert.equal(result.bytes.length, 0);
  } finally { quietServer.close(); }
  console.log('Dialer enforced the establishment deadline before the longer handshake timeout.');

  const crash = session('crash', v2);
  const peer = await crash.peer();
  peer.stdin.write(reply); // keep input open so a pure relay would wait indefinitely
  const failed = await crash.service.done;
  assert.equal(failed.code, 1, failed.log);
  assert.match(failed.log, /prefill worker failed.*42/);
  assert.doesNotMatch(failed.log, /idle timeout/i);
  crash.reaped();
  peer.stdin.end();
  const remote = await peer.done;
  assert.equal(remote.code, 1, remote.log);
  console.log('Observed worker exit status 42 with an open controller pipe.');

  // A worker can close its output and still fail. Both ends must report
  // failure even after the controller has cleanly finished its own input.
  for (const protocol of ['moenet-prefill/1', v2]) {
    const late = session('late-crash', protocol);
    const remote = await late.peer();
    remote.stdin.end(reply);
    const [tx, rx] = await Promise.all([late.service.done, remote.done]);
    assert.equal(tx.code, 1, tx.log);
    assert.match(tx.log, /prefill worker failed.*42/);
    assert.equal(rx.code, 1, rx.log);
    late.reaped('eof');
    console.log('Rejected late worker failure after ' + protocol + ' controller EOF.');
  }

  // A disposable lab peer supplies the worker-plan digest, then drops
  // the link without close_notify. No live worker or GPU is involved.
  async function admit(s, protocol) {
    const socket = tlsConnect({host, port: await s.service.port(), servername: server.name,
      cert: readFileSync(client.cert), key: readFileSync(client.key), ca: readFileSync(client.ca),
      minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ALPNProtocols: [protocol]});
    socket.on('error', () => {});
    try {
      await once(socket, 'secureConnect');
      assert.equal(sha(socket.getPeerCertificate().raw), pin(server));
      assert.equal(socket.alpnProtocol, protocol);
      const wire = [];
      socket.on('data', chunk => wire.push(chunk));
      const pinBytes = Buffer.from(s.config.plan_sha256, 'hex');
      socket.write(pinBytes);
      function ready() {
        const data = Buffer.concat(wire);
        if (data.length < 32 + readiness.length) return false;
        assert.deepEqual(data.subarray(0, 32), pinBytes);
        if (protocol !== v2) {
          assert.deepEqual(data.subarray(32), readiness);
          return true;
        }
        const received = [];
        for (let off = 32; off + 4 <= data.length;) {
          const n = data.readUInt32BE(off);
          assert(n <= 65536, 'invalid readiness frame');
          off += 4;
          if (off + n > data.length) break;
          received.push(data.subarray(off, off + n));
          off += n;
        }
        const bytes = Buffer.concat(received);
        if (bytes.length < readiness.length) return false;
        assert.deepEqual(bytes, readiness);
        return true;
      }
      await until(ready, 10_000, 'no admitted worker readiness');
      return socket;
    } catch (error) { socket.destroy(); throw error; }
  }

  for (const [mode, protocol] of [['drain', 'moenet-prefill/1'], ['drain', v2], ['hang', v2]]) {
    const test = session(mode, protocol, {shutdown_ms: mode === 'hang' ? 900 : 4000});
    const socket = await admit(test, protocol);
    socket.destroy();
    const result = await test.service.done;
    assert.equal(result.code, 1, result.log);
    if (mode === 'hang') {
      assert.match(result.log, /prefill worker shutdown timeout/);
      test.reaped('eof');
      console.log('Reaped the deliberately stuck worker after bounded shutdown.');
    } else {
      test.reaped('eof', 'drained');
      console.log('Drained and reaped the mock after abrupt ' + protocol + ' link loss.');
    }
  }

  if (process.platform !== 'win32') {
    const test = session('term', v2);
    const socket = await admit(test, v2);
    const start = performance.now();
    socket.destroy();
    const result = await test.service.done;
    assert.equal(result.code, 1, result.log);
    assert.doesNotMatch(result.log, /worker shutdown timeout/);
    assert(performance.now() - start >= 5000, 'worker stop sent before EOF grace');
    test.reaped('eof', 'term', 'drained');
    console.log('Passed Unix EOF, delayed SIGTERM and 500 ms of simulated work before exit.');
  }

  const oneWay = session('echo', v2, {...idle, establishment_timeout_ms: 15_000});
  const muted = await admit(oneWay, v2);
  try {
    const start = performance.now();
    const result = await oneWay.service.done;
    assert.equal(result.code, 1, result.log);
    assert.match(result.log, /timeout/i);
    assert(performance.now() - start < 10_000, 'establishment deadline replaced heartbeat timeout');
    oneWay.reaped();
  } finally { muted.destroy(); }
  console.log('Detected missing inbound heartbeats despite successful outbound writes.');
});
