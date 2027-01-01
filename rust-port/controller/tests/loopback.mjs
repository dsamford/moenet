// The real program end to end, over loopback, with temporary keys and a
// stand-in for the GPU worker. A second worker, written here with OpenSSL's
// primitives, checks that the messages and proofs are what README.md says.
// node loopback.mjs MOENET-NET   (Node 24.8 or later)
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash, createHmac, createPrivateKey, createPublicKey, generateKeyPairSync, randomBytes, sign, X509Certificate} from 'node:crypto';
import {copyFileSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {connect, createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {connect as tlsConnect, createServer as tlsServer} from 'node:tls';

const exe = resolve(process.argv[2]), host = '127.0.0.1';
const sha = b => createHash('sha256').update(b).digest('hex');
const json = f => JSON.parse(readFileSync(f, 'utf8'));
const root = mkdtempSync(join(tmpdir(), 'moenet-net-'));
const children = new Set();
let count = 0;
const folder = name => join(root, name + '-' + count++);
const own = (state, ...f) => join(state, 'enrolment-2', ...f);

function start(...args) {
  const p = spawn(exe, args, {cwd: root});
  children.add(p);
  const log = [], out = [];
  createInterface({input: p.stderr}).on('line', l => log.push(l));
  p.stdout.on('data', b => out.push(b));
  p.stdin.on('error', () => {});
  const done = new Promise(r => p.on('close', (code, signal) => {
    children.delete(p);
    r({code, signal, out: Buffer.concat(out), log: log.join('\n')});
  }));
  const line = async (text, ms = 30_000) => {
    for (const end = performance.now() + ms; performance.now() < end; await delay(10)) {
      const l = log.find(l => l.startsWith(text));
      if (l) return l.slice(text.length);
      if (p.exitCode !== null || p.signalCode) break;
    }
    throw Error('missing ' + text + ' in\n' + log.join('\n'));
  };
  return {p, done, log, line, kill: s => p.kill(s)};
}
async function run(...args) {
  const r = await start(...args).done;
  if (r.code) throw Error(r.log);
  return r.out.toString().trim();
}
const freePort = async () => {
  const s = createServer().listen(0, host);
  await new Promise(r => s.once('listening', r));
  const {port} = s.address();
  await new Promise(r => s.close(r));
  return port;
};
async function serve(state, port = 0) {
  port ||= await freePort();
  const s = start('serve', '--state', state, '--listen', host + ':' + port);
  await s.line('moenet_listening,');
  return {...s, state, port, pin: await s.line('moenet_pin,'),
    list: async () => JSON.parse(await run('list', '--state', state)),
    tell: (command, id) => run(command, '--state', state, '--worker', id),
    async stop() { await run('stop', '--state', state); return s.done; }};
}
const joining = (s, state, name = 'gpu-1', extra = []) =>
  start('join', '--state', state, '--server', host + ':' + s.port, '--pin', s.pin, '--name', name, ...extra);
async function enrol(s, state, ...rest) {
  const j = joining(s, state, ...rest);
  const id = (await j.line('moenet_code,')).slice(0, 32);
  await s.line('moenet_pending,' + id);
  assert.equal(await s.tell('approve', id), 'Approved ' + id);
  const r = await j.done;
  assert.equal(r.code, 0, r.log);
  return id;
}

// The stand-in from the transport's tests, started as `prefill PLAN`.
copyFileSync(new URL('../../transport/tests/mock-worker.cjs', import.meta.url), join(root, 'prefill'));
const exeSha = sha(readFileSync(process.execPath));
function engine(mode) {
  const plan = folder(mode) + '.json', bytes = JSON.stringify({mode});
  writeFileSync(plan, bytes);
  const trace = plan + '.events';
  return {plan, sha: sha(bytes), args: ['--exe', process.execPath, '--exe-sha256', exeSha, '--plan', plan, '--plan-sha256', sha(bytes)],
    events: () => existsSync(trace) ? readFileSync(trace, 'utf8').trim().split('\n') : []};
}
const gone = pid => assert.throws(() => process.kill(pid, 0), {code: 'ESRCH'});
const work = (state, e, ...more) => start('work', '--state', state, ...e.args, ...more);
async function link(s, id, e, change = {}) {
  const worker = (await s.list()).workers.find(w => w.id === id);
  const file = folder('link') + '.json';
  writeFileSync(file, JSON.stringify({direction: 'dial', protocol: 'moenet-prefill/2', plan_sha256: e.sha,
    peer_sha256: worker.fingerprint, state: s.state, worker: id, timeout_ms: 15_000, ...change}));
  return start(file);
}
const ready = async (s, id, status = 'ready') => {
  for (let i = 0; i < 1000; i++) {
    if ((await s.list()).workers.find(w => w.id === id)?.status === status) return;
    await delay(20);
  }
  throw Error('worker never became ' + status);
};
const until = async (ok, label, ms = 20_000) => {
  for (const end = performance.now() + ms; performance.now() < end; await delay(10)) if (ok()) return;
  throw Error(label);
};
const payload = randomBytes(1_048_593), greeting = Buffer.alloc(24, 19);
async function echo(s, id, e) {
  const l = await link(s, id, e);
  l.p.stdin.end(payload);
  const r = await l.done;
  assert.equal(r.code, 0, r.log);
  assert.deepEqual(r.out, Buffer.concat([greeting, payload]));
}
const refused = async (l, text) => {
  const r = await l.done;
  assert.equal(r.code, 1);
  assert.match(r.log, text);
  assert.equal(r.out.length, 0);
};

// The second worker.
const SUITE = 'X25519MLKEM768 ML-DSA-65 AES-256-GCM-SHA384';
const hex = b => Buffer.from(b, 'hex');
const frame = m => {
  const body = typeof m === 'string' ? Buffer.from(m) : Buffer.from(JSON.stringify(m));
  const n = Buffer.alloc(4);
  n.writeUInt32BE(body.length);
  return Buffer.concat([n, body]);
};
/** An open connection, or the reason why there is none. */
function dial(s, alpn, options = {}) {
  return new Promise((done, fail) => {
    const c = tlsConnect({host, port: s.port, servername: 'coordinator.moenet.test', ALPNProtocols: [alpn], minVersion: 'TLSv1.3',
      ecdhCurve: 'X25519MLKEM768', rejectUnauthorized: false, ...options});
    let data = Buffer.alloc(0), ended = false;
    c.on('data', b => { data = Buffer.concat([data, b]); });
    c.on('error', fail);
    c.on('close', () => { ended = true; fail(Error('closed')); });
    c.on('secureConnect', () => done({
      c, send: m => c.write(Buffer.isBuffer(m) ? m : frame(m)), got: () => data.length,
      pin: sha(c.getPeerCertificate(true).raw),
      secret: (label, ...context) => c.exportKeyingMaterial(32, label, Buffer.concat(context)),
      closed: () => until(() => ended, 'connection stayed open'),
      async next() {
        await until(() => ended || data.length >= 4 && data.length >= 4 + data.readUInt32BE(), 'no message');
        if (data.length < 4) return null;
        const n = 4 + data.readUInt32BE(), m = JSON.parse(data.subarray(4, n));
        data = data.subarray(n);
        return m;
      },
    }));
  });
}
const mac = (key, text, exported) => createHmac('sha256', key).update(text).update(exported).digest('hex');
/** Everything that a member has, from the files of a real worker. */
const member = state => {
  const m = json(own(state, 'member.json'));
  return {...m, key: readFileSync(own(state, 'worker.key'), 'utf8'), digest: hex(sha(new X509Certificate(m.certificate).raw))};
};
const loginOptions = m => ({ca: m.ca, key: m.key, cert: m.certificate, rejectUnauthorized: true});
const loginProof = (t, m, who = 'worker', secret = m.secret) =>
  mac(hex(secret), 'moenet-login/2 ' + who, t.secret('EXPORTER-moenet-login/2', hex(t.pin), m.digest));

const cases = {
  async 'enrolment, two sessions, refusals and a restart'() {
    const e = engine('echo'), state = folder('server'), worker = folder('worker');
    let s = await serve(state);
    await refused(joining({...s, pin: '0'.repeat(64)}, folder('wrong-pin')), /certificate that you pinned/);
    const d = joining(s, folder('denied'));
    const other = (await d.line('moenet_code,')).slice(0, 32);
    await s.line('moenet_pending,' + other);
    await assert.rejects(s.tell('approve', '0'.repeat(32)), /no pending/);
    await s.tell('deny', other);
    await refused(d, /denied or expired/);

    const cards = ['--devices', 'gpu0,gpu1,gpu2'];
    const id = await enrol(s, worker, 'gpu-1', cards);
    for (const dir of [own(worker), own(state), own(state, 'authority'), own(state, 'workers')])
      for (const f of readdirSync(dir)) {
        const m = statSync(join(dir, f));
        assert.equal(m.mode & 0o777, m.isDirectory() ? 0o700 : f === 'lock' ? m.mode & 0o777 : 0o600, f);
      }
    assert.match(await run('join', '--state', worker, '--server', host + ':' + s.port, '--pin', s.pin, ...cards), /already/);
    await refused(joining(s, worker, 'other', cards), /settings differ/);

    await refused(await link(s, id, e), /isn't connected/);
    const w = work(worker, e);
    await ready(s, id);
    await refused(await link(s, id, e, {plan_sha256: '1'.repeat(64)}), /hasn't chosen this plan/);
    await refused(await link(s, id, e, {peer_sha256: '1'.repeat(64)}), /another certificate/);
    await refused(await link(s, id, e, {worker: '1'.repeat(32)}), /unknown worker/);
    await refused(await link(s, id, e, {state: folder('none')}), /no running coordinator/);
    assert.deepEqual(e.events(), []); // nothing started before admission
    const busy = await link(s, id, e);
    await ready(s, id, 'running');
    await refused(await link(s, id, e), /already runs a session/);
    // One folder, one program.
    await refused(work(worker, e), /another moenet program/);
    await refused(start('serve', '--state', state, '--listen', host + ':0'), /another moenet program/);
    busy.p.stdin.end(payload);
    assert.deepEqual((await busy.done).out, Buffer.concat([greeting, payload]));
    await ready(s, id);
    await echo(s, id, e);

    // The coordinator is killed. Its worker comes back by itself.
    await ready(s, id);
    s.kill('SIGKILL');
    await s.done;
    s = await serve(state, s.port);
    await ready(s, id);
    await echo(s, id, e);
    for (const pid of e.events()) gone(Number(pid.slice(4)));
    await ready(s, id);
    w.kill('SIGTERM');
    assert.equal((await w.done).code, 0);
    assert.equal((await s.stop()).code, 0);
    assert.deepEqual(readdirSync(own(state)).sort(), ['authority', 'lock', 'workers']);

    // The coordinator lost this worker's record, as after an old backup.
    rmSync(own(state, 'workers', id + '.json'));
    s = await serve(state, s.port);
    await refused(work(worker, e), /doesn't know this worker/);
    assert.equal(await enrol(s, worker, 'gpu-1', cards), id);
    await s.stop();
  },

  async 'a second implementation enrols and logs in'() {
    const s = await serve(folder('server'));
    const {privateKey, publicKey} = generateKeyPairSync('ml-dsa-65');
    const spki = publicKey.export({type: 'spki', format: 'der'}), id = sha(spki).slice(0, 32);
    const request = {version: 2, suite: SUITE, public_key: spki.toString('base64'), name: 'second', devices: ['gpu0']};
    const ask = async (change = {}, key = privateKey, context = 'moenet-enrol/2') => {
      const t = await dial(s, 'moenet-enrol/2');
      assert.equal(t.pin, s.pin);
      assert.equal(t.c.getCipher().standardName, 'TLS_AES_256_GCM_SHA384');
      const r = {...request, ...change};
      const text = Buffer.concat([t.secret('EXPORTER-moenet-enrol-request/2', hex(s.pin), Buffer.alloc(32)), hex(sha(JSON.stringify(r)))]);
      return {...t, r, signature: sign(null, text, {key, context: Buffer.from(context)}).toString('base64')};
    };
    // Wrong key, wrong purpose, wrong connection, another request.
    for (const t of [await ask({}, generateKeyPairSync('ml-dsa-65').privateKey), await ask({}, privateKey, 'other')]) {
      t.send({request: t.r, signature: t.signature});
      assert.equal(await t.next(), null);
    }
    const first = await ask(), second = await ask();
    second.send({request: second.r, signature: first.signature});
    assert.equal(await second.next(), null);
    first.send({request: {...first.r, name: 'renamed'}, signature: first.signature});
    assert.equal(await first.next(), null);
    for (const change of [{suite: 'X25519 ECDSA-P256 AES-128-GCM-SHA256'}, {version: 1}]) {
      const t = await ask(change);
      t.send({request: t.r, signature: t.signature});
      assert.equal(await t.next(), null);
    }
    assert.deepEqual((await s.list()).pending, []);

    const grant = async () => {
      const t = await ask();
      t.send({request: t.r, signature: t.signature});
      await until(() => s.log.filter(l => l.startsWith('moenet_pending,' + id)).length, 'no request');
      for (let i = 0; i < 200 && !(await s.list()).pending.length; i++) await delay(10);
      const approved = s.tell('approve', id).then(v => v, e => e);
      const {granted} = await t.next();
      const digest = hex(sha(new X509Certificate(granted.certificate).raw));
      return {...t, approved, m: {...granted, digest, key: privateKey.export({type: 'pkcs8', format: 'pem'}),
        secret: t.secret('EXPORTER-moenet-enrol-secret/2', hex(s.pin), digest).toString('hex')}};
    };
    // Gone, silent about its secret, or with the wrong one: not a member.
    let t = await grant();
    t.c.destroy();
    assert.ok(await t.approved instanceof Error);
    for (const secret of [Buffer.alloc(32), null]) {
      t = await grant();
      const exported = t.secret('EXPORTER-moenet-login/2', hex(s.pin), t.m.digest);
      // null: the coordinator's text instead of the worker's.
      t.send({proof: mac(secret ?? hex(t.m.secret), secret ? 'moenet-enrol/2 worker' : 'moenet-enrol/2 coordinator', exported)});
      assert.ok(await t.approved instanceof Error);
      assert.equal(await t.next(), null);
      assert.deepEqual((await s.list()).workers, []);
    }
    // Its certificate alone is worth nothing.
    const outsider = await dial(s, 'moenet-tunnel/2', loginOptions(t.m));
    outsider.send({proof: loginProof(outsider, t.m)});
    assert.deepEqual(await outsider.next(), {accepted: false, reason: 'unknown'});

    t = await grant();
    const {m} = t, exported = t.secret('EXPORTER-moenet-login/2', hex(s.pin), m.digest);
    t.send({proof: mac(hex(m.secret), 'moenet-enrol/2 worker', exported)});
    assert.deepEqual(await t.next(), {proof: mac(hex(m.secret), 'moenet-enrol/2 coordinator', exported)});
    assert.equal(await t.approved, 'Approved ' + id);
    assert.equal((await s.list()).workers[0].id, id);

    const c = new X509Certificate(m.certificate), ca = new X509Certificate(m.ca);
    assert.ok(c.checkIssued(ca) && c.verify(ca.publicKey) && ca.verify(ca.publicKey) && ca.ca && !c.ca);
    assert.equal(c.publicKey.asymmetricKeyType, 'ml-dsa-65');
    assert.equal(c.subjectAltName, 'DNS:worker.moenet.test');

    // Logins with planted errors. Node checks the coordinator's chain too.
    const open = () => dial(s, 'moenet-tunnel/2', loginOptions(m));
    const earlier = await open(), recorded = loginProof(earlier, m);
    for (const proof of [t => loginProof(t, m, 'worker', '00'.repeat(32)), t => loginProof(t, m, 'coordinator'), () => recorded,
      t => mac(hex(m.secret), 'moenet-enrol/2 worker', t.secret('EXPORTER-moenet-login/2', hex(s.pin), m.digest)),
      t => mac(hex(m.secret), 'moenet-login/2 worker', t.secret('EXPORTER-moenet-enrol-secret/2', hex(s.pin), m.digest))]) {
      const t = await open();
      t.send({proof: proof(t)});
      assert.deepEqual(await t.next(), {accepted: false, reason: 'proof'});
      assert.equal(await t.next(), null);
    }
    earlier.send({proof: recorded});
    assert.deepEqual(await earlier.next(), {accepted: true, proof: loginProof(earlier, m, 'coordinator')});
    // One connection for each worker.
    const twice = await open();
    twice.send({proof: loginProof(twice, m)});
    assert.deepEqual(await twice.next(), {accepted: false, reason: 'connected'});
    await s.tell('revoke', id);
    await earlier.closed();
    const late = await open();
    late.send({proof: loginProof(late, m)});
    assert.deepEqual(await late.next(), {accepted: false, reason: 'revoked'});
    assert.ok(!readFileSync(own(s.state, 'workers', id + '.json'), 'utf8').includes(m.secret));
    await s.stop();
    for (const secret of [m.secret, json(own(s.state, 'workers', id + '.json')).request.public_key]) assert.ok(!s.log.join().includes(secret));
  },

  async 'no side accepts older algorithms'() {
    const s = await serve(folder('server')), worker = folder('worker');
    await enrol(s, worker);
    const m = member(worker);
    assert.equal(createPrivateKey(m.key).asymmetricKeyType, 'ml-dsa-65');
    assert.deepEqual(createPublicKey(m.key).export({type: 'spki', format: 'der'}),
      new X509Certificate(m.certificate).publicKey.export({type: 'spki', format: 'der'}));
    for (const change of [{ecdhCurve: 'X25519'}, {ecdhCurve: 'P-256'}, {ecdhCurve: 'P-384'}, {ecdhCurve: 'X25519:P-256:P-384'},
      {ciphers: 'TLS_AES_128_GCM_SHA256'}, {ciphers: 'TLS_CHACHA20_POLY1305_SHA256'}, {minVersion: 'TLSv1.2', maxVersion: 'TLSv1.2'},
      {sigalgs: 'ecdsa_secp256r1_sha256:ed25519:rsa_pss_rsae_sha256'}])
      for (const alpn of ['moenet-enrol/2', 'moenet-tunnel/2'])
        await assert.rejects(dial(s, alpn, {...loginOptions(m), ...change}), JSON.stringify(change));
    await assert.rejects(dial(s, 'moenet-enroll/1', loginOptions(m)));
    // A client that guesses X25519 first is asked for the hybrid.
    (await dial(s, 'moenet-tunnel/2', {...loginOptions(m), ecdhCurve: 'X25519:X25519MLKEM768'})).c.destroy();
    await s.stop();
    // This worker and a coordinator with the right certificate, but older algorithms.
    const identity = {key: readFileSync(own(s.state, 'authority/coordinator.key')), cert: readFileSync(own(s.state, 'authority/coordinator.crt')),
      ca: m.ca, requestCert: true, ALPNProtocols: ['moenet-tunnel/2']};
    const impostor = async (change, answer) => {
      let shaken = 0;
      const fake = tlsServer({minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768', ...identity, ...change}, c => {
        shaken++;
        c.on('error', () => {});
        c.once('data', b => {
          const exported = c.exportKeyingMaterial(32, 'EXPORTER-moenet-login/2', Buffer.concat([hex(s.pin), m.digest]));
          c.end(frame(answer(JSON.parse(b.subarray(4)).proof, exported)));
        });
      });
      fake.on('tlsClientError', () => {});
      await new Promise(r => fake.listen(s.port, host, r));
      const r = await joining(s, worker).done;
      await new Promise(r => fake.close(r));
      return {...r, shaken};
    };
    const honest = (_, exported) => ({accepted: true, proof: mac(hex(m.secret), 'moenet-login/2 coordinator', exported)});
    for (const change of [{ecdhCurve: 'X25519'}, {ecdhCurve: 'P-256:P-384'}, {ciphers: 'TLS_AES_128_GCM_SHA256'}]) {
      const r = await impostor(change, honest);
      assert.equal(r.code + ' ' + r.shaken, '1 0', JSON.stringify(change));
    }
    // The stand-in itself works. Then the right certificate without the secret.
    const r = await impostor({}, honest);
    assert.equal(r.code, 0, r.log);
    for (const answer of [proof => ({accepted: true, proof}), () => ({accepted: true}), () => ({accepted: true, proof: '00'.repeat(32)}),
      (_, x) => ({accepted: true, proof: mac(Buffer.alloc(32), 'moenet-login/2 coordinator', x)}),
      (_, x) => ({accepted: true, proof: mac(hex(m.secret), 'moenet-enrol/2 coordinator', x)})]) {
      const r = await impostor({}, answer);
      assert.equal(r.code + ' ' + r.shaken, '1 1');
      assert.match(r.log, /wrong proof|invalid answer/);
    }
  },

  async 'revoking ends a session, and its engine finishes the batch'() {
    const e = engine('drain'), s = await serve(folder('server')), worker = folder('worker');
    const id = await enrol(s, worker), w = work(worker, e);
    await ready(s, id);
    const l = await link(s, id, e);
    await until(() => e.events().length, 'engine start');
    await s.tell('revoke', id);
    assert.equal((await l.done).code, 1, 'a cut session must not look complete');
    const stopped = await w.done;
    assert.equal(stopped.code, 1);
    assert.match(stopped.log, /revoked this worker/);
    assert.deepEqual(e.events().slice(1), ['eof', 'drained']);
    gone(Number(e.events()[0].slice(4)));
    assert.deepEqual((await s.list()).workers, []);
    assert.deepEqual(Object.keys(json(own(s.state, 'workers', id + '.json'))), ['request']);
    await s.stop();
    // Also after a restart, and the same key can't ask again.
    const again = await serve(s.state, s.port);
    assert.match((await work(worker, e).done).log, /revoked this worker/);
    rmSync(own(worker, 'member.json'));
    await refused(joining(again, worker), /denied or expired/);
    await again.stop();
  },

  async 'lost programs never look like success'() {
    const e = engine('drain'), s = await serve(folder('server')), worker = folder('worker');
    const id = await enrol(s, worker);
    let w = work(worker, e);
    // The engine's side disappears.
    await ready(s, id);
    let l = await link(s, id, e);
    await until(() => e.events().length, 'engine start');
    l.kill('SIGKILL');
    await w.line('moenet_session,failed');
    assert.deepEqual(e.events().slice(1), ['eof', 'drained']);
    // The worker's program disappears.
    await ready(s, id);
    l = await link(s, id, e);
    await until(() => e.events().length === 4, 'second engine');
    w.kill('SIGKILL');
    assert.equal((await l.done).code, 1);
    await w.done;
    // It may start again at once. Its owner stops it in a session: the
    // engine still finishes.
    w = work(worker, e);
    await ready(s, id);
    const before = e.events().length;
    l = await link(s, id, e);
    await until(() => e.events().length > before, 'third engine');
    w.kill('SIGTERM');
    assert.equal((await l.done).code, 1);
    assert.equal((await w.done).code, 0);
    assert.deepEqual(e.events().slice(-2), ['eof', 'drained']);
    // An engine that crashes.
    const c = engine('crash');
    w = work(worker, c, '--once', 'yes');
    await ready(s, id);
    l = await link(s, id, c);
    l.p.stdin.write(payload);
    assert.equal((await l.done).code, 1);
    assert.equal((await w.done).code, 1);
    // A changed plan file isn't started.
    w = work(worker, e);
    await ready(s, id);
    writeFileSync(e.plan, '{"mode":"echo"}');
    await refused(await link(s, id, e), /missing or changed/);
    // An idle worker learns at once that it was revoked.
    await ready(s, id);
    await s.tell('revoke', id);
    assert.match((await w.done).log, /revoked this worker/);
    await s.stop();
  },

  async 'strangers get nothing and cost little'() {
    const e = engine('echo'), s = await serve(folder('server')), worker = folder('worker');
    const id = await enrol(s, worker), w = work(worker, e);
    await ready(s, id);
    const peak = () => Number(/VmHWM:\s+(\d+)/.exec(readFileSync('/proc/' + s.p.pid + '/status', 'utf8'))[1]);
    await echo(s, id, e);
    const before = peak();
    const raw = (data, from) => new Promise(r => {
      const c = connect({port: s.port, host, localAddress: from});
      c.on('data', () => {});
      c.on('error', () => {});
      c.on('close', r);
      if (data) c.write(data);
    });
    // Four quiet connections from one address, the fifth is closed at once.
    const t = performance.now(), quiet = [1, 2, 3, 4].map(() => raw(null, '127.0.0.9'));
    await delay(200);
    await raw(null, '127.0.0.9');
    assert.ok(performance.now() - t < 3000);
    await ready(s, id);
    await echo(s, id, e); // others are served meanwhile
    await Promise.all(quiet);
    const waited = performance.now() - t;
    assert.ok(waited > 9000 && waited < 14_000, 'slow login ended after ' + waited);
    for (let i = 0; i < 600; i++) {
      const n = i % 3 ? 60 : 20_000, data = randomBytes(n);
      if (i % 2) data.set([22, 3, 1, n - 5 >> 8, n - 5 & 255]);
      await raw(data, '127.0.1.' + (1 + i % 200));
    }
    // Inside TLS, without a certificate.
    for (const data of [Buffer.from([255, 255, 255, 255]), Buffer.from([0, 0, 48, 1]), Buffer.alloc(4), frame('{}'),
      frame({request: {}, signature: ''}), frame('['.repeat(8000)), randomBytes(500)])
      for (const alpn of ['moenet-enrol/2', 'moenet-tunnel/2']) {
        const t = await dial(s, alpn);
        t.send(data);
        await t.closed();
        assert.equal(t.got(), 0);
      }
    const list = await s.list();
    assert.ok(list.refusedConnections > 500);
    assert.deepEqual(list.pending, []);
    assert.ok(s.log.length < 120, 'strangers wrote ' + s.log.length + ' log lines');
    console.log('  peak memory ' + before + ' KiB before, ' + peak() + ' KiB after');
    assert.ok(peak() - before < 24_000);
    await ready(s, id);
    await echo(s, id, e);
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    const private_ = [member(worker).secret, ...['ca', 'coordinator'].map(k => readFileSync(own(s.state, 'authority', k + '.key'), 'utf8').split('\n')[1])];
    for (const x of private_) assert.ok(!(s.log.join() + w.log.join()).includes(x));
  },
};

try {
  for (const [name, test] of Object.entries(cases)) {
    if (!name.includes(process.env.ONLY ?? '')) continue;
    const t = performance.now();
    await test();
    console.log('Passed ' + name + ' (' + ((performance.now() - t) / 1000).toFixed(1) + ' s)');
  }
} finally {
  await Promise.all([...children].map(p => new Promise(r => { p.once('close', r); p.kill('SIGKILL'); })));
  rmSync(root, {recursive: true, force: true});
}
