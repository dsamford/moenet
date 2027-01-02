// The real program end to end, over loopback, with temporary keys and a
// stand-in for the GPU worker. A second worker, written here with OpenSSL's
// primitives, checks that the messages and proofs are what README.md says.
// node loopback.mjs MOENET-NET   (Node 24.8 or later)
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createCipheriv, createHash, createHmac, createPrivateKey, createPublicKey, generateKeyPairSync, randomBytes, sign, X509Certificate} from 'node:crypto';
import {copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {connect, createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {Duplex} from 'node:stream';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {connect as tlsConnect, createServer as tlsServer} from 'node:tls';

const exe = resolve(process.argv[2]), host = '127.0.0.1';
/** Workers may run another version: WORK=FILE. */
const workExe = resolve(process.env.WORK ?? exe);
const sha = b => createHash('sha256').update(b).digest('hex');
const json = f => JSON.parse(readFileSync(f, 'utf8'));
const root = mkdtempSync(join(tmpdir(), 'moenet-net-'));
const children = new Set(), running = new Map();
let count = 0;
/** What the stand-in of the engine noted, in all cases so far. */
const events = () => existsSync(join(root, 'events')) ? readFileSync(join(root, 'events'), 'utf8').trim().split('\n').map(JSON.parse) : [];
const folder = name => join(root, name + '-' + count++);
const own = (state, ...f) => join(state, 'enrolment-2', ...f);

function start(...args) {
  const p = spawn(args[0] === 'work' ? workExe : exe, args, {cwd: root});
  children.add(p);
  const log = [], out = [];
  running.set(p, {name: args[0], log});
  createInterface({input: p.stderr}).on('line', l => log.push(l));
  p.stdout.on('data', b => out.push(b));
  p.stdin.on('error', () => {});
  const done = new Promise(r => p.on('close', (code, signal) => {
    running.delete(p);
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
const tool = run;
async function serve(state, port = 0, enrol = '60') {
  port ||= await freePort();
  const s = start('serve', '--state', state, '--listen', host + ':' + port);
  await s.line('moenet_listening,');
  if (enrol) await run('enrol', '--state', state, '--minutes', enrol);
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
// Extensionless engine commands are CommonJS even if TMP is inside the repository.
writeFileSync(join(root, 'package.json'), JSON.stringify({type: 'commonjs'}));
copyFileSync(new URL('../../transport/tests/mock-worker.cjs', import.meta.url), join(root, 'mock.cjs'));
for (const command of ['prefill', 'probe', 'reach', 'version', 'serve']) copyFileSync(new URL('engine.cjs', import.meta.url), join(root, command));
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
  for (const end = performance.now() + ms; performance.now() < end; await delay(10)) if (await ok()) return;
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
  const end = setTimeout(() => l.p.stdin.end(), 15_000); // an accepted session then ends with code 0
  const r = await l.done;
  clearTimeout(end);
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
/** Who somebody is: the digest of the public key in the certificate. */
const identity = cert => sha(new X509Certificate(cert).publicKey.export({type: 'spki', format: 'der'}));
/** An open connection, or the reason why there is none. */
let dials = 0;
function dial(s, alpn, options = {}) {
  // Another address each time, because one address may shake hands twice a second.
  const localAddress = '127.1.' + (++dials >> 8) + '.' + (dials & 255);
  return new Promise((done, fail) => {
    const c = tlsConnect({host, port: s.port, servername: 'coordinator.moenet.test', ALPNProtocols: [alpn], minVersion: 'TLSv1.3',
      ecdhCurve: 'X25519MLKEM768', rejectUnauthorized: false, localAddress, ...options});
    let data = Buffer.alloc(0), ended = false, traffic;
    c.on('keylog', l => { const [name, , key] = l.toString().trim().split(' '); if (name === 'CLIENT_TRAFFIC_SECRET_0') traffic = hex(key); });
    c.on('data', b => { data = Buffer.concat([data, b]); });
    c.on('error', fail);
    c.on('close', () => { ended = true; fail(Error('closed')); });
    c.on('secureConnect', () => done({
      c, traffic: () => traffic, send: m => c.write(Buffer.isBuffer(m) ? m : frame(m)), got: () => data.length,
      pin: identity(c.getPeerCertificate(true).raw),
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
/** A socket of our own under `dial`, to send records that OpenSSL wouldn't. */
async function under(s, localAddress) {
  const sock = connect({port: s.port, host, localAddress}).on('error', () => {});
  await new Promise(r => sock.once('connect', r));
  const socket = new Duplex({read() {}, write(b, _, done) { sock.write(b, done); }, final(done) { done(); }});
  sock.on('data', b => socket.push(b)).on('close', () => socket.destroy());
  return {sock, socket};
}
/** TLS records without content: 31 key updates, then one empty piece of data,
 *  and so on. rustls accepts any number of them. */
function empty(secret, seq, count) {
  const expand = (label, n) => { // HKDF-Expand-Label, one block
    const l = Buffer.from('tls13 ' + label);
    return createHmac('sha384', secret).update(Buffer.concat([Buffer.from([0, n, l.length]), l, Buffer.from([0, 1])])).digest().subarray(0, n);
  };
  const out = [];
  for (let i = 0; i < count; i++) {
    const update = i % 32 !== 31, body = Buffer.from(update ? [24, 0, 0, 1, 0, 22] : [23]), iv = Buffer.from(expand('iv', 12));
    iv.writeUInt32BE((iv.readUInt32BE(8) ^ seq++) >>> 0, 8);
    const head = Buffer.from([23, 3, 3, 0, body.length + 16]), c = createCipheriv('aes-256-gcm', expand('key', 32), iv).setAAD(head);
    out.push(head, c.update(body), c.final(), c.getAuthTag());
    if (update) { secret = expand('traffic upd', 48); seq = 0; }
  }
  return Buffer.concat(out);
}
const mac = (key, text, exported) => createHmac('sha256', key).update(text).update(exported).digest('hex');
/** A stranger's valid request with a new key, sent on the connection t. */
function ask(s, t) {
  const {privateKey, publicKey} = generateKeyPairSync('ml-dsa-65'), spki = publicKey.export({type: 'spki', format: 'der'});
  const request = {version: 2, suite: SUITE, public_key: spki.toString('base64'), name: 'x', devices: ['gpu0']};
  const text = Buffer.concat([t.secret('EXPORTER-moenet-enrol-request/2', hex(s.pin), Buffer.alloc(32)), hex(sha(JSON.stringify(request)))]);
  t.send({request, signature: sign(null, text, {key: privateKey, context: Buffer.from('moenet-enrol/2')}).toString('base64')});
  return sha(spki).slice(0, 32);
}
/** Everything that a member has, from the files of a real worker. */
const member = state => {
  const m = json(own(state, 'member.json'));
  return {...m, key: readFileSync(own(state, 'worker.key'), 'utf8'), digest: hex(identity(m.certificate))};
};
const loginOptions = m => ({ca: m.ca, key: m.key, cert: m.certificate, rejectUnauthorized: true});
const loginProof = (t, m, who = 'worker', secret = m.secret) =>
  mac(hex(secret), 'moenet-login/2 ' + who, t.secret('EXPORTER-moenet-login/2', hex(t.pin), m.digest));

/** How many Flash engines have started so far, in all cases. */
const flashStarts = () => existsSync(join(root, 'flash-events')) ? readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').map(JSON.parse).filter(e => e.start).length : 0;

/** Made-up Flash files: three shards, and `layer(...blocks)` with one number in each block. */
function flashFiles() {
  const file = (name, data) => { const f = join(root, name); writeFileSync(f, data); return {file: f, sha256: sha(data)}; };
  const shards = [1, 2, 3].map(i => file('shard-' + i, 'synthetic Flash ' + i));
  const target = createHash('sha256').update(Buffer.concat(shards.map(f => Buffer.from(f.sha256, 'hex')))).digest('hex');
  // The smallest files with one number in each block.
  const u32 = n => Buffer.from(Uint32Array.of(n).buffer), u64 = n => Buffer.concat([u32(n), u32(0)]);
  const layer = (...blocks) => {
    const tensors = blocks.map((b, i) => { const n = Buffer.from('blk.' + b + '.w'); return Buffer.concat([u64(n.length), n, u32(1), u64(1), u32(0), u64(32 * i)]); });
    const header = Buffer.concat([Buffer.from('GGUF'), u32(3), u64(blocks.length), u64(0), ...tensors]);
    return file('layer-' + blocks[0], Buffer.concat([header, Buffer.alloc(-header.length & 31), Buffer.alloc(32 * blocks.length)]));
  };
  return {file, shards, target, layer};
}

const cases = {
  async 'enrolment, two sessions, refusals and a restart'() {
    const e = engine('echo'), state = folder('server'), worker = folder('worker');
    let s = await serve(state);
    await refused(joining({...s, pin: '0'.repeat(64)}, folder('wrong-pin')), /identity that you pinned/);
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

    await refused(await link(s, id, e, {timeout_ms: 1000}), /isn't connected/);
    const w = work(worker, e);
    await ready(s, id);
    await refused(await link(s, id, e, {plan_sha256: '1'.repeat(64)}), /hasn't chosen this plan/);
    await refused(await link(s, id, e, {peer_sha256: '1'.repeat(64)}), /another identity/);
    await refused(await link(s, id, e, {worker: '1'.repeat(32)}), /unknown worker/);
    await refused(await link(s, id, e, {state: folder('none')}), /no running coordinator/);
    assert.deepEqual(e.events(), []); // nothing started before admission
    const busy = await link(s, id, e);
    await ready(s, id, 'running');
    await refused(await link(s, id, e, {timeout_ms: 1000}), /already runs a session/);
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
    // That answer can't be proven, so the worker keeps its files and tries on.
    const lost = work(worker, e);
    await lost.line("moenet_offline,the coordinator doesn't know this worker");
    lost.kill('SIGTERM');
    assert.equal((await lost.done).code, 0);
    assert.ok(existsSync(own(worker, 'member.json')));
    assert.equal(await enrol(s, worker, 'gpu-1', cards), id);
    assert.equal(readdirSync(own(worker)).filter(f => /^member\..*\.old$/.test(f)).length, 1);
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
      const digest = hex(identity(granted.certificate));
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
    const outsider = await dial(s, 'moenet-tunnel/3', loginOptions(t.m));
    outsider.send({proof: loginProof(outsider, t.m), purpose: 'work'});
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
    const open = () => dial(s, 'moenet-tunnel/3', loginOptions(m));
    const earlier = await open(), recorded = loginProof(earlier, m);
    for (const proof of [t => loginProof(t, m, 'worker', '00'.repeat(32)), t => loginProof(t, m, 'coordinator'), () => recorded,
      t => mac(hex(m.secret), 'moenet-enrol/2 worker', t.secret('EXPORTER-moenet-login/2', hex(s.pin), m.digest)),
      t => mac(hex(m.secret), 'moenet-login/2 worker', t.secret('EXPORTER-moenet-enrol-secret/2', hex(s.pin), m.digest))]) {
      const t = await open();
      t.send({proof: proof(t), purpose: 'work'});
      assert.deepEqual(await t.next(), {accepted: false, reason: 'proof'});
      assert.equal(await t.next(), null);
    }
    // The same proof for notes. Another module, and no proof.
    const part = {first: 3, end: 4, product: 'x', tested: {verdict: 'passed', kernels: 'matrix'}, kernels: 'matrix', attention: null, started_s: 1, ended_s: 2, reason: 'done', links: 1, sent_bytes: 1,
      received_bytes: 1, load_us: null, device_bytes: null, peak_bytes: null, frames: null, rows: null, gpu_us: null};
    const reports = {
      'a path': {part: {session: '0'.repeat(32), part: {...part, file: '/etc/passwd'}}},
      'a line in a name': {part: {session: '0'.repeat(32), part: {...part, product: 'x\nmoenet_approved,1'}}},
      'a large number': {part: {session: '0'.repeat(32), part: {...part, sent_bytes: 2 ** 53}}},
      'a report': {report: {sha256: '0'.repeat(64), report: {}}},
    };
    for (const bad of ['proof', 'module', 'length', ...Object.keys(reports)]) {
      const t = await open();
      t.send({proof: bad === 'proof' ? '00'.repeat(32) : loginProof(t, m), purpose: 'notes'});
      const welcome = await t.next();
      assert.equal(welcome.accepted, bad !== 'proof', bad);
      if (bad === 'module') t.send({module: 'nothing', body: null});
      if (reports[bad]) t.send({module: 'report', body: reports[bad]});
      if (bad === 'length') t.c.write(Buffer.from([0, 1, 0, 1]));
      await t.closed();
    }
    earlier.send({proof: recorded, purpose: 'work'});
    assert.deepEqual(await earlier.next(), {accepted: true, proof: loginProof(earlier, m, 'coordinator')});
    // One connection for each worker.
    const twice = await open();
    const connected = loginProof(twice, m, 'connected');
    twice.send({proof: loginProof(twice, m), purpose: 'work'});
    assert.deepEqual(await twice.next(), {accepted: false, proof: connected, reason: 'connected'});
    await s.tell('revoke', id);
    await earlier.closed();
    const late = await open();
    const revoked = loginProof(late, m, 'revoked', mac(hex(m.secret), 'moenet-farewell/2', ''));
    late.send({proof: loginProof(late, m), purpose: 'work'});
    assert.deepEqual(await late.next(), {accepted: false, proof: revoked, reason: 'revoked'});
    assert.ok(!readFileSync(own(s.state, 'workers', id + '.json'), 'utf8').includes(m.secret));
    await s.stop();
    for (const secret of [m.secret, json(own(s.state, 'workers', id + '.json')).request.public_key]) assert.ok(!s.log.join().includes(secret));
  },

  async 'a revocation in the older program also ends connections for notes'() {
    let s = await serve(folder('server'));
    const workers = [folder('worker'), folder('worker')], ids = [], codes = [], records = [];
    for (const w of workers) ids.push(await enrol(s, w));
    await s.stop();
    for (const id of ids) {
      // As if it had moved here from the older program.
      const key = generateKeyPairSync('ec', {namedCurve: 'P-256'}).publicKey.export({type: 'spki', format: 'der'});
      const text = sha(key), file = own(s.state, 'workers', id + '.json');
      codes.push(text.slice(0, 16));
      records.push({request: {publicKey: key.toString('base64'), hostname: 'older', linuxDevices: []}, revoked: true});
      writeFileSync(file, JSON.stringify({...json(file), upgraded: {from: 'P-256', code: codes.at(-1), key: text, on: '2027-01-01'}}));
    }
    const revoke = i => {
      mkdirSync(join(s.state, 'workers'), {recursive: true, mode: 0o700});
      writeFileSync(join(s.state, 'workers', codes[i] + '.json'), JSON.stringify(records[i]), {mode: 0o600});
    };
    s = await serve(s.state);
    const open = async i => {
      const m = member(workers[i]), t = await dial(s, 'moenet-tunnel/3', loginOptions(m));
      t.send({proof: loginProof(t, m), purpose: 'notes'});
      return {...t, welcome: await t.next()};
    };
    const quiet = await open(0);
    assert.equal(quiet.welcome.accepted, true);
    revoke(1);
    assert.deepEqual((await open(1)).welcome, {accepted: false, reason: 'unknown'});
    assert.match(s.log.join('\n'), new RegExp('moenet_revoked,' + codes[1] + ' in the older enrolment'));
    // This one only listens. The coordinator looks once a minute.
    revoke(0);
    const beat = setInterval(() => quiet.c.write(Buffer.alloc(4)), 5000);
    await s.line('moenet_revoked,' + codes[0] + ' in the older enrolment', 70_000);
    await quiet.closed();
    clearInterval(beat);
    assert.deepEqual((await s.list()).workers, []);
    await s.stop();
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
      for (const alpn of ['moenet-enrol/2', 'moenet-tunnel/3'])
        await assert.rejects(dial(s, alpn, {...loginOptions(m), ...change}), JSON.stringify(change));
    await assert.rejects(dial(s, 'moenet-enroll/1', loginOptions(m)));
    // A client that guesses X25519 first is asked for the hybrid.
    (await dial(s, 'moenet-tunnel/3', {...loginOptions(m), ecdhCurve: 'X25519:X25519MLKEM768'})).c.destroy();
    await s.stop();
    // This worker and a coordinator with the right certificate, but older algorithms.
    const identity_ = {key: readFileSync(own(s.state, 'authority/coordinator.key')), cert: readFileSync(own(s.state, 'authority/coordinator.crt')),
      ca: m.ca, requestCert: true, ALPNProtocols: ['moenet-tunnel/3']};
    const impostor = async (change, answer) => {
      let shaken = 0;
      const fake = tlsServer({minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768', ...identity_, ...change}, c => {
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
    // The same for a refusal. None of them ends the worker or costs it a file.
    const e = engine('echo'), before = readFileSync(own(worker, 'member.json'), 'utf8');
    for (const answer of [{accepted: false, reason: 'revoked'}, {accepted: false, reason: 'revoked', proof: '00'.repeat(32)}, {accepted: false, reason: 'unknown'}]) {
      const fake = tlsServer({minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768', ...identity_}, c => { c.on('error', () => {}); c.once('data', () => c.end(frame(answer))); });
      fake.on('tlsClientError', () => {});
      await new Promise(r => fake.listen(s.port, host, r));
      const w = work(worker, e);
      await until(() => w.log.filter(l => l.startsWith('moenet_offline,')).length >= 2, 'second try');
      w.kill('SIGTERM');
      assert.equal((await w.done).code, 0);
      await new Promise(r => fake.close(r));
    }
    assert.equal(readFileSync(own(worker, 'member.json'), 'utf8'), before);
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
    assert.deepEqual(Object.keys(json(own(s.state, 'workers', id + '.json'))), ['request', 'farewell']);
    await s.stop();
    // Also after a restart, and the same key can't ask again.
    const again = await serve(s.state, s.port);
    assert.match((await work(worker, e).done).log, /revoked this worker/);
    await run('enrol', '--state', s.state);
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
    await s.line('moenet_ended,' + id + ',Failed');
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
    // The other side learns that this was a decision.
    await s.line('moenet_ended,' + id + ',Stopped');
    assert.match(await s.tell('why', id), /owner stopped it/);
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
    const original = readFileSync(e.plan);
    writeFileSync(e.plan, '{"mode":"echo"}');
    await refused(await link(s, id, e), /missing or changed/);
    // A link waits for a lost worker, but not without its engine.
    w.kill('SIGTERM');
    await w.done;
    writeFileSync(e.plan, original);
    const starts = e.events().length;
    l = await link(s, id, e, {timeout_ms: 60_000});
    await delay(500);
    assert.equal(l.p.exitCode, null);
    l.p.stdin.end();
    await refused(l, /the engine has ended/);
    w = work(worker, e);
    // An idle worker learns at once that it was revoked.
    await ready(s, id);
    assert.equal(e.events().length, starts);
    await s.tell('revoke', id);
    assert.match((await w.done).log, /revoked this worker/);
    await s.stop();
  },

  async 'Flash with two assigned workers and a border-only coordinator'() {
    const s = await serve(folder('flash-server')), open = new Set();
    // The first worker's line to the coordinator can break.
    const proxy = createServer({allowHalfOpen: true}, c => {
      const d = connect({host, port: s.port, allowHalfOpen: true});
      for (const [x, y] of [[c, d], [d, c]]) {
        open.add(x);
        x.on('error', () => y.destroy()).on('close', () => open.delete(x));
        x.pipe(y);
      }
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    const cut = () => { for (const c of [...open]) c.resetAndDestroy(); };
    const shards = [1, 2, 3].map(i => {
      const file = folder('shard'), bytes = 'synthetic Flash ' + i;
      writeFileSync(file, bytes);
      return {file, sha256: sha(bytes)};
    });
    const cards = ['cuda', 'hip', 'cuda'].map((backend, index) => ({
      backend, product: 'Test card', pci: '0000:0' + index + ':00.0', free: 40 * 2 ** 30, attention: ['exact']
    }));
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards}));
    const device = (index, budget_mib) => {
      const {backend, product, pci} = cards[index];
      return {backend, product, pci, index, budget_mib};
    };
    const engine = {file: process.execPath, sha256: exeSha};
    const required = [], workers = [];
    for (const i of [0, 1]) {
      const state = folder('flash-worker'), file = folder('offer') + '.json';
      required.push(await enrol(i ? s : {...s, port: proxy.address().port}, state, 'gpu-' + i));
      // Each card fits exactly 18 routed units in the synthetic engine.
      writeFileSync(file, JSON.stringify({engine, family: 'flash', model: shards, device: device(i, 31624),
        capacity: 65536, available_mib: 8192, expert_slots: 64, tile_rows: 64, skip_selftest: true}));
      workers.push(work(state, {args: ['--offer', file]}));
    }
    for (const [i,id] of required.entries()) {
      await until(async () => {
        if (workers[i].p.exitCode !== null) throw Error('early worker exit: ' + workers[i].log.at(-1));
        return (await s.list()).workers.find(w => w.id === id)?.status === 'ready';
      }, 'Flash worker not ready');
    }
    const file = folder('flash-session') + '.json';
    writeFileSync(file, JSON.stringify({engine, required, network: 'wan', skip_selftest: true, timeout_ms: 30000,
      layer_ms: {prompt: 0.8, answer: 0.6},
      serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true,
        stages: [{first: 0, end: 52, device: device(2, 7024)}]}}}));
    const session = start('session', '--state', s.state, '--plan', file);
    await session.line('answered,3', 60000);
    const events = () => readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').map(JSON.parse);
    const starts = events().filter(e => e.start?.family === 'flash').map(e => e.start);
    assert.deepEqual(starts.map(a => [a.stage.first, a.stage.end]).sort((a, b) => a[0] - b[0]), [[3,27],[27,50]]);
    for (const a of starts) {
      assert.deepEqual(a.shards, shards);
      assert.equal(a.stage.expert_slots, 64);
      assert.equal(a.link_format, 'int8');
      assert.equal(a.network, 'wan');
    }
    // Lost between two answers, then in the middle of one: the same engine goes on.
    const log = text => session.log.filter(l => l.startsWith(text)).length, count = text => workers[0].log.filter(l => l.startsWith(text)).length;
    for (const n of [1, 2]) {
      cut();
      await until(() => count('moenet_kept') === n, 'the engine goes on\n' + workers[0].log.slice(-20).join('\n'), 60000);
      if (n === 1) await until(() => log('remote_back,') > 0, 'the worker is back');
    }
    const before = log('answered,3');
    await until(() => log('answered,3') > before, 'an answer after the loss', 60000);
    // If the other worker isn't back yet, the coordinator ends this link in
    // order, and the engine with it. So there can be more than one start.
    assert.deepEqual([count('moenet_held'), count('moenet_kept'), count('moenet_released')], [2, 2, 0]);
    session.kill('SIGTERM');
    assert.equal((await session.done).code, 0);
    await until(() => events().at(-1).end && events().filter(e => e.end?.tiles === 4).length >= 2, 'an orderly end');
    for (const w of workers) { w.kill('SIGTERM'); await w.done; }
    proxy.close();
    await s.stop();
  },

  async 'a worker with the files of the last Flash layers only'() {
    const s = await serve(folder('server')), GiB = 2 ** 30;
    const {file, shards, target, layer} = flashFiles();
    const last = [layer(49), layer(45), layer(48), layer(46, 47)];
    const cards = [0, 1, 2, 3].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 80 * GiB, attention: ['exact']}));
    // Loading takes longer than `timeout_ms` of the session.
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards, load_ms: 9000}));
    const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
    const engine = {file: process.execPath, sha256: exeSha};
    const offer = change => {
      const f = folder('offer') + '.json';
      writeFileSync(f, JSON.stringify({engine, family: 'flash', capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true, ...change}));
      return {args: ['--offer', f]};
    };
    const states = [folder('worker'), folder('worker')], required = [];
    for (const [i, w] of states.entries()) required.push(await enrol(s, w, 'gpu-' + i));
    const some = {layer_files: true, target_sha256: target};
    for (const [bad, why] of [
      [{...some, model: [last[1], last[2]]}, /without a gap/],
      [{...some, model: [last[0], shards[0]]}, /GGUF/],
      [{layer_files: true, model: last}, /needs `target_sha256`/],
      [{...some, family: 'nano', model: last}, /needs the family flash/],
      [{...some, model: [last[0], {...last[2], sha256: '1'.repeat(64)}]}, /layer-48 is missing, or its digest isn't the one/],
    ]) {
      const r = await work(states[0], offer({device: device(0, 2), ...bad})).done;
      assert.ok(r.code && why.test(r.log), r.log);
    }
    const whole = work(states[1], offer({model: shards, device: device(2, 34)}));
    for (const [model, device0, parts] of [
      [last.slice(0, 1).concat(last[2]), device(0, 2), [[48, 50]]],
      [last, [device(0, 2), device(1, 2)], [[45, 48], [48, 50]]],
    ]) {
      const from = existsSync(join(root, 'flash-events')) ? readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').length : 0;
      const worker = work(states[0], offer({...some, model, device: device0}));
      for (const id of required) await ready(s, id);
      const f = folder('session') + '.json';
      writeFileSync(f, JSON.stringify({engine, required, network: 'wan', skip_selftest: true, timeout_ms: 4_000, layer_ms: {prompt: 0.8, answer: 0.6},
        serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(3, 5)}]}}}));
      const session = start('session', '--state', s.state, '--plan', f);
      await session.line('answered,3', 60_000);
      const starts = readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').slice(from).map(JSON.parse).map(e => e.start).filter(Boolean);
      const mine = starts.filter(a => a.layer_files), other = starts.filter(a => !a.layer_files);
      assert.deepEqual([mine.length, other.length], [1, 1]);
      assert.deepEqual([mine[0].stage, ...mine[0].more].map(p => [p.first, p.end]), parts);
      assert.deepEqual(mine[0].shards, [...model].sort((a, b) => a.file.slice(-2) - b.file.slice(-2)));
      assert.equal(mine[0].target_sha256, target);
      assert.equal(other[0].stage.end, parts[0][0]);
      session.kill('SIGTERM');
      assert.equal((await session.done).code, 0);
      worker.kill('SIGTERM');
      await worker.done;
    }
    whole.kill('SIGTERM');
    await whole.done;
    await s.stop();
  },

  async 'a lost Flash worker is replaced by one with its blocks, or they are named'() {
    const s = await serve(folder('server')), GiB = 2 ** 30, {shards, target, layer} = flashFiles();
    const FLASH = [3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49,50];
    const files = (from, to) => FLASH.slice(0, -1).map((b, l) => layer(...Array(FLASH[l + 1] - b).keys().map(i => b + i))).slice(from, to);
    const cards = [0, 1, 2, 3].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 80 * GiB, attention: ['exact']}));
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards}));
    const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
    const engine = {file: process.execPath, sha256: exeSha}, some = {layer_files: true, target_sha256: target};
    const states = [folder('worker'), folder('worker'), folder('worker')], ids = [];
    for (const [i, w] of states.entries()) ids.push(await enrol(s, w, 'gpu-' + i));
    const begin = async (i, ms, change) => {
      const f = folder('offer') + '.json';
      writeFileSync(f, JSON.stringify({engine, family: 'flash', capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true, layer_ms: {prompt: ms, answer: ms}, ...change}));
      const w = work(states[i], {args: ['--offer', f]});
      await ready(s, ids[i]);
      return w;
    };
    // The fast one only has the files of the last four layers.
    const late = {...some, model: files(32, 36), device: device(1, 4)};
    let whole = await begin(0, 5, {model: shards, device: device(0, 35)}), last = await begin(1, 0.1, late);
    const f = folder('session') + '.json';
    writeFileSync(f, JSON.stringify({engine, required: [], network: 'lan', skip_selftest: true, timeout_ms: 30_000, layer_ms: {prompt: 0.8, answer: 0.6},
      serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(3, 5)}]}}}));
    const session = start('session', '--state', s.state, '--plan', f);
    const before = flashStarts();
    const events = () => readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').map(JSON.parse).map(e => e.start).filter(Boolean).slice(before);
    const range = a => [a.stage.first, a.stage.end], answers = () => session.log.filter(l => l.startsWith('answered,3')).length;
    const answered = async why => { const n = answers(); await until(() => answers() > n, why, 120_000).catch(e => { throw Error([e.message, ...session.log.slice(-30), ...last.log.slice(-10), ...whole.log.slice(-10)].join('\n')); }); };
    await answered('the first chain');
    assert.deepEqual(events().map(range).sort((a, b) => a[0] - b[0]), [[4, 45], [45, 50]]);
    // Its controller is gone at once. The other worker has these blocks, but never loaded them.
    last.p.kill('SIGKILL');
    await until(() => events().length > 2, 'another chain\n' + session.log.slice(-20).join('\n'), 120_000);
    assert.deepEqual(range(events().at(-1)), [4, 50]);
    await answered('an answer without the lost worker');
    // Now the one with the early blocks goes, and the other one can't take them.
    last = await begin(1, 0.1, late);
    const from = session.log.length;
    whole.p.kill('SIGKILL');
    await until(() => session.log.slice(from).some(l => /^moenet_waiting,worker [0-9a-f]{32} is away, and without it nobody here can take the blocks 4-44\. /.test(l)), 'the missing blocks\n' + session.log.slice(-20).join('\n'), 120_000);
    assert.equal(session.p.exitCode, null);
    // A third one brings exactly these.
    const n = events().length, early = await begin(2, 1, {...some, model: files(1, 32), device: device(2, 35)});
    await until(() => events().length >= n + 2, 'a chain with the new worker\n' + session.log.slice(-20).join('\n'), 120_000);
    assert.deepEqual(events().slice(-2).map(range).sort((a, b) => a[0] - b[0]), [[4, 45], [45, 50]]);
    await answered('an answer with the new worker');
    session.kill('SIGTERM');
    assert.equal((await session.done).code, 0);
    for (const w of [last, early]) { w.kill('SIGTERM'); await w.done; }
    await s.stop();
  },

  async 'nothing loads while another program fills a card of the coordinator'() {
    const s = await serve(folder('server')), GiB = 2 ** 30, {shards} = flashFiles();
    const cards = [0, 1].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 80 * GiB, attention: ['exact']}));
    const free = gib => { cards[1].free = gib * GiB; writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards})); };
    const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
    const engine = {file: process.execPath, sha256: exeSha}, state = folder('worker'), offer = folder('offer') + '.json', f = folder('session') + '.json';
    const id = await enrol(s, state), before = flashStarts();
    free(11);
    writeFileSync(offer, JSON.stringify({engine, family: 'flash', model: shards, device: device(0, 35), capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true}));
    const w = work(state, {args: ['--offer', offer]});
    await ready(s, id);
    writeFileSync(f, JSON.stringify({engine, required: [], network: 'wan', skip_selftest: true, timeout_ms: 30_000, layer_ms: {prompt: 0.8, answer: 0.6},
      serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(1, 5)}]}}}));
    const session = start('session', '--state', s.state, '--plan', f);
    await session.line("moenet_waiting,this machine's Test card (hip 1) has room for 9216 MiB now, and its `budget_mib` is 9524. ");
    await delay(12_000);
    assert.equal(flashStarts(), before);
    assert.equal(session.log.filter(l => /^moenet_(waiting|session)/.test(l)).length, 1, session.log.join('\n'));
    free(12);
    await session.line('answered,3', 60_000);
    assert.equal(flashStarts(), before + 1);
    session.kill('SIGTERM');
    assert.equal((await session.done).code, 0);
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
  },

  async 'loading may take longer than 25 s, but silence meanwhile may not'() {
    const s = await serve(folder('server')), GiB = 2 ** 30, {shards} = flashFiles(), all = [];
    const proxy = createServer({allowHalfOpen: true}, c => {
      const d = connect({host, port: s.port, allowHalfOpen: true}), pair = {dead: false, c, d};
      all.push(pair);
      for (const [x, y] of [[c, d], [d, c]]) {
        x.on('data', b => { if (!pair.dead) y.write(b); });
        x.on('end', () => { if (!pair.dead) y.end(); });
        x.on('error', () => { if (!pair.dead) y.destroy(); });
      }
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    const cards = [0, 1].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 80 * GiB, attention: ['exact']}));
    const loads = load_ms => writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards, load_ms}));
    const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
    const engine = {file: process.execPath, sha256: exeSha}, state = folder('worker'), offer = folder('offer') + '.json', f = folder('session') + '.json';
    const id = await enrol({...s, port: proxy.address().port}, state);
    loads(35_000);
    writeFileSync(offer, JSON.stringify({engine, family: 'flash', model: shards, device: device(0, 35), capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true}));
    const w = work(state, {args: ['--offer', offer]});
    await ready(s, id);
    writeFileSync(f, JSON.stringify({engine, required: [id], network: 'wan', skip_selftest: true, timeout_ms: 30_000, layer_ms: {prompt: 0.8, answer: 0.6},
      serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(1, 5)}]}}}));
    const before = flashStarts(), events = () => flashStarts() - before;
    const run = () => start('session', '--state', s.state, '--plan', f);
    let session = run();
    await session.line('answered,3', 90_000);
    assert.equal(events(), 1);
    assert.ok(!session.log.some(l => /^(remote_lost|moenet_session,failed)/.test(l)), session.log.join('\n'));
    session.kill('SIGTERM');
    assert.equal((await session.done).code, 0);
    await ready(s, id);
    session = run();
    await until(() => events() === 2, 'the second start', 60_000);
    await delay(8000);
    const began = Date.now();
    all.forEach(p => { p.dead = true; });
    await session.line('moenet_session,failed,', 90_000);
    const seconds = (Date.now() - began) / 1000;
    console.log(`  noticed while loading after ${seconds.toFixed(1)} s`);
    assert.ok(seconds > 19 && seconds < 33, [seconds + ' s', ...session.log.slice(-20), ...w.log.slice(-20)].join('\n'));
    // It connects again, and the next start succeeds.
    loads(0);
    await session.line('answered,3', 180_000);
    session.kill('SIGTERM');
    assert.equal((await session.done).code, 0);
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    for (const p of all) { p.c.destroy(); p.d.destroy(); }
    await new Promise(r => proxy.close(r));
  },

  async 'a live plan for two workers, refusals, a lost range and an orderly end'() {
    const s = await serve(folder('server')), GiB = 2 ** 30;
    const model = join(root, 'model.gguf');
    // The smallest file with an output matrix of 8 bits. Its digest is made up.
    const u32 = n => Buffer.from(Uint32Array.of(n).buffer), u64 = n => Buffer.concat([u32(n), u32(0)]), name = Buffer.from('output.weight');
    const header = Buffer.concat([Buffer.from('GGUF'), u32(3), u64(1), u64(0), u64(name.length), name, u32(1), u64(32), u32(8), u64(0)]);
    writeFileSync(model, Buffer.concat([header, Buffer.alloc(-header.length & 31), Buffer.alloc(34)]));
    const target = sha('the model');
    const cards = {session: 2, cards: [0, 1, 2].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 32 * GiB}))};
    const set = () => writeFileSync(join(root, 'cards.json'), JSON.stringify(cards));
    set();
    const allow = (index, change = {}) => {
      const file = folder('offer') + '.json';
      writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
        device: {backend: 'hip', index, product: 'Test card', pci: cards.cards[index].pci, budget_mib: 24_000, paths: ['auto', 'direct']},
        capacity: 65536, available_mib: 4096, skip_selftest: true, ...change}));
      return ['--offer', file];
    };
    const states = [folder('worker'), folder('worker'), folder('worker')], ids = [];
    for (const [i, w] of states.entries()) ids.push(await enrol(s, w, 'gpu-' + i));
    // One link is local and the other one isn't, so their formats differ.
    await start('links', '--state', states[0], '--local', 'all').done;
    await start('links', '--state', states[1], '--internet', 'all').done;
    // Without the owner's word, a card that can't be tested isn't used.
    const untested = work(states[2], {args: allow(2, {skip_selftest: false})});
    const failed = await untested.done;
    assert.ok(failed.code && /this card failed its self-test/.test(failed.log), failed.log);
    const running = states.slice(0, 2).map((w, i) => work(w, {args: allow(i)}));
    // The third one has another model.
    running.push(work(states[2], {args: allow(2, {model: {file: model, sha256: '1'.repeat(64)}})}));
    for (const id of ids) await ready(s, id);

    const plan = ({device = {}, pipeline, ...change} = {}) => {
      const file = folder('session') + '.json';
      writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha},
        layer_ms: {prompt: 0.8, answer: 0.6}, network: 'wan', timeout_ms: 15_000, skip_selftest: true, required: ids.slice(0, 2),
        serve: {plan: {family: 'nano', tile: 16, capacity: 32768, tokens: [], logits: true, shards: [{file: model, sha256: target}],
          stages: [{first: 0, end: 40, device: {budget_mib: 22_000, ...device}}]}, listen: '127.0.0.1:1', pipeline}, ...change}));
      return start('session', '--state', s.state, '--plan', file);
    };
    // The same bytes everywhere, and nothing private in them.
    const report = async (one, ...sites) => {
      const session = await one.line('moenet_reported,', 15_000);
      const file = state => own(state, 'reports', 'report-' + session + '.json');
      for (const w of sites) await until(() => existsSync(file(w)), 'no report for a worker');
      const text = readFileSync(file(s.state), 'utf8');
      for (const w of sites) assert.equal(readFileSync(file(w), 'utf8'), text);
      for (const secret of [...ids, ...cards.cards.map(c => c.pci), host, root, 'gpu-', target]) assert.ok(!text.includes(secret), secret);
      const all = JSON.parse(text);
      for (const site of [all.coordinator, ...all.workers.map(w => w.part).filter(Boolean)]) {
        assert.deepEqual(site.tested, {verdict: 'skipped', kernels: null});
        assert.equal(site.kernels, 'matrix');
        assert.equal(site.attention, 'exact');
      }
      return all;
    };
    let run = plan();
    await run.line('moenet_serving,127.0.0.1:1');
    await run.line('answered,3');
    assert.match(run.log.join('\n'), new RegExp('moenet_skipped,' + ids[2] + ',another model'));
    const ranges = run.log.filter(l => l.startsWith('moenet_range,')).map(l => l.split(',').slice(1));
    assert.equal(ranges.length, 2);
    assert.equal(ranges[0][2], ranges[1][1]);
    assert.equal(ranges[1][2], '38');
    for (const {start: a} of events()) {
      assert.equal(a.capacity, 32768);
      assert.equal(a.residual_only, true); // no DFlash2 drafter
      assert.equal(a.network, 'wan'); // 8-bit values, because this is an internet plan
      assert.equal(a.stage.device.budget_mib, 24_000);
      assert.deepEqual(a.shards, [{file: model, sha256: target}]);
    }
    // Nothing that one owner set reaches another: no paths, no addresses.
    assert.match(run.log.join('\n'), /moenet_format,int8$/m);
    const list = JSON.stringify(await s.list());
    for (const secret of [model, cards.cards[0].pci]) assert.ok(!list.includes(secret) && !run.log.join().includes(secret));
    run.kill('SIGTERM');
    let r = await run.done;
    assert.equal(r.code, 0, r.log);
    await until(() => events().filter(e => e.end).length === 2, 'orderly end');
    // Each worker learned its speed from that, for this way to use the card.
    for (const [i, w] of running.slice(0, 2).entries()) {
      assert.ok(w.log.includes('moenet_speed,Test card,unknown,a coordinator counts with its own number'));
      assert.match(await w.line('moenet_speed,Test card,0.800'), /0\.600 ms per layer for a short batch,from finished requests(,\w+ attention)?$/);
      const kept = () => existsSync(own(states[i], 'speeds')) ? readdirSync(own(states[i], 'speeds')).map(f => json(own(states[i], 'speeds', f))) : [];
      await until(() => kept()[0]?.answer.sure, 'nothing kept');
      const [{key, measured}] = kept(), {product, backend, family, placement, pci} = key;
      assert.deepEqual([kept().length, measured, product, backend, family, placement, pci], [1, false, 'Test card', 'hip', 'nano', 'whole', cards.cards[i].pci]);
    }
    // 24 batches of three answers. Two chats: tiles of 512 and 16 rows each, then three short answers.
    const frames = 24 + 2 * 33 + 3, rows = 192 + 2 * 528 + 3 * 4;
    for (const {end} of events().filter(e => e.end)) {
      assert.deepEqual([end.batches, end.resets, end.tiles], [frames, 5, 4]);
      assert.deepEqual(end.controls, {1: 4, 2: 5, 3: 3, 4: 2, 5: 5, 6: 3, 7: 2});
    }
    let all = await report(run, states[0], states[1]);
    const totals = {answers: 3, failed: 0, prompt: 112, reused: 0, output: 24, prompt_ms: 30, output_ms: 60, rounds: 12, guesses: 24, accepted: 7};
    assert.deepEqual([all.coordinator.reason, all.coordinator.totals], ['stopped', totals]);
    for (const [i, {part}] of all.workers.entries()) {
      const r = all.coordinator.ranges[i];
      assert.deepEqual([part.first, part.end, part.reason, part.links, part.frames, part.rows, part.load_us], [r.first, r.end, 'done', 1, frames, rows, 5000]);
      assert.deepEqual([r.links, r.lost, r.stream.frames], [1, 0, frames]);
      // Everything of the stream, and a little more for its frames.
      const bytes = rows * 3 * (3072 + 384) + frames * 16;
      for (const n of [part.sent_bytes, part.received_bytes]) assert.ok(n > bytes && n < bytes + 5000, n + ' of ' + bytes);
    }
    for (const state of [s.state, states[0]]) assert.match(await tool('report', '--state', state), /^Session [0-9a-f]{32}: stopped[^]*Prompt 112 tokens[^]*Worker 2: /);
    // Only this site has the times of each answer.
    const times = state => readdirSync(join(state, 'enrolment-2/reports')).filter(f => f.startsWith('times-')).map(f => JSON.parse(readFileSync(join(state, 'enrolment-2/reports', f))));
    const [mine] = times(s.state);
    assert.deepEqual([mine.moenet_session, mine.answers.map(a => a.answer.prompt)], [all.coordinator.moenet_session ?? null, [64, 32, 16]]);
    assert.deepEqual(mine.answers[0].output, {card_us: 50, convert_us: 60, ran_us: null, waited_us: null});
    assert.deepEqual(mine.answers[0].links[0].prompt, {number: 3, middle_us: 46000, slow_us: 61000});
    assert.ok(!times(states[0]).length && !JSON.stringify(all).includes('card_us'));
    assert.match(await tool('report', '--state', s.state), /Times of the newest 3 of 3 answers[^]*blocks 18 to 37: 3 batches away for 46.0/);

    // The faster attention needs the yes of every machine, 32-bit values and
    // a Q8_0 file. Otherwise all of them use the usual one.
    const here = {backend: 'hip', index: 0};
    const kinds = async (expected, change = {}) => {
      for (const id of ids.slice(0, 2)) await ready(s, id);
      const before = events().filter(e => e.start).length;
      const run = plan({device: here, link_format: 'float32', ...change});
      await run.line('answered,3');
      assert.ok(run.log.some(l => l.startsWith('moenet_attention,' + expected)), run.log.filter(l => /attention/.test(l)).join());
      const kind = expected.split(',')[0], used = JSON.parse(readFileSync(join(own(s.state), 'session', 'serve.json'))).attention;
      run.kill('SIGTERM');
      assert.equal((await run.done).code, 0);
      // The two engines start at the same time.
      return [used, kind, events().filter(e => e.start).slice(before).map(e => e.start.attention).sort()];
    };
    // Engines that don't know the word never see it.
    assert.deepEqual(await kinds("exact,this machine's engine has no other"), [undefined, 'exact', [undefined, undefined]]);
    cards.cards[0].attention = ['exact', 'precise'];
    set();
    // This machine and the first worker have such a card here.
    for (const i of [0, 1]) { running[i].kill('SIGTERM'); await running[i].done; running[i] = work(states[i], {args: allow(i)}); }
    assert.deepEqual(await kinds("exact,a worker's card, owner or engine"), ['exact', 'exact', ['exact', undefined]]);
    cards.cards[1].attention = ['exact', 'precise'];
    set();
    running[1].kill('SIGTERM'); await running[1].done; running[1] = work(states[1], {args: allow(1)});
    assert.deepEqual(await kinds('precise'), ['precise', 'precise', ['precise', 'precise']]);
    assert.deepEqual(events().filter(e => e.start).slice(-2).map(e => e.start.network), ['lan', 'lan']);
    assert.deepEqual(await kinds("exact,not allowed with this link's format", {link_format: undefined}), ['exact', 'exact', ['exact', 'exact']]);
    for (const change of [{attention: 'exact'}, {device: {...here, path: 'direct'}}])
      assert.deepEqual(await kinds("exact,this machine's card, owner", change), ['exact', 'exact', ['exact', 'exact']]);
    const q8 = readFileSync(model);
    writeFileSync(model, 'not a model');
    assert.deepEqual((await kinds("exact,the model isn't a Q8_0 file"))[0], 'exact');
    writeFileSync(model, q8);
    // The worker checks it too, whatever its coordinator sends.
    const asked = async change => {
      await ready(s, ids[1]);
      const assignment = JSON.stringify({version: 1, family: 'nano', target_sha256: target, first: 32, end: 38, capacity: 32768, network: 'lan', readouts: false, path: 'auto', attention: 'precise', ...change});
      return link(s, ids[1], {sha: sha(assignment)}, {assignment});
    };
    await refused(await asked({network: 'wan'}), /doesn't allow this assignment/);
    await refused(await asked({attention: 'fast'}), /doesn't allow this assignment/);
    running[1].kill('SIGTERM'); await running[1].done; running[1] = work(states[1], {args: allow(1, {attention: 'exact'})});
    await refused(await asked({}), /missing or full|doesn't allow/);
    assert.deepEqual((await kinds("exact,a worker's card, owner or engine"))[2], ['exact', 'exact']);
    for (const c of cards.cards) delete c.attention;
    set();
    for (const i of [0, 1]) { running[i].kill('SIGTERM'); await running[i].done; running[i] = work(states[i], {args: allow(i)}); }

    // With a DFlash2 file and no strategy, both sides know that it needs the
    // states inside of the ranges.
    for (const id of ids.slice(0, 2)) await ready(s, id);
    const count = events().filter(e => e.start).length;
    const drafted = {plan: {family: 'nano', capacity: 32768, tokens: [], logits: true, shards: [{file: model, sha256: target}],
      stages: [{first: 0, end: 40, device: {budget_mib: 22_000, path: 'direct'}}]}, listen: '127.0.0.1:1', draft: {dflash2: model, depth: 3, device: {}}};
    // The 8-bit values go both ways, and the drafter's states have them too.
    run = plan({serve: drafted});
    await until(() => events().filter(e => e.start).length === count + 2, 'two more parts');
    for (const {start: a} of events().filter(e => e.start).slice(count)) assert.deepEqual([a.residual_only, a.stage.device.path, a.network], [false, 'direct', 'wan']);
    const written = JSON.parse(readFileSync(join(own(s.state), 'session', 'serve.json')));
    assert.deepEqual([written.draft.strategy, written.plan.tile], ['dflash2', 512]);
    assert.ok(written.remote.every(r => r.residual_only === false && r.network === 'wan'));
    assert.match(run.log.join('\n'), /moenet_format,int8$/m);
    await run.line('answered,3');
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);

    // One worker disappears and comes back. The engine keeps running, and
    // uses the same links again.
    for (const id of ids.slice(0, 2)) await ready(s, id);
    run = plan({network: undefined, link_format: 'int8'});
    await run.line('answered,3');
    assert.deepEqual(run.log.filter(l => l.startsWith('moenet_way,')).sort(), ['moenet_way,' + ids[0] + ',local,Int8', 'moenet_way,' + ids[1] + ',internet,Int8'].sort());
    assert.deepEqual(events().filter(e => e.start).slice(-2).map(e => e.start.network), ['wan', 'wan']);
    running[0].kill('SIGKILL');
    await running[0].done;
    await run.line('remote_lost,');
    running[0] = work(states[0], {args: allow(0)});
    const answers = n => until(() => run.log.filter(l => l === 'answered,3').length === n, 'answers ' + n, 90_000).catch(e => { throw Error(e.message + '\n' + run.log.join('\n')); });
    await answers(2);
    assert.equal(run.log.filter(l => l.startsWith('moenet_serving,')).length, 1);
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    // One session over two connections, and over two processes of one worker.
    all = await report(run, states[0], states[1]);
    assert.equal(all.coordinator.totals.answers, 6);
    assert.deepEqual(all.workers.map(w => [w.part.reason, w.part.links]), [['done', 2], ['done', 2]]);
    assert.deepEqual(all.coordinator.ranges.map(r => r.lost).sort(), [0, 1]);

    // The other one stays away. A third worker takes its layers.
    for (const id of ids.slice(0, 2)) await ready(s, id);
    run = plan({required: [ids[0]], network: undefined});
    await run.line('answered,3');
    assert.deepEqual(run.log.filter(l => l.startsWith('moenet_way,')).map(l => l.split(',').slice(2).join()).sort(), ['internet,Int8', 'local,Float32']);
    running[1].kill('SIGKILL');
    await running[1].done;
    // The first one starts again, but its connection for notes never lasts.
    // It was local before, and the next engine still uses that.
    running[0].kill('SIGKILL');
    await running[0].done;
    running[0] = work(states[0], {args: allow(0)});
    const first = member(states[0]);
    let flaps = 0, flapping = true;
    const flap = (async () => {
      for (; flapping; await delay(5)) {
        const t = await dial(s, 'moenet-tunnel/3', loginOptions(first)).catch(() => null);
        if (!t) continue;
        t.send({proof: loginProof(t, first), purpose: 'notes'});
        if ((await t.next().catch(() => null))?.accepted) flaps++;
        t.c.destroy();
      }
    })();
    running[2].kill('SIGTERM');
    await running[2].done;
    running[2] = work(states[2], {args: allow(2)});
    await run.line('moenet_session,changed', 180_000);
    await answers(2);
    const last = run.log.filter(l => l.startsWith('moenet_range,')).slice(-2).map(l => l.split(',')[1]);
    assert.deepEqual(last.sort(), [ids[0], ids[2]].sort());
    flapping = false;
    await flap;
    console.log('  ' + flaps + ' short connections for notes');
    assert.ok(flaps > 20);
    assert.ok(!run.log.some(l => l.includes(ids[0] + " hasn't agreed")));
    // That engine had lost a worker, so it ended with an error. The session goes on.
    assert.match(run.log.join('\n'), /moenet_warning,the engine ended with an error/);

    // This one comes back, but its owner allows less now. The second worker
    // takes its layers. The first worker's link ends once at the same time.
    // That says nothing about this worker, so it stays.
    writeFileSync(join(root, 'both'), '');
    running[1] = work(states[1], {args: allow(1)});
    await ready(s, ids[1]);
    running[2].kill('SIGKILL');
    await running[2].done;
    running[2] = work(states[2], {args: allow(2, {capacity: 4096})});
    await until(() => run.log.filter(l => l === 'moenet_session,changed').length === 2, 'another chain', 90_000).catch(e => { throw Error(e.message + '\n' + run.log.slice(-40).join('\n') + '\n--\n' + running[0].log.slice(-30).join('\n')); });
    await answers(3);
    rmSync(join(root, 'both'));
    assert.match(run.log.join('\n'), /doesn't allow this assignment/);
    assert.deepEqual(run.log.filter(l => l.startsWith('moenet_doubt,') && l.includes(ids[0])), []);
    assert.deepEqual(run.log.filter(l => l.startsWith('moenet_range,')).slice(-2).map(l => l.split(',')[1]).sort(), ids.slice(0, 2).sort());
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    assert.equal((await report(run, states[0], states[1])).coordinator.reason, 'stopped');
    // The killed ones get the reports of their sessions too, without their ends.
    const changed = state => readdirSync(own(state, 'reports')).filter(f => f.startsWith('report-') && f.endsWith('.json'))
      .map(f => JSON.parse(readFileSync(own(state, 'reports', f), 'utf8'))).filter(r => r.coordinator.reason === 'changed');
    await until(() => changed(states[1]).length === 1 && changed(states[2]).length === 1, 'no late report');
    assert.equal(changed(s.state).length, 2);
    for (const r of changed(s.state)) {
      const reasons = r.workers.map(w => w.part.reason);
      assert.equal(reasons.filter(x => x === 'running').length, 1);
      // The coordinator's engine ended with an error, so the other link may have been cut.
      assert.ok(reasons.every(x => ['running', 'done', 'failed'].includes(x)), String(reasons));
    }

    // The owner stops it while it loads.
    for (const id of ids.slice(0, 2)) await ready(s, id);
    run = plan();
    await run.line('moenet_estimate,');
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    for (const id of ids.slice(0, 2)) await ready(s, id);

    // The worker decides itself. These requests don't come from our planner.
    const before = events().filter(e => e.start).length;
    const good = {version: 1, family: 'nano', target_sha256: target, first: 17, end: 38, capacity: 32768, network: 'wan', readouts: false, path: 'auto'};
    const ask = async (change, digest) => {
      await ready(s, ids[0]);
      const assignment = JSON.stringify({...good, ...change});
      return link(s, ids[0], {sha: digest ?? sha(assignment)}, {assignment});
    };
    for (const change of [{capacity: 131072}, {capacity: 30000}, {first: 0}, {first: 6}, {first: 38}, {end: 39}, {end: 40}, {first: 20, end: 20},
      {target_sha256: '2'.repeat(64)}, {version: 2}, {family: 'flash'}, {network: 'x'}, {path: 'matrix'}, {path: 'baseline'}, {exe: '/bin/sh'}, {shards: []}])
      await refused(await ask(change), /doesn't allow this assignment/);
    await refused(await ask({}, '3'.repeat(64)), /hasn't chosen this plan/);
    await refused(await link(s, ids[0], {sha: '3'.repeat(64)}), /hasn't chosen this plan/);
    // Less memory than the owner allows, then another card in its place.
    cards.cards[0].free = 2 * GiB;
    set();
    await refused(await ask({}), /missing or full/);
    cards.cards[0].free = 12 * GiB;
    set();
    await refused(await ask({}), /missing or full/); // 17 layers don't fit, 5 do
    const small = await ask({first: 32});
    await until(() => events().filter(e => e.start).length > before, 'the smaller part');
    small.p.stdin.end();
    assert.equal((await small.done).code, 0);
    assert.equal(events().filter(e => e.start).at(-1).start.stage.device.budget_mib, 10 * 1024);
    cards.cards[0].pci = '0000:09:00.0';
    set();
    await refused(await ask({}), /missing or full/);
    assert.equal(events().filter(e => e.start).length, before + 1);

    // A part that can't fit is refused before the engine starts.
    cards.cards[0].pci = '0000:00:00.0';
    cards.cards[0].free = 4 * GiB;
    set();
    await refused(await ask({}), /missing or full/);
    assert.equal(events().filter(e => e.start).length, before + 1);

    // A fast worker with a good offer whose engine fails at every start.
    for (const c of cards.cards) c.free = 32 * GiB;
    cards.broken = 2;
    set();
    running[2].kill('SIGTERM');
    assert.equal((await running[2].done).code, 0);
    running[2] = work(states[2], {args: allow(2, {layer_ms: {prompt: 0.1, answer: 0.1}, states_mib: 64, chats_mib: 0})});
    for (const id of ids) await ready(s, id);
    const others = events().length;
    run = plan({required: []});
    await run.line('moenet_serving,');
    const tried = events().slice(others).filter(e => e.start?.stage.device.index === 2);
    assert.ok(tried.length >= 2 && tried.every(({start: a}) => a.states_mib === 64 && a.chats_mib === 0 && a.tile_rows === 512));
    assert.match(run.log.join('\n'), new RegExp('moenet_doubt,' + ids[2] + ',its part failed repeatedly,left out'));
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    // Its engine starts now, but fails during every second answer. It comes
    // back each time, and after three losses others take its layers. After the
    // third one it's away at each look, and the healthy worker for 8 s too.
    delete cards.broken;
    cards.flaky = 2;
    set();
    for (const id of ids) await ready(s, id);
    const fast = ({log}) => log.filter(l => l.startsWith('moenet_range,')).slice(0, 2).some(l => l.includes(ids[2]));
    // One tile on the way at a time. With more, all three workers may take part.
    run = plan({required: [], pipeline: 1});
    await run.line('moenet_serving,');
    assert.ok(fast(run), 'the fast worker takes part: ' + run.log.join('\n'));
    const [[, from], [healthy]] = run.log.filter(l => l.startsWith('moenet_range,')).slice(0, 2).map(l => l.split(',').slice(1))
      .sort(([id]) => id === ids[2] ? -1 : 1);
    await until(() => run.log.filter(l => l.startsWith(`remote_lost,${from},`)).length >= 3, 'three losses', 60_000);
    const at = ids.indexOf(healthy), third = Date.now();
    for (const i of [2, at]) running[i].kill('SIGKILL');
    for (const i of [2, at]) await running[i].done;
    await new Promise(r => setTimeout(r, 8000));
    running[at] = work(states[at], {args: allow(at)});
    await run.line('moenet_session,changed', 180_000);
    console.log(`  another chain ${((Date.now() - third) / 1000).toFixed(0)} s after the third loss`);
    await run.line('answered,3');
    assert.match(run.log.join('\n'), new RegExp('moenet_doubt,' + ids[2] + ',its part failed repeatedly,left out'));
    assert.ok(!run.log.join('\n').includes('repeatedly,used'));
    assert.ok(!fast({log: run.log.slice(run.log.indexOf('moenet_session,changed'))}), 'the failing worker is left out');
    assert.ok(run.log.filter(l => l.startsWith('remote_back,')).length >= 2);
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    running[2] = work(states[2], {args: allow(2, {layer_ms: {prompt: 0.1, answer: 0.1}, states_mib: 64, chats_mib: 0})});
    await ready(s, ids[2]);
    delete cards.flaky;
    cards.broken = 2;
    set();
    // If it has to take part, the reason names it.
    const named = await plan({required: [ids[2]]}).done;
    assert.equal(named.code, 1);
    assert.match(named.log, new RegExp(`the part of worker ${ids[2]} failed 2 times while it loaded, and no chain without it`));

    // It waits for a worker that isn't there, longer than five failed starts would take.
    const early = plan({required: ['5'.repeat(32)]});
    await early.line("moenet_waiting,the required worker " + '5'.repeat(32) + " isn't ready");
    await new Promise(done => setTimeout(done, 40_000));
    assert.equal(early.log.filter(l => l.startsWith('moenet_waiting,')).length, 1);
    early.kill('SIGTERM');
    assert.equal((await early.done).code, 0);
    // Sessions that can't work end with a reason.
    for (const [change, why] of [[{device: {budget_mib: 8000}}, /5 starts in a row/], [{device: {budget_mib: 5000}}, /insufficient device budget/],
      [{device: {path: 'baseline'}}, /must be auto, matrix or direct/], [{device: {path: 'matrix'}}, /owner doesn't allow these kernels/], [{engine: {file: process.execPath, sha256: '4'.repeat(64)}}, /missing or changed/],
      [{serve: {remote: []}}, /must not contain/], [{serve: {draft: {dflash2: '/missing'}}}, /drafter is missing/], [{network: 'x'}, /invalid network/], [{link_format: 'int4'}, /damaged in line/], [{layers_mib: 14000}, /remove `layers_mib`.*`budget_mib`/], [{timeout_ms: 5}, /between 1000/]])
      assert.match((r = await plan(change).done).log + r.code, why);
    for (const w of running) w.kill('SIGTERM');
    for (const w of running) assert.equal((await w.done).code, 0);
    await s.stop();
  },

  async 'a list of cards and a ready offer'() {
    const dir = folder('cards'), model = join(dir, 'model.gguf'), to = join(dir, 'offer.json'), GiB = 2 ** 30;
    mkdirSync(dir);
    writeFileSync(model, 'some model');
    const card = (product, pci, free, backend = 'hip') => ({backend, product, pci, free: Math.floor(free * GiB)});
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2,
      cards: [card('Old', undefined, 20), undefined, card('Large', '0000:03:00.0', 30.1), card('Full', '0000:04:00.0', 3), card('Other', '0000:05:00.0', 16, 'cuda')]}));
    const engine = ['--engine', process.execPath];
    const list = await run('cards', ...engine);
    assert.match(list, /^hip 2: Large, 0000:03:00\.0, 30822 MiB free, suggested budget 28672 MiB$/m);
    assert.match(list, /^hip 0: Old, no address, .*not in the file: its driver tells no address/m);
    assert.match(list, /^hip 3: Full, .*too little free memory$/m);
    assert.ok(!existsSync(to));
    const made = await run('cards', ...engine, '--model', model, '--write', to);
    assert.match(made, /Every session uses all cards in it/);
    const o = json(to);
    assert.deepEqual(o.device.map(d => [d.backend, d.index, d.product, d.pci, d.budget_mib]), [['hip', 2, 'Large', '0000:03:00.0', 28672]]);
    assert.deepEqual([o.engine.sha256, o.model.sha256], [sha(readFileSync(engine[1])), sha('some model')]);
    assert.equal(statSync(to).mode & 0o777, 0o600);
    // An old file stays, and half a command does nothing.
    writeFileSync(to, 'mine');
    await assert.rejects(run('cards', ...engine, '--model', model, '--write', to), /exists already and stays/);
    assert.equal(readFileSync(to, 'utf8'), 'mine');
    await assert.rejects(run('cards', ...engine, '--model', model), /belong together/);
  },

  async 'several cards in each computer'() {
    const s = await serve(folder('server')), GiB = 2 ** 30;
    const model = join(root, 'model.gguf'), target = sha('the model'), pci = i => '0000:0' + i + ':00.0';
    writeFileSync(model, 'not a model');
    const cards = {session: 2, cards: [0, 1, 2].map(i => ({backend: 'hip', product: 'Test card ' + i, pci: pci(i), free: 32 * GiB}))};
    const set = () => writeFileSync(join(root, 'cards.json'), JSON.stringify(cards));
    set();
    let skip_selftest = true;
    const offer = (...device) => {
      const file = folder('offer') + '.json';
      writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
        device, capacity: 32768, available_mib: 4096, skip_selftest, layer_ms: {prompt: 0.8, answer: 0.6}}));
      return {args: ['--offer', file]};
    };
    const card = (i, change = {}) => ({backend: 'hip', index: i, product: 'Test card ' + i, pci: pci(i), budget_mib: 20_000, ...change});
    const state = folder('worker'), id = await enrol(s, state, 'pair');
    for (const [list, why] of [[[card(0), card(1, {pci: pci(0).toUpperCase()})], /names a card twice/], [[], /expected 1 to 16 cards/],
      [[card(0, {helpers: [{...card(1), blocks: {3: [1]}}]}), card(1)], /names a card twice/], [[card(0, {helpers: [{...card(1), blocks: {6: [1]}}]})], /experts of block 6 are empty, unknown or named twice/],
      [[card(0), card(1, {paths: ['direct']})], /no kernels in common/], [[card(0), card(1, {paths: ['x']})], /may name auto/]]) {
      const r = await work(state, offer(...list)).done;
      assert.ok(r.code === 1 && why.test(r.log), r.log);
    }
    // Every card is tested, and one that fails keeps the worker out.
    skip_selftest = false;
    const untested = await work(state, offer(card(0), card(1))).done;
    assert.ok(untested.code && /this card failed its self-test/.test(untested.log), untested.log);
    skip_selftest = true;
    const w = work(state, offer(card(0), card(1, {layer_ms: {prompt: 1.6, answer: 1.2}})));
    await ready(s, id);

    const config = folder('session') + '.json', device = (budget_mib, change) => ({device: {budget_mib, ...change}});
    const run = (stages, draft) => {
      writeFileSync(config, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, layer_ms: {prompt: 0.8, answer: 0.6},
        network: 'lan', timeout_ms: 15_000, skip_selftest: true, required: [id], serve: {plan: {family: 'nano', capacity: 32768, tokens: [], logits: true,
          shards: [{file: model, sha256: target}], stages}, draft, listen: '127.0.0.1:1'}}));
      return start('session', '--state', s.state, '--plan', config);
    };
    for (const [stages, why] of [[[], /one stage for each card/], [Array(17).fill(device(1)), /one stage for each card/],
      [[device(9000), device(9000, {path: 'direct'})], /the same for all/]])
      assert.match((await run(stages).done).log, why);

    const before = events().length, r = run([device(16_000), device(16_000)]);
    await r.line('answered,3');
    assert.match(r.log.join('\n'), /moenet_offer,\w+,Test card 0 \+ Test card 1,40000 MiB/);
    const [{start: part}] = events().slice(before).filter(e => e.start);
    assert.deepEqual([part.stage.device.index, part.more.length, part.more[0].device.index, part.more[0].first], [0, 1, 1, part.stage.end]);
    assert.ok(part.stage.end > part.stage.first && part.more[0].end === 38 && part.more[0].end > part.more[0].first);
    // The engine gets one stage for each card here, and no choice of its own.
    const {plan: {stages: here, tile}, remote} = JSON.parse(readFileSync(join(own(s.state), 'session', 'serve.json')));
    assert.deepEqual([here[0].first, here[0].end, here[1].end, tile, remote.length], [0, here[1].first, 40, 512, 1]);
    assert.ok(here[1].first < part.stage.first);
    r.kill('SIGTERM');
    assert.equal((await r.done).code, 0);

    // A drafter on a card here leaves the target less of it than its budget.
    // The engine refuses a chain that doesn't respect that.
    const first = [];
    for (const index of [undefined, 1, 0]) {
      await ready(s, id);
      const on = i => ({...device(28_000, {backend: 'hip', index: i}).device});
      const q = run([{device: on(0)}], index === undefined ? undefined : {strategy: 'mtp', depth: 3, device: {...on(index), budget_mib: 5000}});
      await q.line('answered,3');
      first.push(JSON.parse(readFileSync(join(own(s.state), 'session', 'serve.json'))).remote[0].first);
      q.kill('SIGTERM');
      assert.equal((await q.done).code, 0);
    }
    assert.ok(first[0] === first[1] && first[2] < first[0], first.join());

    // Cuts outside of the range or through a layer, none, or too many.
    const good = {version: 1, family: 'nano', target_sha256: target, first: 17, end: 38, cuts: [25], capacity: 32768, network: 'lan', readouts: false, path: 'auto'};
    const ask = async (cuts, why) => {
      await ready(s, id);
      const assignment = JSON.stringify({...good, cuts});
      await refused(await link(s, id, {sha: sha(assignment)}, {assignment}), why);
    };
    for (const cuts of [undefined, [], [17], [38], [16], [39], [26], [25, 30]]) await ask(cuts, /doesn't allow this assignment/);
    // Too much for the second card.
    await ask([18], /card is missing or full/);
    // One of two cards has too little free memory now.
    cards.cards[1].free = 3 * GiB;
    set();
    await ask([25], /card is missing or full/);
    w.kill('SIGTERM');
    assert.equal((await w.done).code, 0);

    // Cards with experts of other cards' layers. Each keeps only those of the
    // blocks that its card got, and one without any stays out.
    cards.cards[1].free = 32 * GiB;
    set();
    const helper = (i, blocks) => ({...card(i), blocks}), start2 = events().length;
    const v = work(state, offer(card(0, {helpers: [helper(1, {3: [1, 2], 37: [5]}), helper(2, {3: [9]})]})));
    await ready(s, id);
    const q = run([{...device(20_000), helpers: [{device: {budget_mib: 9000}, blocks: {3: [7], 36: [8]}}]}, {...device(20_000), helpers: [{device: {budget_mib: 9000}, blocks: {3: [6]}}]}]);
    await q.line('answered,3');
    assert.match(q.log.join('\n'), /moenet_offer,\w+,Test card 0 \+ 2x helper card,20000 MiB/);
    const [{start: helped}] = events().slice(start2).filter(e => e.start);
    assert.deepEqual([helped.host_cards, helped.stage.helpers.map(h => [h.device.index, h.blocks])], [2, [[1, {37: [5]}]]]);
    const used = JSON.parse(readFileSync(join(own(s.state), 'session', 'serve.json'))).plan.stages.map(t => t.helpers.map(h => h.blocks));
    assert.deepEqual(used, [[{3: [7]}], []]);
    q.kill('SIGTERM');
    assert.equal((await q.done).code, 0);
    // The helper's memory is gone.
    cards.cards[1].free = GiB;
    set();
    await ready(s, id);
    const whole = JSON.stringify({version: 1, family: 'nano', target_sha256: target, first: 30, end: 38, capacity: 32768, network: 'lan', readouts: false, path: 'auto'});
    await refused(await link(s, id, {sha: sha(whole)}, {assignment: whole}), /card is missing or full/);
    v.kill('SIGTERM');
    assert.equal((await v.done).code, 0);
    await s.stop();
  },

  // With WORK=FILE and a coordinator from before 16 cards: it says why it leaves this worker out.
  async 'nine cards in one computer'() {
    const s = await serve(folder('server')), {shards} = flashFiles(), old = workExe !== exe;
    const cards = [...Array(10).keys()].map(i => ({backend: 'hip', product: 'Test card', pci: '0000:0' + i + ':00.0', free: 2 ** 36, attention: ['exact']}));
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards}));
    const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
    const engine = {file: process.execPath, sha256: exeSha}, state = folder('worker'), offer = folder('offer') + '.json', f = folder('session') + '.json';
    const id = await enrol(s, state);
    writeFileSync(offer, JSON.stringify({engine, family: 'flash', model: shards, device: cards.slice(1).map((_, i) => device(i + 1, 4)), capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true}));
    const w = work(state, {args: ['--offer', offer]});
    await ready(s, id);
    writeFileSync(f, JSON.stringify({engine, required: [id], network: 'wan', skip_selftest: true, timeout_ms: 30_000, layer_ms: {prompt: 0.8, answer: 0.6},
      serve: {listen: '127.0.0.1:1', plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(0, 5)}]}}}));
    const session = start('session', '--state', s.state, '--plan', f), t = performance.now();
    if (old) {
      await session.line(`moenet_skipped,${id},`);
      await w.line('moenet_warning,this offer has 9 cards. ');
      const r = await session.done;
      console.log('  an older coordinator ends after ' + ((performance.now() - t) / 1000).toFixed(1) + ' s: ' + r.log.split('\n').at(-1));
      assert.equal(r.code, 1);
    } else {
      await session.line('answered,3', 60_000);
      const {start: a} = readFileSync(join(root, 'flash-events'), 'utf8').trim().split('\n').map(JSON.parse).filter(e => e.start).at(-1);
      assert.deepEqual([a.stage, ...a.more].map(x => x.device.index), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
      session.kill('SIGTERM');
      assert.equal((await session.done).code, 0);
    }
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
  },

  async 'a newer worker and an older coordinator'() {
    const s = await serve(folder('server')), model = join(root, 'model.gguf'), target = sha('the model'), pci = '0000:01:00.0';
    writeFileSync(model, 'not a model');
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards: [{backend: 'hip', product: 'Test card', pci, free: 2 ** 35, attention: ['exact', 'precise']}]}));
    const file = folder('offer') + '.json', worker = folder('worker'), id = await enrol(s, worker);
    writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
      device: [{backend: 'hip', index: 0, product: 'Test card', pci, budget_mib: 24_000}], capacity: 32768, available_mib: 4096, skip_selftest: true}));
    // It learns both kinds' times first.
    const w = work(worker, {args: ['--offer', file]});
    for (const [attention, ms] of [['exact', '0.800'], ['precise', '0.600']]) {
      await ready(s, id);
      const assignment = JSON.stringify({version: 1, family: 'nano', target_sha256: target, first: 32, end: 38, capacity: 32768, network: 'lan', readouts: false, path: 'auto', attention});
      const l = await link(s, id, {sha: sha(assignment)}, {assignment});
      let greeted = 0;
      l.p.stdout.on('data', b => { greeted += b.length; });
      await until(() => greeted >= 104 || l.p.exitCode !== null, 'no greeting');
      l.p.stdin.end();
      const r = await l.done;
      assert.equal(r.code, 0, r.log + w.log.slice(-20).join('\n'));
      await w.line(`moenet_speed,Test card,${ms} ms per layer and 16 prompt rows,`);
    }
    await until(() => existsSync(own(worker, 'speeds')) && readdirSync(own(worker, 'speeds')).filter(f => json(own(worker, 'speeds', f)).answer.sure).length === 2, 'both kinds kept');
    await s.stop();
    // A coordinator of the same enrolment that only asks for the offer.
    const m = member(worker), identity_ = {key: readFileSync(own(s.state, 'authority/coordinator.key')), cert: readFileSync(own(s.state, 'authority/coordinator.crt'))};
    const ask = async ALPNProtocols => {
      let offered, protocol;
      const fake = tlsServer({minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768', ...identity_, ca: m.ca, requestCert: true, ALPNProtocols}, c => {
        let data = Buffer.alloc(0), hello;
        c.on('error', () => {});
        c.on('data', b => {
          data = Buffer.concat([data, b]);
          while (data.length >= 4 && data.length >= 4 + data.readUInt32BE(0)) {
            const text = data.subarray(4, 4 + data.readUInt32BE(0));
            data = data.subarray(4 + text.length);
            if (!text.length) continue; // a sign of life
            if (!hello) {
              hello = JSON.parse(text);
              const exported = c.exportKeyingMaterial(32, 'EXPORTER-moenet-login/2', Buffer.concat([hex(s.pin), m.digest]));
              c.write(frame({accepted: true, proof: mac(hex(m.secret), 'moenet-login/2 coordinator', exported)}));
              if (hello.purpose === 'work') c.write(frame({op: 'offer'}));
            } else if (hello.purpose === 'work') [offered, protocol] = [JSON.parse(text), c.alpnProtocol];
          }
        });
        open.add(c);
      });
      const open = new Set();
      fake.on('tlsClientError', () => {});
      await new Promise(r => fake.listen(s.port, host, r));
      await until(() => offered, 'no offer', 60_000).catch(e => { throw Error(e.message + '\n' + w.log.slice(-15).join('\n')); });
      for (const c of open) c.destroy();
      await new Promise(r => fake.close(r));
      return [protocol, offered.offer.cards[0]];
    };
    let [protocol, card] = await ask(['moenet-tunnel/3']);
    assert.equal(protocol, 'moenet-tunnel/3');
    assert.deepEqual([card.layer_ms.prompt.toFixed(3), 'exact_ms' in card], ['0.600', false]);
    [protocol, card] = await ask(['moenet-tunnel/4', 'moenet-tunnel/3']);
    assert.equal(protocol, 'moenet-tunnel/4');
    assert.deepEqual([card.layer_ms.prompt.toFixed(3), card.exact_ms.prompt.toFixed(3)], ['0.600', '0.800']);
    w.kill('SIGTERM');
    assert.equal((await w.done).code, 0);
  },

  async 'an engine outlives a lost link, but only for the same request'() {
    const s = await serve(folder('server')), open = new Set();
    const proxy = createServer({allowHalfOpen: true}, c => {
      const d = connect({host, port: s.port, allowHalfOpen: true});
      for (const [x, y] of [[c, d], [d, c]]) {
        open.add(x);
        x.on('error', () => y.destroy()).on('close', () => open.delete(x));
        x.pipe(y);
      }
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    const cut = () => { for (const c of [...open]) c.resetAndDestroy(); };
    const state = folder('worker'), id = await enrol({...s, port: proxy.address().port}, state);
    const model = join(root, 'kept.gguf'), target = sha('the model');
    writeFileSync(model, 'weights');
    const cards = change => writeFileSync(join(root, 'cards.json'),
      JSON.stringify({session: 2, cards: [{backend: 'hip', product: 'Test card', pci: 'x', free: 2 ** 35, ...change}]}));
    cards();
    const allow = change => {
      const file = folder('offer') + '.json';
      writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
        device: {backend: 'hip', index: 0, product: 'Test card', pci: 'x', budget_mib: 24_000}, capacity: 65536, available_mib: 4096, skip_selftest: true, ...change}));
      return {args: ['--offer', file]};
    };
    let w = work(state, allow());
    const said = (...all) => all.map(x => x.log.slice(-20).join('\n')).join('\n--\n');
    const starts = () => events().filter(e => e.start).length, count = text => w.log.filter(l => l.startsWith(text)).length;
    const connected = async change => {
      await ready(s, id);
      const assignment = JSON.stringify({version: 1, family: 'nano', target_sha256: target, first: 32, end: 38, capacity: 32768, network: 'lan', readouts: false, path: 'auto', ...change});
      const l = await link(s, id, {sha: sha(assignment)}, {assignment});
      let got = Buffer.alloc(0);
      l.p.stdout.on('data', b => { got = Buffer.concat([got, b]); });
      const bytes = async n => { await until(() => got.length >= n, n + ' bytes'); return got; };
      await bytes(104);
      return {...l, bytes};
    };
    const words = (...v) => Buffer.from(Uint32Array.from(v).buffer);
    const frame = (seq, pos, rows) => Buffer.concat([words(0x3147534d, seq, 32, pos << 16 | rows), Buffer.alloc(rows * 3 * 4 * 3072, seq)]);
    // A tile of 24 rows, then short batches. The stand-in's answers depend on everything before them.
    const all = [Buffer.concat([words(0x314c5443, 1, 1, 24), frame(2, 0, 16)]), frame(3, 16, 8), frame(4, 24, 4), frame(5, 28, 1)];
    const whole = Buffer.concat(all), full = 104 + whole.length - 16;
    const answer = async l => {
      l.p.stdin.write(whole);
      return sha(await l.bytes(full));
    };
    let l = await connected();
    const expected = await answer(l);
    l.p.stdin.end();
    assert.equal((await l.done).code, 0, said(l, w));
    await until(() => events().at(-1).end, 'an orderly end');
    assert.equal(count('moenet_held'), 0); // ended in order, so the card is free

    const before = starts(), lost = events().length;
    const ways = [
      async l => { l.p.stdin.write(Buffer.concat(all.slice(0, 2))); await l.bytes(104 + 24 * 3 * 4 * 3072 + 32); },
      async l => { l.p.stdin.write(whole.subarray(0, 100_000)); await delay(100); }, // half a frame
      async l => { l.p.stdin.write(whole); }, // on its way in all places
      async () => {}, // nothing but the greeting
      async l => { l.p.stdin.write(whole.subarray(0, 16)); await delay(50); }, // an open tile
      async l => { await answer(l); },
    ];
    for (const [i, way] of ways.entries()) {
      l = await connected();
      await way(l);
      cut();
      assert.notEqual((await l.done).code, 0);
      await until(() => count('moenet_held') === i + 1, 'the engine stays');
    }
    l = await connected();
    assert.equal(await answer(l), expected);
    l.p.stdin.end();
    assert.equal((await l.done).code, 0, said(l, w));
    assert.equal(starts(), before + 1);
    assert.equal(count('moenet_kept'), ways.length);
    await until(() => events().at(-1).end, 'an orderly end');
    assert.deepEqual(events().slice(lost).filter(e => e.lost).map(e => e.lost.n), ways.map((_, i) => i + 1));

    // Loses one link, and gives back how often engines had started by then.
    const hold = async () => {
      const held = count('moenet_held');
      l = await connected();
      cut();
      await l.done;
      await until(() => count('moenet_held') === held + 1, 'the engine stays');
      return starts();
    };
    const fresh = async (n, change) => {
      l = await connected(change);
      assert.equal(starts(), n + 1);
      assert.equal(events().filter(e => e.start).at(-1).start.capacity, change?.capacity ?? 32768);
      if (!change) assert.equal(await answer(l), expected);
      l.p.stdin.end();
      assert.equal((await l.done).code, 0, said(l, w));
    };
    await fresh(await hold(), {capacity: 16384});
    assert.equal(count('moenet_released,another request or a changed file'), 1);
    const n = await hold();
    writeFileSync(model, 'WEIGHTS');
    await fresh(n);
    assert.equal(count('moenet_released,another request or a changed file'), 2);
    // The owner's stop doesn't wait.
    await hold();
    const t = performance.now();
    w.kill('SIGTERM');
    assert.equal((await w.done).code, 0);
    assert.ok(performance.now() - t < 5000);
    assert.equal(count('moenet_released,stopped'), 1);

    w = work(state, allow({keep_s: 1}));
    const late = await hold();
    await w.line('moenet_released,the time is up');
    await fresh(late);
    w.kill('SIGTERM');
    await w.done;
    // A whole session. Its next answer comes from the same engine.
    w = work(state, allow({device: {backend: 'hip', index: 0, product: 'Test card', pci: 'x', budget_mib: 32_000}}));
    await ready(s, id);
    const config = folder('session') + '.json', two = starts();
    writeFileSync(config, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, layer_ms: {prompt: 1, answer: 1}, network: 'wan', timeout_ms: 15_000, skip_selftest: true, required: [id],
      serve: {plan: {family: 'nano', tile: 16, capacity: 32768, tokens: [], logits: true, shards: [{file: model, sha256: target}], stages: [{first: 0, end: 40, device: {budget_mib: 30_000}}]}, listen: '127.0.0.1:1'}}));
    const run = start('session', '--state', s.state, '--plan', config), answers = n => until(() => run.log.filter(l => l === 'answered,3').length === n, 'answers ' + n, 60_000);
    await answers(1);
    for (const n of [2, 3]) {
      cut();
      await answers(n);
    }
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0, said(run, w));
    assert.equal(starts(), two + 1);
    assert.equal(count('moenet_kept'), 2);
    const session = await run.line('moenet_reported,'), {coordinator, workers: [{part}]} = JSON.parse(readFileSync(own(s.state, 'reports', 'report-' + session + '.json')));
    assert.deepEqual([part.reason, part.links, part.kernels, part.load_us, coordinator.ranges[0].lost], ['done', 3, 'matrix', 5000, 2]);
    w.kill('SIGTERM');
    await w.done;
    // An owner who doesn't want it, and an engine that can't.
    for (const no of [() => allow({keep_s: 0}), () => { cards({keep: false}); return allow(); }]) {
      w = work(state, no());
      const n = starts();
      l = await connected();
      cut();
      await l.done;
      await fresh(n + 1);
      assert.equal(count('moenet_held'), 0);
      w.kill('SIGTERM');
      await w.done;
    }
    await s.stop();
    for (const c of open) c.destroy();
    await new Promise(r => proxy.close(r));
  },

  async 'the other workers keep their models when one is lost'() {
    const s = await serve(folder('server')), model = join(root, 'both.gguf'), target = sha('the model');
    writeFileSync(model, 'weights');
    writeFileSync(join(root, 'cards.json'), JSON.stringify({session: 2, cards: [0, 1].map(i => ({backend: 'hip', product: 'Test card', pci: 'x' + i, free: 2 ** 35}))}));
    const starts = () => events().filter(e => e.start).length, quiet = join(root, 'no-requests');
    const workers = [];
    for (const i of [0, 1]) {
      const open = new Set(), w = {away: false, cut: () => { for (const c of [...open]) c.resetAndDestroy(); }};
      const proxy = createServer({allowHalfOpen: true}, c => {
        if (w.away) return c.destroy();
        const d = connect({host, port: s.port, allowHalfOpen: true});
        for (const [x, y] of [[c, d], [d, c]]) {
          open.add(x);
          x.on('error', () => y.destroy()).on('close', () => open.delete(x));
          x.pipe(y);
        }
      }).listen(0, host);
      await new Promise(r => proxy.once('listening', r));
      const state = folder('worker');
      w.proxy = proxy;
      w.id = await enrol({...s, port: proxy.address().port}, state, 'gpu-' + i);
      const offer = folder('offer') + '.json';
      writeFileSync(offer, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target}, keep_s: 80,
        device: {backend: 'hip', index: i, product: 'Test card', pci: 'x' + i, budget_mib: 24_000}, capacity: 65536, available_mib: 4096, skip_selftest: true}));
      w.p = work(state, {args: ['--offer', offer]});
      w.count = text => w.p.log.filter(l => l.startsWith('moenet_' + text)).length;
      workers.push(w);
      await ready(s, w.id);
    }
    const config = folder('session') + '.json', before = starts();
    writeFileSync(config, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, layer_ms: {prompt: 1, answer: 1}, network: 'wan', timeout_ms: 15_000, skip_selftest: true, required: workers.map(w => w.id),
      serve: {plan: {family: 'nano', tile: 16, capacity: 32768, tokens: [], logits: true, shards: [{file: model, sha256: target}], stages: [{first: 0, end: 40, device: {budget_mib: 22_000}}]}, listen: '127.0.0.1:1'}}));
    const run = start('session', '--state', s.state, '--plan', config);
    const done = () => run.log.filter(l => l === 'answered,3').length, answers = n => until(() => done() === n, 'answers ' + n + '\n' + run.log.slice(-20).join('\n'), 60_000);
    const logs = () => [run.log.join('\n'), ...workers.map(w => w.p.log.slice(-40).join('\n'))].join('\n--\n');
    await answers(1);
    assert.equal(starts(), before + 2, logs());
    // Either worker, between two answers and in the middle of one.
    let n = 1;
    for (const w of workers) for (const middle of [false, true]) {
      if (middle) {
        const back = () => run.log.filter(l => l.startsWith('remote_back,')).length, seen = back();
        w.cut();
        await until(() => back() > seen, 'the worker is back');
      }
      w.cut();
      await until(() => run.log.filter(l => l.startsWith('remote_lost,')).length >= n, 'a loss');
      await answers(done() + 1);
      n++;
    }
    assert.equal(starts(), before + 2, logs());
    for (const w of workers) assert.ok(w.count('kept') >= 4 && w.count('kept') === w.count('held') && !w.count('released'), logs());

    // Both are lost, and one stays away. Nobody asks the other one for a new
    // plan, which would free its card. It does that when its time is up.
    writeFileSync(quiet, '');
    // One that was lost three times may have been away at the last look, and
    // isn't named again before a look finds it.
    await delay(12_000);
    const old = run.log.length, said = 'moenet_waiting,away: ' + workers[1].id, waits = () => run.log.slice(old).filter(l => l === said).length;
    workers[1].away = true;
    workers.forEach(w => w.cut());
    await ready(s, workers[0].id);
    const from = performance.now();
    await until(() => waits(), 'who is missing\n' + run.log.slice(old).join('\n'), 75_000);
    assert.equal(workers[0].count('released'), 0, logs());
    for (const w of workers) await until(() => w.count('released,the time is up') === 1, 'the card is free', 90_000);
    assert.ok(performance.now() - from < 90_000, logs());
    assert.equal(waits(), 1, run.log.slice(old).join('\n'));
    workers[1].away = false;
    await ready(s, workers[1].id);
    rmSync(quiet);
    await answers(done() + 1);
    assert.equal(starts(), before + 4, logs());

    // A stop in order frees both cards at once.
    run.kill('SIGTERM');
    await run.done;
    for (const w of workers) {
      await ready(s, w.id);
      assert.equal(w.count('held'), w.count('kept') + 1, logs());
      w.p.kill('SIGTERM');
      assert.equal((await w.p.done).code, 0, logs());
    }
    await s.stop();
    for (const w of workers) w.proxy.close();
  },

  // The packets just vanish. Nobody closes anything.
  async 'a silent connection is lost after 25 s, and a long calculation is not silence'() {
    const s = await serve(folder('server')), all = [];
    const proxy = createServer({allowHalfOpen: true}, c => {
      const d = connect({host, port: s.port, allowHalfOpen: true}), pair = {dead: false, c, d};
      all.push(pair);
      for (const [x, y] of [[c, d], [d, c]]) {
        x.on('data', b => { if (!pair.dead) y.write(b); });
        x.on('end', () => { if (!pair.dead) y.end(); });
        x.on('error', () => { if (!pair.dead) y.destroy(); });
      }
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    const vanish = () => all.forEach(p => { p.dead = true; });
    const state = folder('worker'), id = await enrol({...s, port: proxy.address().port}, state);
    const model = join(root, 'silent.gguf'), target = sha('the model'), file = folder('offer') + '.json';
    writeFileSync(model, 'weights');
    const cards = slow_ms => writeFileSync(join(root, 'cards.json'),
      JSON.stringify({session: 2, slow_ms, cards: [{backend: 'hip', product: 'Test card', pci: 'x', free: 2 ** 35}]}));
    cards();
    writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
      device: {backend: 'hip', index: 0, product: 'Test card', pci: 'x', budget_mib: 24_000}, capacity: 65536, available_mib: 4096, skip_selftest: true}));
    const w = work(state, {args: ['--offer', file]}), count = text => w.log.filter(l => l.startsWith(text)).length;
    const assignment = JSON.stringify({version: 1, family: 'nano', target_sha256: target, first: 32, end: 38, capacity: 32768, network: 'lan', readouts: false, path: 'auto'});
    const words = (...v) => Buffer.from(Uint32Array.from(v).buffer), batch = Buffer.concat([words(0x3147534d, 1, 32, 4), Buffer.alloc(4 * 3 * 4 * 3072, 1)]);
    const open = async () => {
      await ready(s, id);
      const l = await link(s, id, {sha: sha(assignment)}, {assignment, timeout_ms: 300_000});
      let got = Buffer.alloc(0);
      l.p.stdout.on('data', b => { got = Buffer.concat([got, b]); });
      await until(() => got.length >= 104, 'the greeting', 90_000);
      // Nothing else may be on its way before the connection dies.
      return {...l, answer: async ms => { l.p.stdin.write(batch); await until(() => got.length >= 104 + batch.length, 'an answer', ms); return sha(got.subarray(104)); }};
    };
    let l = await open();
    const expected = await l.answer();
    for (const when of ['idle', 'while it calculates']) {
      if (when !== 'idle') {
        l = await open();
        cards(35_000);
        l.p.stdin.write(batch);
        await delay(1000);
      }
      const held = count('moenet_held'), began = Date.now();
      vanish();
      assert.notEqual((await l.done).code, 0);
      const seconds = (Date.now() - began) / 1000;
      console.log(`  noticed after ${seconds.toFixed(1)} s, ${when}`);
      assert.ok(seconds > 19 && seconds < 50, seconds + ' s');
      await until(() => count('moenet_held') === held + 1, 'the engine stays', 60_000);
      cards();
    }
    const clean = async l => { const d = await l.done; assert.equal(d.code, 0, [d.log, ...w.log.slice(-30)].join('\n')); };
    // The worker comes back at once, and its model is still loaded.
    l = await open();
    assert.equal(await l.answer(), expected);
    assert.equal(count('moenet_kept'), 2);
    l.p.stdin.end();
    await clean(l);
    // One batch takes longer than the limit.
    l = await open();
    cards(35_000);
    assert.equal(await l.answer(70_000), expected);
    cards();
    l.p.stdin.end();
    await clean(l);
    // So does an interruption of 18 s, with up to 5 s since the last sign of life.
    l = await open();
    await delay(6000);
    const held = count('moenet_held'), now = all.filter(p => !p.dead);
    for (const p of now) { p.c.pause(); p.d.pause(); }
    await delay(18_000);
    for (const p of now) { p.c.resume(); p.d.resume(); }
    assert.equal(await l.answer(), expected);
    assert.equal(count('moenet_held'), held);
    l.p.stdin.end();
    await clean(l);
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    for (const p of all) { p.c.destroy(); p.d.destroy(); }
    await new Promise(r => proxy.close(r));
  },

  async 'the measured link'() {
    // A way with 20 ms in each direction and 80 Mbit/s back to the coordinator.
    const s = await serve(folder('server')), open = new Set();
    const way = (from, to, rate) => {
      let free = 0;
      from.on('data', b => {
        const now = performance.now();
        free = Math.max(free, now) + (rate ? b.length * 8 / rate / 1000 : 0);
        setTimeout(() => to.write(b), free - now + 20);
      });
      from.on('close', () => setTimeout(() => to.end(), Math.max(free - performance.now(), 0) + 25));
      from.on('error', () => {});
    };
    const proxy = createServer(c => {
      const d = connect({host, port: s.port});
      open.add(c);
      way(c, d, 80);
      way(d, c);
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    const worker = folder('worker'), id = await enrol({...s, port: proxy.address().port}, worker);
    writeFileSync(join(root, 'cards.json'), JSON.stringify({cards: [{backend: 'hip', product: 'Test card', pci: 'x', free: 2 ** 35}]}));
    const model = join(root, 'model.gguf'), file = folder('offer') + '.json', target = sha('the model');
    writeFileSync(model, '');
    writeFileSync(file, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, model: {file: model, sha256: target},
      device: {backend: 'hip', index: 0, product: 'Test card', pci: 'x', budget_mib: 24_000}, capacity: 65536, available_mib: 4096, skip_selftest: true}));
    const w = work(worker, {args: ['--offer', file]});
    await ready(s, id);
    const config = folder('session') + '.json';
    // Too little memory here, so it only asks and measures.
    writeFileSync(config, JSON.stringify({engine: {file: process.execPath, sha256: exeSha}, layer_ms: {prompt: 1, answer: 1},
      network: 'wan', timeout_ms: 15_000, skip_selftest: true, serve: {plan: {family: 'nano', capacity: 32768, shards: [{file: model, sha256: target}], stages: [{first: 0, end: 40, device: {budget_mib: 7100}}]}}}));
    const run = start('session', '--state', s.state, '--plan', config);
    const [, , , ms, to, back] = (await run.line('moenet_offer,')).split(',').map(parseFloat);
    console.log('  ' + ms + ' ms, ' + to + ' Mbit/s to the worker, ' + back + ' back');
    assert.ok(ms > 38 && ms < 60); // timers may fire early
    assert.ok(back > 50 && back < 100);
    assert.ok(to > 2 * back);
    run.kill('SIGTERM');
    assert.equal((await run.done).code, 0);
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    for (const c of open) c.destroy();
    await new Promise(r => proxy.close(r));
  },

  async 'local or internet, and bandwidth limits'() {
    const e = engine('echo'), s = await serve(folder('server')), worker = folder('worker'), id = await enrol(s, worker);
    const rules = (state, ...flags) => run('links', '--state', state, ...flags);
    const seen = async () => {
      let l;
      await until(async () => (l = JSON.parse((await rules(s.state)).match(/^\[[^]*/m)[0]).find(l => l.id === id))?.agreed, 'no class');
      return l;
    };
    // The program reads its rules when it starts.
    let w = work(worker, e), here = s;
    await ready(here, id);
    const first = await seen();
    // A very busy computer needs more than 5 ms. Then both say internet.
    if (first.here === 'private-near' && first.there === 'private-near') assert.deepEqual([first.class, first.formats.prompt], ['local', 'float32']);
    const both = async (reason, text) => {
      const l = await seen(), log = new RegExp('^moenet_link,[0-9a-f]{32},' + text, 'i');
      assert.deepEqual([l.class, l.there], [text.toLowerCase(), reason]);
      await until(() => w.log.some(x => log.test(x)) && here.log.some(x => log.test(x)), 'the same class on both sides');
      assert.ok(![...w.log, ...here.log].some(x => x.startsWith('moenet_link,') && x.includes('127.0')));
    };
    const again = async (state, ...flags) => {
      await rules(state, ...flags);
      w.kill('SIGTERM');
      const r = await w.done;
      assert.equal(r.code, 0, r.log);
      await here.stop();
      here = await serve(s.state, s.port);
      w = work(worker, e);
      await ready(here, id);
    };
    // The worker's owner says internet, and the coordinator can't change that.
    await rules(s.state, '--local', id, '--internet-format', 'int8');
    await again(worker, '--internet', 'all', '--internet-mbps', '50');
    await both('peer', 'Internet');
    assert.equal((await seen()).formats.answer, 'int8');
    // The echo is limited, the way to the worker isn't.
    const l = await link(here, id, e, {timeout_ms: 60_000}), all = Buffer.alloc(12_000_000, 7);
    let n = 0, from, to;
    await new Promise(done => {
      l.p.stdout.on('data', b => {
        // The first part fills buffers.
        if (n < 2_000_000 && n + b.length >= 2_000_000) from = [performance.now(), n + b.length];
        n += b.length;
        to = [performance.now(), n];
        if (n === all.length + greeting.length) done();
      });
      l.p.stdin.end(all);
    });
    assert.equal((await l.done).code, 0);
    const payload = (to[1] - from[1]) * 8 / 1000 / (to[0] - from[0]), line = payload * (16384 + 22 + 52 * 12) / 16384;
    console.log('  limit 50 Mbit/s: ' + payload.toFixed(1) + ' of payload, ' + line.toFixed(1) + ' on the line');
    assert.ok(line < 52.5 && line > 35, line);
    // A full budget doesn't hold up the end. At 1 Mbit/s the rest would take a minute.
    const stop = async mbps => {
      await again(worker, '--internet-mbps', mbps);
      const l = await link(here, id, e, {timeout_ms: 60_000});
      let n = 0;
      l.p.stdout.on('data', b => { n += b.length; });
      l.p.stdin.write(Buffer.alloc(8_000_000));
      await until(() => n > greeting.length, 'an echo');
      await delay(1000);
      const t = performance.now();
      w.kill('SIGTERM');
      assert.equal((await l.done).code, 1);
      const ms = performance.now() - t;
      assert.equal((await w.done).code, 0);
      w = work(worker, e);
      await ready(here, id);
      return ms;
    };
    const free = await stop('auto'), full = await stop('1');
    console.log('  stopped after ' + full.toFixed(0) + ' ms with a full budget, ' + free.toFixed(0) + ' ms without a limit');
    assert.ok(full < free + 300);
    // Without the worker's rule the coordinator's counts.
    await again(worker, '--internet', 'auto', '--internet-mbps', 'auto');
    assert.equal((await seen()).class, 'local');
    for (const bad of [['--internet-mbps', '0'], ['--local', 'x'], ['--internet', '10.0.0.0/40'], ['--color', 'red']])
      assert.equal((await start('links', '--state', worker, ...bad).done).code, 1);
    // A hostile worker: notes out of their order end the connection.
    w.kill('SIGTERM');
    await w.done;
    const m = member(worker);
    for (const bad of [{pong: 7}, {ping: 1}, {view: {class: 'local', reason: 'public-address'}}, {view: {class: 'local', reason: 'peer', note: 'x'}}]) {
      const t = await dial(s, 'moenet-tunnel/3', loginOptions(m));
      t.send({proof: loginProof(t, m), purpose: 'notes'});
      assert.ok((await t.next()).accepted);
      assert.deepEqual(await t.next(), {module: 'class', body: {ping: 0}});
      t.send({module: 'class', body: bad});
      await t.closed();
    }
    assert.equal((await here.list()).workers.length, 1);
    await here.stop();
  },

  async 'a flood of handshakes slows nobody down'() {
    const e = engine('echo'), s = await serve(folder('server')), worker = folder('worker'), moved = folder('worker');
    const id = await enrol(s, worker), other = await enrol(s, moved, 'gpu-2');
    let w = work(worker, e);
    await ready(s, id);
    // A real first message, as anybody can record it.
    const hello = await new Promise(r => {
      const q = createServer(c => c.once('data', b => { c.destroy(); q.close(); r(b); })).listen(0, host, () =>
        tlsConnect({host, port: q.address().port, servername: 'coordinator.moenet.test', ALPNProtocols: ['moenet-enrol/2'],
          minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768'}).on('error', () => {}));
    });
    let on = false, shaken = 0;
    const one = ip => {
      if (!on) return;
      const c = connect({port: s.port, host, localAddress: ip});
      let got = false;
      c.on('error', () => {});
      c.on('connect', () => c.write(hello));
      c.on('data', () => { shaken += !got; got = true; c.resetAndDestroy(); });
      c.on('close', () => setTimeout(one, got ? 0 : 20, ip));
    };
    const flood = () => { on = true; for (let i = 0; i < 32; i++) one('127.0.3.' + (1 + i % 8)); };
    const l = await link(s, id, e, {timeout_ms: 60_000});
    let n = 0, wake = () => {};
    l.p.stdout.on('data', b => { n += b.length; wake(); });
    const have = async want => { while (n < want) await new Promise(r => { wake = r; }); };
    await have(greeting.length);
    const median = async () => {
      const all = [];
      for (let i = 0; i < 400; i++) {
        const t = performance.now(), want = n + 49_152;
        l.p.stdin.write(Buffer.alloc(49_152, 7));
        await have(want);
        all.push(performance.now() - t);
        await delay(3);
      }
      return all.sort((a, b) => a - b)[200];
    };
    const quiet = await median();
    flood();
    const loud = await median(), seconds = 400 * (loud + 3) / 1000;
    console.log('  48 KiB there and back in ' + quiet.toFixed(2) + ' ms, under attack ' + loud.toFixed(2) + ' ms, ' + shaken + ' handshakes');
    assert.ok(shaken < 60 + 25 * seconds, shaken + ' handshakes');
    // A member gets in meanwhile, from its own address or a new one.
    const t = performance.now(), v = work(moved, e);
    await ready(s, other);
    assert.ok(performance.now() - t < 10_000);
    on = false;
    l.p.stdin.end();
    assert.equal((await l.done).code, 0);

    // 64 silent connections take every place for strangers. Members have their own.
    v.kill('SIGTERM');
    w.kill('SIGTERM');
    await Promise.all([v.done, w.done]);
    let hold = true;
    const keep = ip => hold && connect({port: s.port, host, localAddress: ip}).on('error', () => {}).on('close', () => setTimeout(keep, 20, ip));
    for (let i = 0; i < 64; i++) keep('127.0.4.' + (1 + i % 16));
    await delay(500);
    await assert.rejects(dial(s, 'moenet-tunnel/3', {...loginOptions(member(worker)), localAddress: '127.0.5.1'}));
    w = work(worker, e);
    await w.line('moenet_connected,', 3000);
    hold = false;
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
  },

  async 'nobody can ask to join while enrolment is closed'() {
    const s = await serve(folder('server'), 0, null);
    await s.line('moenet_enrolment,closed');
    assert.equal((await s.list()).enrolmentSeconds, 0);
    await refused(joining(s, folder('worker')), /first has to run `moenet-net enrol`/);
    await assert.rejects(dial(s, 'moenet-enrol/2'));
    await assert.rejects(dial(s, 'moenet-enrol/2', {ALPNProtocols: ['moenet-tunnel/3', 'moenet-enrol/2']}));
    await run('enrol', '--state', s.state, '--minutes', '1');
    assert.ok((await s.list()).enrolmentSeconds > 50);
    // Strangers' lines can't hide a real request.
    for (let i = 0; i < 40; i++) await new Promise(r => connect({port: s.port, host, localAddress: '127.0.6.' + (i + 1)}).on('error', () => {}).on('close', r).resume().end('x'));
    await enrol(s, folder('worker'));
    // Nor can one address with many requests.
    for (let i = 0; i < 8; i++) {
      const t = await dial(s, 'moenet-enrol/2', {localAddress: '127.0.7.1'}), id = ask(s, t);
      await until(async () => (await s.list()).pending.some(p => p.id === id), 'no request');
      t.c.destroy();
      await until(async () => !(await s.list()).pending.length, 'the request stayed');
    }
    assert.equal(s.log.filter(l => l.includes(',x,127.0.7.1,')).length, 4);
    await enrol(s, folder('worker'));
    // Closing refuses who still waits.
    const t = await dial(s, 'moenet-enrol/2');
    await s.line('moenet_pending,' + ask(s, t));
    assert.match((await run('enrol', '--state', s.state, '--minutes', '0')), /refused: 1/);
    assert.deepEqual(await t.next(), {});
    assert.equal(await t.next(), null);
    assert.deepEqual((await s.list()).pending, []);
    await refused(joining(s, folder('worker')), /first has to run/);
    await s.stop();
  },

  async 'empty records end a stranger, at the door and while it waits'() {
    const s = await serve(folder('server'));
    for (const waits of [false, true]) {
      const {sock, socket} = await under(s, '127.0.8.1'), t = await dial(s, 'moenet-enrol/2', {socket});
      if (waits) await s.line('moenet_pending,' + ask(s, t));
      let sent = 0;
      // One KiB is 38 records, 32 KiB are about 1,200.
      const all = empty(t.traffic(), waits ? 1 : 0, 4000), ended = new Promise(r => sock.on('close', r));
      for (; sent < all.length && !sock.destroyed; sent += 540) {
        sock.write(all.subarray(sent, sent + 540));
        await delay(2);
      }
      assert.ok(sent < (waits ? 20_000 : 60_000), 'took ' + sent + ' bytes');
      await ended;
      assert.deepEqual((await s.list()).pending, []);
    }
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
    assert.ok(waited > 2500 && waited < 6000, 'silent connections ended after ' + waited);
    for (let i = 0; i < 600; i++) {
      const n = i % 3 ? 60 : 20_000, data = randomBytes(n);
      if (i % 2) data.set([22, 3, 1, n - 5 >> 8, n - 5 & 255]);
      await raw(data, '127.0.1.' + (1 + i % 200));
    }
    // Inside TLS, without a certificate.
    let from = 0;
    for (const data of [Buffer.from([255, 255, 255, 255]), Buffer.from([0, 0, 48, 1]), Buffer.alloc(4), frame('{}'),
      frame({request: {}, signature: ''}), frame('['.repeat(8000)), randomBytes(500)])
      for (const alpn of ['moenet-enrol/2', 'moenet-tunnel/3']) {
        const t = await dial(s, alpn, {localAddress: '127.0.2.' + ++from});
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
  async 'model files in both directions'() {
    const e = engine('echo'), s = await serve(folder('server')), worker = folder('worker');
    const id = await enrol(s, worker), other = folder('other');
    await enrol(s, other, 'gpu-2');
    const models = folder('models'), secret = randomBytes(5_000_000);
    mkdirSync(models);
    const big = randomBytes(100_000_001);
    writeFileSync(join(models, 'big.rad'), big);
    writeFileSync(join(models, 'small.txt'), 'small');
    writeFileSync(join(models, 'private'), secret);
    const model = await run('layout', '--dir', models, '--files', 'big.rad,small.txt');
    const same = dir => {
      assert.equal(sha(readFileSync(join(dir, 'big.rad'))), sha(big));
      assert.deepEqual(readdirSync(dir).sort(), ['big.rad', 'moenet-files.json', 'small.txt']);
    };
    const fetch = (state, to, ...more) => start('fetch', '--state', state, '--model', model, '--to', to, ...more);
    const fails = async (f, text) => {
      const r = await f.done;
      assert.equal(r.code, 1);
      assert.match(r.log, text);
    };
    const size = f => existsSync(f) ? statSync(f).size : 0;

    // From the coordinator, once its owner shares and only for this worker.
    const a = folder('a');
    await fails(fetch(worker, a), /doesn't share this model/);
    assert.deepEqual(readdirSync(a), []);
    const share = (...more) => run('share', '--state', s.state, '--dir', models, '--model', model, ...more);
    await assert.rejects(share('--workers', 'x'), /code/);
    assert.match(await share('--workers', id, '--parts', 'small.txt'), /Sharing 1 files/);
    await fails(fetch(other, a), /doesn't share this model/);
    await fails(fetch(worker, a), /doesn't have or share: big\.rad/);
    assert.match(await share('--workers', id), /Sharing 2 files/);
    // Killed twice on its way.
    let least = 0;
    for (const more of [10_000_000, 30_000_000]) {
      const f = fetch(worker, a);
      const partial = join(a, 'big.rad.partial');
      await until(() => size(partial) > least + more, 'nothing arrives');
      f.kill('SIGKILL');
      await f.done;
      least = size(partial);
      assert.ok(least < big.length && !existsSync(join(a, 'big.rad')));
    }
    let r = await fetch(worker, a, '--verify', 'yes').done;
    assert.equal(r.code, 0, r.log);
    const begin = Number(/big\.rad,(\d+) of/.exec(r.log)[1]);
    assert.ok(begin >= 30, 'began at ' + begin + ' MB');
    same(a);
    assert.equal((await fetch(worker, a).done).code, 0); // nothing left to do
    writeFileSync(join(a, 'big.rad'), 'mine');
    await fails(fetch(worker, a), /another size/);
    assert.equal(readFileSync(join(a, 'big.rad'), 'utf8'), 'mine');

    // From a worker.
    const b = folder('b');
    await fails(fetch(s.state, b, '--worker', '1'.repeat(32)), /unknown worker/);
    let w = work(worker, e);
    await ready(s, id);
    await until(async () => (await fetch(s.state, b, '--worker', id).done).log.includes("owner doesn't share files"), 'no answer');
    w.kill('SIGTERM');
    await w.done;
    w = work(worker, e, '--share', models, '--share-model', model);
    await ready(s, id);
    // A session pauses both directions, unless the owners allow it.
    await run('unshare', '--state', s.state);
    await share('--workers', 'all');
    const session = await link(s, id, e);
    await ready(s, id, 'running');
    const c = folder('c'), d = folder('d');
    const waits = [fetch(s.state, b, '--worker', id), fetch(other, c), fetch(other, d)];
    await delay(3000);
    for (const dir of [b, c, d]) assert.ok(size(join(dir, 'big.rad.partial')) === 0 && !existsSync(join(dir, 'big.rad')));
    await share('--workers', 'all', '--during-sessions', 'yes');
    // Sharing anew ended the connections by the old rule. Both come back, one after the other.
    for (const f of waits.slice(1)) assert.equal((await f.done).code, 0);
    same(c), same(d);
    assert.ok(!existsSync(join(b, 'big.rad')));
    session.p.stdin.end(payload);
    assert.equal((await session.done).code, 0);
    r = await waits[0].done;
    assert.equal(r.code, 0, r.log);
    same(b);

    // A revoked worker gets and gives nothing more.
    const f = fetch(worker, folder('e'));
    await f.line('moenet_file,');
    await s.tell('revoke', id);
    r = await f.done;
    assert.equal(r.code, 1);
    await w.done;
    for (const dir of [a, b, c, d]) assert.ok(!existsSync(join(dir, 'private')));
    await s.stop();
  },
  async 'model files keep to the upload limits'() {
    const e = engine('echo'), worker = folder('worker'), models = folder('models');
    let s = await serve(folder('server'));
    const id = await enrol(s, worker);
    mkdirSync(models);
    writeFileSync(join(models, 'a.rad'), randomBytes(12_000_000));
    const model = await run('layout', '--dir', models, '--files', 'a.rad');
    const share = (...more) => run('share', '--state', s.state, '--dir', models, '--model', model, '--workers', 'all', ...more);
    const give = (...more) => work(worker, e, '--share', models, '--share-model', model, ...more);
    let n = 0;
    const rate = async (state, ...more) => {
      const r = await start('fetch', '--state', state, '--model', model, '--to', folder('to' + n++), ...more).done;
      assert.equal(r.code, 0, r.log);
      return Number(/a\.rad,complete,(\d+) Mbit/.exec(r.log)[1]);
    };
    const limited = (x, who) => {
      console.log('  limit 40 Mbit/s, ' + who + ': ' + x + ' of payload');
      assert.ok(x <= 42 && x > 15, x);
    };
    for (const bad of ['0', '1.5', '100001']) await assert.rejects(share('--max-mbps', bad), /Mbit/);
    await share();
    const free = await rate(worker);
    assert.ok(free > 60, free);
    await share('--max-mbps', '40');
    limited(await rate(worker), 'the files of the coordinator');
    let w = give('--share-max-mbps', '40');
    await ready(s, id);
    limited(await rate(s.state, '--worker', id), 'the files of the worker');
    // The limits for the line count without any for files. They are read at the start.
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    for (const state of [s.state, worker]) await run('links', '--state', state, '--internet', 'all', '--internet-mbps', '40');
    s = await serve(s.state, s.port);
    w = give();
    await ready(s, id);
    await share();
    limited(await rate(worker), 'the line of the coordinator');
    limited(await rate(s.state, '--worker', id), 'the line of the worker');
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
  },
  /** Another 21 ms in each direction. The end of one direction must not end the other. */
  async 'a session over a slow link ends in order'() {
    const s = await serve(folder('far'));
    const way = (a, b) => {
      a.on('data', d => setTimeout(() => b.write(d), 21)).on('end', () => setTimeout(() => b.end(), 21));
      a.on('error', () => b.destroy());
    };
    const relay = createServer({allowHalfOpen: true, noDelay: true}, c => {
      const d = connect({port: s.port, host, allowHalfOpen: true, noDelay: true});
      way(c, d);
      way(d, c);
    }).listen(0, host);
    await new Promise(r => relay.once('listening', r));
    const worker = folder('far-worker'), id = await enrol({...s, port: relay.address().port}, worker);
    const e = engine('echo'), w = work(worker, e);
    for (let i = 0; i < 5; i++) {
      await ready(s, id);
      await echo(s, id, e);
    }
    w.kill('SIGTERM');
    await w.done;
    await s.stop();
    relay.close();
  },
};

try {
  for (const [name, test] of Object.entries(cases)) {
    if (!name.includes(process.env.ONLY ?? '')) continue;
    const t = performance.now();
    const end = new AbortController();
    const late = delay(900_000, null, {signal: end.signal}).then(() => {
      // Under load, the longest case once took 530 s. A case that stands still shows here where.
      const logs = [...running.values()].map(r => r.name + '\n' + r.log.slice(-15).join('\n'));
      assert.fail(name + ' takes too long. Still running:\n' + logs.join('\n\n'));
    });
    late.catch(() => {});
    await Promise.race([test(), late]);
    end.abort();
    console.log('Passed ' + name + ' (' + ((performance.now() - t) / 1000).toFixed(1) + ' s)');
  }
} finally {
  await Promise.all([...children].map(p => new Promise(r => { p.once('close', r); p.kill('SIGKILL'); })));
  rmSync(root, {recursive: true, force: true});
}
