// Workers of the older moenet program move to this one without a new
// approval. The older state is made by that program's own code, over
// loopback, with temporary keys. Then it runs again on the same files.
// node upgrade.mjs MOENET-NET   (Node 24.8 or later, OpenSSL 3)
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {connect, createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';
import {connect as tlsConnect} from 'node:tls';
import {control, joinServer, startServer} from '../../../tools/gpu-registration.mjs';

const exe = resolve(process.argv[2]), host = '127.0.0.1';
const sha = b => createHash('sha256').update(b).digest('hex');
const json = f => JSON.parse(readFileSync(f, 'utf8'));
process.umask(0o077);
const root = mkdtempSync(join(tmpdir(), 'moenet-upgrade-'));
const folder = name => join(root, name);
const children = new Set();
const until = async (ok, label, ms = 30_000) => {
  for (const end = performance.now() + ms; performance.now() < end; await delay(20)) if (await ok()) return;
  throw Error(label);
};
function start(...args) {
  const p = spawn(exe, args, {cwd: root});
  children.add(p);
  const log = [], out = [];
  createInterface({input: p.stderr}).on('line', l => log.push(l));
  p.stdout.on('data', b => out.push(b));
  const done = new Promise(r => p.on('close', code => {
    children.delete(p);
    r({code, out: Buffer.concat(out).toString(), log: log.join('\n')});
  }));
  const line = async (text, ms = 30_000) => {
    const find = () => log.find(l => l.includes(text));
    await until(() => find() || p.exitCode !== null, 'missing ' + text + ' in\n' + log.join('\n'), ms);
    assert.ok(find(), 'missing ' + text + ' in\n' + log.join('\n'));
    return find();
  };
  return {p, log, done, line, async end() { p.kill('SIGTERM'); return done; }};
}
async function run(...args) {
  const r = await start(...args).done;
  if (r.code) throw Error(r.log);
  return r.out.trim();
}
const listener = createServer().listen(0, host);
await new Promise(r => listener.once('listening', r));
const {port} = listener.address();
await new Promise(r => listener.close(r));

const state = folder('server');
async function serve(...more) {
  const s = start('serve', '--state', state, '--listen', host + ':' + port, ...more);
  await s.line('moenet_listening,');
  return {...s, list: async () => JSON.parse(await run('list', '--state', state)),
    async stop() { await run('stop', '--state', state); const r = await s.done; assert.equal(r.code, 0, r.log); }};
}
// The engine stand-in of the other suite.
const plan = folder('plan.json');
writeFileSync(plan, '{"mode":"echo"}');
for (const command of ['prefill', 'probe', 'version', 'serve']) cpSync(new URL('engine.cjs', import.meta.url), join(root, command));
cpSync(new URL('../../transport/tests/mock-worker.cjs', import.meta.url), join(root, 'mock.cjs'));
const work = dir => start('work', '--state', dir, '--exe', process.execPath, '--exe-sha256', sha(readFileSync(process.execPath)),
  '--plan', plan, '--plan-sha256', sha(readFileSync(plan)));
const member = async (s, name) => (await s.list()).workers.find(w => w.name === name);
const online = (s, name) => until(async () => (await member(s, name))?.status === 'ready', name + ' never became ready');

/** All files of the older program, with their times. */
function older(dir) {
  const all = {};
  (function walk(d, rel) {
    for (const f of readdirSync(d)) {
      const path = join(d, f), m = statSync(path);
      if (f === 'enrolment-2') continue;
      if (m.isDirectory()) walk(path, rel + f + '/');
      else if (m.isFile()) all[rel + f] = [sha(readFileSync(path)), m.mtimeMs, m.mode];
    }
  })(dir, '');
  return all;
}

// ---------------------------------------------------------- the older program
const quiet = {log() {}};
const models = folder('models');
mkdirSync(models);
async function oldServer() {
  return startServer({state, bind: host, port, 'model-dir': models}, {...quiet,
    async sendFiles() { return {transferredBytes: 0, reusedBytes: 0}; }});
}
const syncing = {...quiet, async receiveFiles() { return {transferredBytes: 0, reusedBytes: 0}; }};
const sync = dir => joinServer({state: dir, 'sync-only': true}, syncing);
const names = ['a', 'b', 'c', 'cut', 'mute', 'revoked', 'later', 'expired', 'twin', 'shut'], ids = {};
let old = await oldServer();
for (const name of names) {
  const job = joinServer({state: folder(name), join: host, port, pin: old.pin, hostname: 'gpu-' + name, 'linux-devices': 'Vulkan0,Vulkan1',
    'model-dir': models, 'enroll-only': true}, quiet);
  job.catch(() => {});
  await until(async () => {
    ids[name] = (await control(state, {command: 'list'})).pending.find(w => w.hostname === 'gpu-' + name)?.id;
    return ids[name];
  }, 'no request');
  await control(state, {command: 'approve', id: ids[name]});
  await job;
}
const before = {};
for (const name of names) cpSync(folder(name), folder('copy-' + name), {recursive: true});
await control(state, {command: 'revoke', id: ids.revoked});
await sync(folder('a'));

const tests = {
  async 'nothing happens while the older coordinator runs'() {
    const was = [older(state), older(folder('a'))];
    const w = work(folder('a'));
    await w.line("doesn't take this worker's older enrolment over. It may still run the older program");
    assert.equal((await w.end()).code, 0);
    const s = await start('serve', '--state', state, '--listen', host + ':' + port).done;
    assert.equal(s.code, 1);
    assert.match(s.log, /port is in use. If the older moenet program still runs, end it first/);
    assert.deepEqual([older(state), older(folder('a'))], was);
    await sync(folder('a'));
    await old.close();
    expire('expired');
    Object.assign(before, {state: older(state)});
    for (const name of names) before[name] = older(folder(name));
  },

  async 'the owner can switch it off'() {
    const s = await serve('--upgrade', 'no');
    const w = work(folder('a'));
    await w.line('its owner switched this off');
    await w.end();
    assert.equal(s.log.some(l => l.startsWith('moenet_upgrades')), false);
    assert.deepEqual((await s.list()).workers, []);
    await s.stop();
  },

  async 'after a denial nobody moves without a yes'() {
    const other = folder('denied');
    cpSync(state, other, {recursive: true});
    const begin = async () => {
      const s = start('serve', '--state', other, '--listen', host + ':' + port);
      await s.line('moenet_listening,');
      return s;
    };
    const list = async () => JSON.parse(await run('list', '--state', other)).older.map(w => w.status);
    let s = await begin();
    assert.deepEqual(new Set(await list()), new Set(['can move']));
    await run('enrol', '--state', other, '--minutes', '5');
    const j = start('join', '--state', folder('stranger'), '--server', host + ':' + port, '--pin', (await s.line('moenet_pin,')).split(',')[1], '--name', 'somebody');
    const id = (await j.line('moenet_code,')).split(',')[1].slice(0, 32);
    await s.line('moenet_pending,' + id);
    await run('approve', '--state', other, '--worker', ids.a);
    assert.ok((await list()).includes('approved'));
    assert.match(await run('deny', '--state', other, '--worker', id), /none of them moves without your yes/);
    await j.done;
    for (let i = 0; i < 2; i++) {
      assert.deepEqual(new Set(await list()), new Set(['needs approval']));
      const w = work(folder('a'));
      await w.line('has to approve this worker first, under its older code ' + ids.a);
      await w.end();
      await run('stop', '--state', other);
      assert.equal((await s.done).code, 0);
      if (!i) s = await begin();
    }
  },

  async 'a worker moves once, keeps its name and logs in with its new key only'() {
    const s = await serve();
    await s.line('moenet_upgrades,8 workers');
    const w = work(folder('a'));
    await w.line('moenet_upgraded,' + ids.a);
    await online(s, 'gpu-a');
    const m = await member(s, 'gpu-a');
    assert.deepEqual([m.upgraded.from, m.upgraded.code, m.devices], ['P-256', ids.a, ['Vulkan0', 'Vulkan1']]);
    assert.match(m.upgraded.on, /^\d{4}-\d\d-\d\d$/);
    await w.end();
    const again = work(folder('a'));
    await online(s, 'gpu-a');
    assert.equal(again.log.some(l => l.startsWith('moenet_upgraded')), false);
    await again.end();

    // A copy of the old key, or a reinstalled worker.
    const copy = await work(folder('copy-a')).done;
    assert.equal(copy.code, 1);
    assert.match(copy.log, /another key already took .* If you didn't reinstall this worker, somebody has a copy/s);
    await s.line("If its owner didn't reinstall this worker");
    assert.equal((await s.list()).workers.length, 1);
    await s.stop();
  },

  async 'an old certificate opens nothing else'() {
    const s = await serve('--upgrade', 'yes');
    await run('enrol', '--state', state, '--minutes', '5');
    const tls = name => ({key: readFileSync(join(folder(name), 'worker-tls/linux.key')), cert: readFileSync(join(folder(name), 'worker-tls/linux.crt'))});
    const talk = (alpn, more) => new Promise(r => {
      const c = tlsConnect({host, port, servername: 'coordinator.moenet.test', ALPNProtocols: [alpn], rejectUnauthorized: false,
        minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768', ...more});
      let open = false;
      c.on('secureConnect', () => { open = c.alpnProtocol; c.write(Buffer.from([0, 0, 0, 2, 0x7b, 0x7d])); });
      c.on('data', () => r('data')).on('error', e => r(e.code ?? e.message)).on('close', () => r('closed ' + open));
    });
    assert.notEqual(await talk('moenet-tunnel/3', tls('b')), 'data');
    assert.notEqual(await talk('moenet-enrol/2', tls('b')), 'data');
    for (const alpn of ['moenet-worker/1', 'moenet-enroll/1']) assert.match(await talk(alpn, tls('b')), /ALERT|ALPN/i);
    // The upgrade itself: no certificate, a stranger's, another key exchange,
    // and a valid one that sends nonsense.
    await delay(1000);
    assert.notEqual(await talk('moenet-upgrade/1', {}), 'data');
    assert.notEqual(await talk('moenet-upgrade/1', {key: readFileSync(join(state, 'authority/coordinator.key')),
      cert: readFileSync(join(state, 'authority/coordinator.crt'))}), 'data');
    await delay(1000);
    assert.match(await talk('moenet-upgrade/1', {...tls('b'), ecdhCurve: 'X25519'}), /ALERT|HANDSHAKE/i);
    assert.match(await talk('moenet-upgrade/1', tls('b')), /^closed moenet-upgrade|RESET/);
    await s.line('invalid control message');
    assert.equal((await s.list()).workers.length, 1);
    await s.stop();
  },

  async 'no upgrade for revoked or expired workers'() {
    const s = await serve();
    for (const name of ['revoked', 'copy-revoked']) {
      const w = work(folder(name));
      await w.line('moenet_offline,');
      await w.end();
    }
    const w = await work(folder('expired')).done;
    assert.equal(w.code, 1);
    assert.match(w.log, /cannot take this worker's older enrolment over: .*Enrol it with `join`/);
    assert.equal((await s.list()).workers.length, 1);
    await s.stop();
  },

  async 'a connection may break at any point'() {
    const s = await serve();
    // All bytes of the answers, in steps.
    let limit = 0, done = false, mute = false;
    const proxy = createServer(c => {
      const t = connect(port, host);
      let left = limit, answers = 0;
      const end = () => { c.destroy(); t.destroy(); };
      c.on('data', b => mute && answers > 8000 ? end() : t.write(b)).on('close', end).on('error', end);
      t.on('data', b => {
        answers += b.length;
        c.write(b.subarray(0, left));
        left -= b.length;
        if (left <= 0) setTimeout(end, 50);
      }).on('close', end).on('error', end);
    }).listen(0, host);
    await new Promise(r => proxy.once('listening', r));
    for (const name of ['cut', 'mute']) {
      const file = join(folder(name), 'enrollment.json');
      writeFileSync(file, JSON.stringify({...json(file), port: proxy.address().port}));
    }
    const saved = name => existsSync(join(folder(name), 'enrolment-2', 'member.json'));
    for (limit = 1000; !done; limit += 1200) {
      assert.ok(limit < 60_000, 'never finished');
      const w = work(folder('cut'));
      await until(() => w.log.some(l => /^moenet_(offline|upgraded|online|connected)/.test(l)), 'nothing happened\n' + w.log.join('\n'));
      await delay(100);
      const m = (await s.list()).workers.filter(m => m.name === 'gpu-cut');
      assert.ok(m.length <= 1);
      // The coordinator never has somebody who hasn't saved.
      assert.ok(!m.length || saved('cut'));
      done = m.length === 1;
      await w.end();
      await delay(600); // one address may shake hands twice a second
    }
    limit = Infinity;
    const w = work(folder('cut'));
    await online(s, 'gpu-cut');
    await w.end();
    // The coordinator never hears that the worker has saved. The same program
    // finds out at its login and starts again.
    mute = true;
    const m = work(folder('mute'));
    await m.line('moenet_offline,');
    assert.ok(saved('mute'));
    assert.equal(await member(s, 'gpu-mute'), undefined);
    mute = false;
    await m.line("the coordinator doesn't know this worker");
    await m.line('moenet_upgraded,' + ids.mute);
    await online(s, 'gpu-mute');
    await m.end();
    proxy.close();
    await s.stop();
  },

  async 'saved by the worker only: it starts again with the same key'() {
    const s = await serve();
    const w = work(folder('b'));
    await online(s, 'gpu-b');
    await w.end();
    const id = (await member(s, 'gpu-b')).id;
    await s.stop();
    // As if the coordinator had lost power before its file was written.
    rmSync(join(state, 'enrolment-2', 'workers', id + '.json'));
    const t = await serve(), v = work(folder('b'));
    await v.line('moenet_upgraded,' + ids.b);
    await online(t, 'gpu-b');
    assert.equal((await member(t, 'gpu-b')).id, id);
    await v.end();
    await t.stop();
  },

  async 'a revocation in the older program counts here too, a missing file does not'() {
    const s = await serve();
    const record = join(state, 'workers', ids.later + '.json'), was = readFileSync(record);
    let w = work(folder('later'));
    await online(s, 'gpu-later');
    const moved = (await member(s, 'gpu-later')).id;
    await w.end();
    renameSync(record, record + '.gone');
    w = work(folder('later'));
    await online(s, 'gpu-later');
    await w.end();
    renameSync(record + '.gone', record);
    // Unreadable: not now, but not revoked either.
    writeFileSync(record, '{');
    w = work(folder('later'));
    await s.line("cannot read this worker's older record");
    await w.end();
    assert.ok(await member(s, 'gpu-later'));
    writeFileSync(record, JSON.stringify({request: JSON.parse(was).request, revoked: true}));
    const r = await work(folder('later')).done;
    assert.equal(r.code, 1);
    assert.match(r.log, /revoked/);
    assert.equal(await member(s, 'gpu-later'), undefined); // `list` has no revoked workers
    assert.equal(json(join(state, 'enrolment-2', 'workers', moved + '.json')).upgraded.code, ids.later);
    // For good, also if the older file comes back.
    writeFileSync(record, was);
    const again = await work(folder('copy-later')).done;
    assert.equal(again.code, 1);
    assert.match(again.log, /another key already took/);
    await s.stop();
    before.state = older(state);
  },

  async 'the older program still works with its files, and then this one again'() {
    for (const name of names.filter(n => !['cut', 'mute', 'expired'].includes(n))) assert.deepEqual(older(folder(name)), before[name], name);
    assert.deepEqual(older(state), before.state);
    old = await oldServer();
    await sync(folder('a'));
    await sync(folder('c'));
    await old.close();
    const s = await serve(), w = work(folder('a')), c = work(folder('c'));
    await online(s, 'gpu-a');
    // gpu-later moved here and was revoked. This could be the same person.
    await c.line('has to approve this worker first, under its older code ' + ids.c);
    assert.equal(await member(s, 'gpu-c'), undefined);
    await run('approve', '--state', state, '--worker', ids.c);
    await c.line('moenet_upgraded,' + ids.c);
    await online(s, 'gpu-c');
    await w.end();
    await c.end();
    await s.stop();
  },

  async 'somebody who was revoked here does not come back with an old key'() {
    const s = await serve();
    const status = async name => (await s.list()).older.find(w => w.name === 'gpu-' + name)?.status;
    assert.deepEqual([await status('twin'), await status('shut')], ['needs approval', 'needs approval']);
    // Joins again in a new folder, although its old approval is still valid.
    await run('enrol', '--state', state, '--minutes', '5');
    const enrol = async (dir, name) => {
      const j = start('join', '--state', folder(dir), '--server', host + ':' + port, '--pin', (await s.line('moenet_pin,')).split(',')[1], '--name', name);
      const id = (await j.line('moenet_code,')).split(',')[1].slice(0, 32);
      await s.line('moenet_pending,' + id);
      return {id, done: j.done};
    };
    const tell = (command, id) => run(command, '--state', state, '--worker', id);
    const j = await enrol('new-twin', 'gpu-twin');
    await tell('approve', j.id);
    assert.equal((await j.done).code, 0);
    // Whoever gets a no could have an older approval. The owner learns that.
    const d = await enrol('other', 'somebody');
    assert.match(await tell('deny', d.id), new RegExp(`${ids.twin} gpu-twin`));
    await d.done;
    // From now on nobody moves by themselves, whatever name they use.
    await tell('approve', ids.shut);
    assert.equal(await status('shut'), 'approved');
    const said = await tell('revoke', j.id);
    for (const text of [ids.twin, ids.shut, 'without your yes']) assert.ok(said.includes(text), said);
    assert.deepEqual([await status('twin'), await status('shut')], ['needs approval', 'needs approval']);
    const refused = async (s, name) => {
      const w = work(folder(name));
      await w.line("owner has to approve this worker first, under its older code " + ids[name]);
      await s.line(`moenet_older,${ids[name]},gpu-${name},waits for your yes`);
      await w.end();
      assert.equal(await member(s, 'gpu-' + name), undefined);
    };
    await refused(s, 'twin');
    await refused(s, 'shut');
    // Shut out for good. The last other record can't be read just then.
    const record = join(state, 'workers', ids.twin + '.json'), was = readFileSync(record), files = older(state);
    writeFileSync(record, '{');
    assert.match(await tell('revoke', ids.shut), /can't move here any more/);
    assert.equal((await s.list()).upgrades, true);
    writeFileSync(record, was);
    const w = await work(folder('shut')).done;
    assert.equal(w.code, 1);
    assert.match(w.log, /revoked this worker/);
    await assert.rejects(tell('approve', ids.shut), /was revoked/);
    await s.stop();
    const t = await serve();
    await refused(t, 'twin');
    assert.deepEqual((await t.list()).older.map(w => w.name), ['gpu-twin']);
    assert.equal((await work(folder('shut')).done).code, 1);
    // It is another machine, says the owner.
    await run('approve', '--state', state, '--worker', ids.twin);
    const v = work(folder('twin'));
    await v.line('moenet_upgraded,' + ids.twin);
    await online(t, 'gpu-twin');
    await v.end();
    await assert.rejects(run('revoke', '--state', state, '--worker', ids.twin), /has moved already/);
    assert.deepEqual(Object.keys(older(state)), Object.keys(files));
    await t.stop();
  },

  async 'the way closes when everybody has moved'() {
    const s = await serve();
    assert.equal(s.log.some(l => l.startsWith('moenet_upgrades')), false);
    const w = work(folder('copy-c'));
    await w.line('every worker has moved');
    await w.end();
    await s.stop();
  },
};

/** The same key with a certificate that ended yesterday. */
function expire(name) {
  const dir = folder('issue'), day = n => new Date(Date.now() + n * 864e5).toISOString().replace(/[-:T]|\..*/g, '').slice(2) + 'Z';
  mkdirSync(dir);
  writeFileSync(join(dir, 'index'), '');
  writeFileSync(join(dir, 'serial'), '77');
  writeFileSync(join(dir, 'cnf'), `[ca]\ndefault_ca=d\n[d]\ndatabase=${dir}/index\nserial=${dir}/serial\nnew_certs_dir=${dir}\ndefault_md=sha256\n` +
    'policy=p\nx509_extensions=e\n[p]\ncommonName=supplied\n[e]\nbasicConstraints=critical,CA:false\nsubjectAltName=DNS:linux.moenet.test\n[req]\ndistinguished_name=n\n[n]\n');
  const ssl = (...args) => execFileSync('openssl', args, {stdio: 'pipe'});
  const tls = join(folder(name), 'worker-tls'), authority = join(state, 'authority');
  ssl('req', '-new', '-config', dir + '/cnf', '-key', tls + '/linux.key', '-subj', '/CN=linux.moenet.test', '-out', dir + '/csr');
  ssl('ca', '-batch', '-notext', '-config', dir + '/cnf', '-cert', authority + '/ca.crt', '-keyfile', authority + '/ca.key', '-in', dir + '/csr',
    '-startdate', day(-30), '-enddate', day(-1), '-out', dir + '/crt');
  const pem = readFileSync(dir + '/crt', 'utf8'), record = join(state, 'workers', ids[name] + '.json'), r = json(record);
  r.response.linux = pem;
  writeFileSync(record, JSON.stringify(r));
  writeFileSync(tls + '/linux.crt', pem);
}

let code = 0;
try {
  for (const [name, test] of Object.entries(tests)) {
    await test();
    console.log('ok ' + name);
  }
  console.log('upgrade tests passed');
} catch (e) {
  console.error(e);
  code = 1;
} finally {
  for (const p of children) p.kill('SIGKILL');
  await old.close().catch(() => {});
  rmSync(root, {recursive: true, force: true});
}
process.exit(code);
