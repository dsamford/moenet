// What a session does when links and workers fail, with 1 to 5 workers: the real
// controller programs, over simulated links, with a client that asks again and
// again. Needs faults-net.sh beside it. By default with the stand-in engine.
//   node faults.mjs MOENET-NET FOLDER [CONFIG.json]
// WORKERS=3, ONLY='cut,away' chooses cases, RESULT=FILE gets one JSON line each.
// CONFIG: {engine: {file, sha256}, offers: [one per worker, and a spare one], session, prompt: [ids], cap,
//          reuse: true keeps one session for all cases, slow: factor for the time limits, load_s}
// Cards must never lose their engine in the middle of a batch. So with a CONFIG, nothing is killed but the coordinator's `serve`.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync, appendFileSync} from 'node:fs';
import http from 'node:http';
import {join, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {setTimeout as delay} from 'node:timers/promises';

const net = resolve(process.argv[2]), shaper = resolve(process.argv[3]), N = Number(process.env.WORKERS ?? 2);
const cfg = process.argv[4] && JSON.parse(readFileSync(process.argv[4]));
const root = join(shaper, 'run-' + N);
rmSync(root, {recursive: true, force: true});
mkdirSync(root, {recursive: true});
const sha = b => createHash('sha256').update(b).digest('hex');
const now = () => performance.now();
const say = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const save = (name, v) => { const f = join(root, name); writeFileSync(f, JSON.stringify(v), {mode: 0o600}); return f; };

const children = new Set();
let files = 0;
function start(args, label = args[0]) {
  const p = spawn(net, args, {cwd: root}), log = [], file = join(root, `${files++}-${label}.log`);
  children.add(p);
  let out = '';
  p.stdin.on('error', () => {});
  p.stdout.on('data', b => { out += b; });
  createInterface({input: p.stderr}).on('line', l => { log.push(l); appendFileSync(file, `${new Date().toISOString().slice(11, 23)} ${l}\n`); });
  const done = new Promise(r => p.on('close', (code, signal) => { children.delete(p); r({code, signal, out, log: log.join('\n')}); }));
  const line = async (text, ms = 60_000, from = 0) => {
    for (const end = now() + ms; now() < end; await delay(20)) {
      const l = log.slice(from).find(l => l.startsWith(text));
      if (l !== undefined) return l.slice(text.length);
      if (p.exitCode !== null || p.signalCode) break;
    }
    throw Error(`missing ${text} in ${label}\n${log.slice(-15).join('\n')}`);
  };
  return {p, log, done, line, label, kill: s => p.kill(s)};
}
const run = async (...a) => { const r = await start(a, 'cmd').done; if (r.code) throw Error(r.log); return r.out.trim(); };
const until = async (ok, why, ms) => { for (const end = now() + ms; now() < end; await delay(50)) if (await ok()) return; throw Error(why); };

// The network. Worker i reaches the coordinator at 10.9.0.(10+i), and each direction has a line of its own.
const PORT = 18490, USUAL = {delay: 10, jitter: 0, loss: 0, up: 265, down: 265};
let requests = 0;
async function shell(text) {
  const f = join(shaper, `n${N}-${requests++}.req`);
  writeFileSync(f + '.tmp', text, {mode: 0o644});
  renameSync(f + '.tmp', f);
  for (const end = now() + 20_000; now() < end; await delay(10)) {
    if (existsSync(f + '.done')) return;
    if (existsSync(f + '.failed')) throw Error(readFileSync(f + '.out', 'utf8'));
  }
  throw Error('nobody runs the network scripts');
}
const netem = l => mbps => `delay ${l.delay}ms ${l.jitter ? l.jitter + 'ms' : ''} ${l.loss ? `loss ${l.loss}%` : ''} rate ${mbps}mbit limit 100000`;
const bands = i => [2 * i + 1, 2 * i + 2];
function shape(i, change = {}) {
  const l = {...USUAL, ...change}, [up, down] = bands(i);
  return shell([[up, l.up], [down, l.down]].map(([b, m]) => `tc qdisc change dev lo parent 1:${b.toString(16)} handle ${100 + b}: netem ${netem(l)(m)}`).join('\n'));
}
async function network(count) {
  const out = ['tc qdisc del dev lo root 2>/dev/null || true', `tc qdisc add dev lo root handle 1: prio bands 16 priomap ${Array(16).fill(15).join(' ')}`];
  for (let i = 0; i < count; i++) {
    out.push(`ip addr add 10.9.0.${10 + i}/32 dev lo 2>/dev/null || true`);
    for (const [n, b] of bands(i).entries()) out.push(`tc qdisc add dev lo parent 1:${b.toString(16)} handle ${100 + b}: netem ${netem(USUAL)(265)}`,
      `tc filter add dev lo parent 1: protocol ip prio 1 u32 match ip dst 10.9.0.${10 + i}/32 match ip ${n ? 'sport' : 'dport'} ${PORT} 0xffff flowid 1:${b.toString(16)}`);
  }
  await shell(out.join('\n'));
}
/** What happens to the packets of some workers: {0: 'drop', 2: 'reject'}. A rejected connection ends at once at both ends,
 * because the resets pass. A silent link loses those too. */
const block = what => {
  const rules = Object.entries(what).flatMap(([i, v]) => ['dport', 'sport'].map(port => `ip daddr 10.9.0.${10 + Number(i)} tcp ${port} ${PORT} ${v === 'drop' ? 'drop' : 'reject with tcp reset'}`));
  const table = `table ip m { chain x { type filter hook input priority 0;\n${rules.some(r => r.endsWith('drop')) ? '' : 'tcp flags rst accept\n'}${rules.join('\n')}\n}\n}\n`;
  // One transaction, so that no packet gets through in between.
  return shell(`nft -f - <<X\ntable ip m\ndelete table ip m\n${rules.length ? table : ''}X\n`);
};

// The stand-in's world: a coordinator with room for one Flash layer, and workers that only all together have room for the other 35.
function standin() {
  writeFileSync(join(root, 'package.json'), JSON.stringify({type: 'commonjs'}));
  for (const c of ['prefill', 'probe', 'reach', 'version', 'serve']) copyFileSync(new URL('engine.cjs', import.meta.url), join(root, c));
  const cards = Array.from({length: N + 2}, (_, i) => ({backend: 'hip', product: 'Test card', pci: `0000:0${i}:00.0`, free: 80 * 2 ** 30, attention: ['exact']}));
  save('cards.json', {session: 2, cards, slow_ms: 2, load_ms: 4000});
  const shards = [1, 2, 3].map(i => { const f = join(root, 'shard-' + i), t = 'synthetic Flash ' + i; writeFileSync(f, t); return {file: f, sha256: sha(t)}; });
  const engine = {file: process.execPath, sha256: sha(readFileSync(process.execPath))}, layer_ms = {prompt: 0.8, answer: 0.6};
  const device = (index, layers) => ({backend: 'hip', product: 'Test card', pci: cards[index].pci, index, budget_mib: 1024 + 1700 * layers});
  return {engine, load_s: 4, cap: 40, prompt: Array.from({length: 512}, (_, i) => i), offers: cards.slice(0, -1).map((_, i) =>
    ({family: 'flash', model: shards, device: device(i, Math.ceil(35 / N)), capacity: 65536, available_mib: 8192, tile_rows: 64, skip_selftest: true, layer_ms})),
  session: {network: 'wan', skip_selftest: true, timeout_ms: 600_000, layer_ms,
    serve: {plan: {family: 'flash', capacity: 32768, shards, tokens: [], logits: true, stages: [{first: 0, end: 52, device: device(N + 1, 5)}]}}}};
}
const world = cfg ?? standin(), slow = world.slow ?? 1, load = world.load_s ?? 60, HTTP = 8600;

/** One request. `began(tokens so far)` is called for each piece. */
function ask({began, patience = 120_000} = {}) {
  return new Promise(done => {
    const body = JSON.stringify({prompt: world.prompt, max_tokens: world.cap, temperature: 0, return_token_ids: true, stream: true}), t0 = now(), ids = [];
    let error, first, rest = '', plain = '', over = false;
    const end = e => { if (over) return; over = true; clearTimeout(timer); q.destroy(); done({ids, first, error: e ?? error, ms: now() - t0}); };
    const q = http.request({host: '127.0.0.1', port: HTTP, method: 'POST', path: '/v1/completions', agent: false, headers: {'content-type': 'application/json', 'content-length': Buffer.byteLength(body)}}, r => {
      r.on('data', b => {
        if (r.statusCode !== 200) { plain += b; return; }
        rest += b;
        for (let n; (n = rest.indexOf('\n')) >= 0; rest = rest.slice(n + 1)) {
          const l = rest.slice(0, n);
          if (!l.startsWith('data: {')) continue;
          const j = JSON.parse(l.slice(6));
          if (j.error) error = `${j.error.message} (in the stream)`;
          for (const c of j.choices ?? []) ids.push(...c.token_ids ?? []);
        }
        if (ids.length) first ??= now() - t0;
        began?.(ids.length);
      });
      r.on('end', () => { let m = plain; try { m = JSON.parse(plain).error.message; } catch {} end(r.statusCode === 200 ? undefined : `${r.statusCode} ${m}`); });
      r.on('error', () => end('the connection ended'));
    });
    const timer = setTimeout(() => end(`no answer in ${patience / 1000} s`), patience);
    q.on('error', e => end(e.code === 'ECONNREFUSED' ? 'no service' : e.code ?? e.message));
    q.end(body);
  });
}

const S = join(root, 'server');
let server, session, reference, usual;
const workers = [];
async function serve() {
  server = start(['serve', '--state', S, '--listen', '0.0.0.0:' + PORT]);
  await server.line('moenet_listening,');
}
const list = async () => JSON.parse(await run('list', '--state', S)).workers;
const online = async w => ['ready', 'running'].includes((await list()).find(x => x.id === w.id)?.status);
const ready = w => until(() => online(w), 'worker never ready', 60_000);
const work = w => { w.run = start(['work', '--state', w.state, '--offer', w.offer], 'work-' + w.i); w.all.push(w.run); };
/** How often a model was loaded so far. */
const loads = () => workers.flatMap(w => w.all).flatMap(r => r.log).filter(l => l.startsWith('admission_and_load_ns')).length;
/** The workers in the present chain, in order. */
const chain = () => {
  const at = session.log.findLastIndex(l => l.startsWith('moenet_estimate,')), ranges = [];
  for (let i = at - 1; i >= 0 && /^moenet_(range|format|attention)/.test(session.log[i]); i--) if (session.log[i].startsWith('moenet_range,')) ranges.push(session.log[i].split(','));
  return ranges.sort((a, b) => a[2] - b[2]).map(r => workers.find(w => w.id === r[1]));
};
async function begin() {
  const f = save(`session-${files}.json`, {engine: world.engine, required: [], ...world.session, serve: {...world.session.serve, listen: '127.0.0.1:' + HTTP}});
  session = start(['session', '--state', S, '--plan', f]);
}
async function finish() {
  if (!session) return;
  session.kill('SIGTERM');
  const r = await session.done;
  session = undefined;
  if (r.code) say('  the session ended with code', r.code, r.log.split('\n').slice(-3).join(' | '));
}
const correct = r => !r.error && JSON.stringify(r.ids) === JSON.stringify(reference);

let bad = 0;
const note = row => { if (process.env.RESULT) appendFileSync(process.env.RESULT, JSON.stringify(row) + '\n'); };
/** Asks until an answer is right again. Returns when, and what the client saw. */
async function recover(t0, every, limit) {
  const seen = [];
  for (;;) {
    const r = await ask();
    if (correct(r)) return {s: (now() - t0) / 1000, seen};
    seen.push(r.error ?? 'WRONG TOKENS');
    if (now() - t0 > limit * 1000) return {seen};
    await delay(every);
  }
}
const short = seen => { const c = new Map(); for (const s of seen) c.set(s, (c.get(s) ?? 0) + 1); return [...c].map(([s, n]) => n > 1 ? `${n}x ${s}` : s).join('; ') || 'nothing'; };
/**
 * One fault. `when`: 'idle', 'prompt' or 'answer'. `hit` makes it, and may heal it later.
 * `limit`: seconds until the next right answer. `errors`: how many failed requests are fine. `reload`: how many models may be loaded again.
 */
async function fault(name, {when = 'answer', hit, limit, errors = 99, reload = 0, every = 1000}) {
  const before = loads(), old = chain().map(w => w.i);
  let t0, first, hurt;
  const go = () => { t0 ??= now(); hurt ??= hit(); };
  if (when === 'idle') { go(); await delay(300); }
  else {
    if (when === 'prompt') setTimeout(go, usual.first / 3);
    first = await ask({began: n => { if (when === 'answer' && n >= 5) go(); }});
    go();
  }
  const most = limit * slow + 2 * usual.ms / 1000;
  const whole = first && correct(first), r = whole ? {s: first.ms / 1000, seen: []} : await recover(t0, every, most + 60);
  const seen = [...first && !whole ? [first.error ?? 'WRONG TOKENS'] : [], ...r.seen];
  await hurt;
  const loaded = loads() - before, ok = r.s !== undefined && !seen.includes('WRONG TOKENS') && seen.length <= errors && r.s <= most && loaded <= reload;
  bad += !ok;
  const row = {workers: N, fault: name, when, ok, limit_s: Number(most.toFixed(1)), seconds: r.s && Number(r.s.toFixed(1)), uninterrupted: !!whole, failed_after_s: first && !whole ? Number((first.ms / 1000).toFixed(1)) : undefined,
    client: short(seen), loaded, before: old.join('-'), after: chain().map(w => w.i).join('-')};
  note(row);
  say(ok ? 'ok  ' : 'FAIL', `${name}, ${when}: ${whole ? 'the answer went on' : `right again after ${row.seconds ?? 'never'} s`} (limit ${row.limit_s} s), client: ${row.client}, ${loaded} loaded, chain ${row.before} -> ${row.after}`);
  return row;
}

const middle = () => chain()[Math.floor(chain().length / 2)], other = w => chain().find(x => x !== w);
const held = async (ws, what, ms) => { await block(Object.fromEntries(ws.map(w => [w.i, what]))); await delay(ms); await block({}); };
const cut = (ws, ms = 200) => held(ws, 'reject', ms), silent = (ws, ms) => held(ws, 'drop', ms);
const R = load + 15;
const cases = {
  async cut() { for (const when of ['idle', 'prompt', 'answer']) { const w = middle(); await fault('a link is cut and back at once', {when, hit: () => cut([w]), limit: 10, errors: when === 'idle' ? 0 : 1}); } },
  async gap() { const w = middle(); await fault('a link is silent for 10 s', {hit: () => silent([w], 10_000), limit: 25, errors: 0}); },
  async silent() { for (const when of ['prompt', 'answer']) { const w = middle(); await fault('a link is silent for 35 s', {when, hit: () => silent([w], 35_000), limit: 50}); } },
  async outage() { const w = middle(); await fault('a link is cut for 15 s', {hit: () => cut([w], 15_000), limit: 30}); },
  async restart() { const w = middle(); await fault('a worker is started again', {hit: async () => { w.run.kill('SIGTERM'); await w.run.done; work(w); }, limit: 15 + R, reload: 1}); },
  async crash() { if (cfg) return; const w = middle(); await fault("a worker's controller crashes and is started again", {hit: async () => { w.run.kill('SIGKILL'); await w.run.done; work(w); }, limit: 15 + R, reload: 1}); },
  async away() {
    const w = middle();
    await fault('a worker stays away, a spare one is there', {hit: () => block({[w.i]: 'reject'}), limit: 50 + R, reload: N + 1});
    await fault('it joins again while an answer runs', {hit: () => block({}), limit: 5, errors: 0});
    await ready(w);
  },
  async vanished() { const w = middle(); await fault('a worker stays silent, a spare one is there', {hit: () => block({[w.i]: 'drop'}), limit: 75 + R, reload: N + 1}); await block({}); await ready(w); },
  async hasty() { const w = middle(); await fault('a worker stays away, and a client asks 5 times a second', {every: 200, hit: () => block({[w.i]: 'reject'}), limit: 50 + R, reload: N + 1}); await block({}); await ready(w); },
  async two() {
    if (N < 2) return;
    let w = middle(), v = other(w);
    await fault('two links are cut and back at once', {hit: () => cut([w, v]), limit: 15});
    w = middle(); v = other(w);
    await fault('two links are silent for 35 s', {hit: () => silent([w, v], 35_000), limit: 55});
  },
  async second() {
    if (N < 2) return;
    const w = middle(), v = other(w), from = session.log.length;
    await fault('one stays away, and another link is cut while the new chain loads', {limit: 90 + 2 * R, reload: 2 * N + 2, hit: async () => {
      await block({[w.i]: 'reject'});
      await session.line('moenet_range,', 300_000, from);
      await delay(load * 500);
      await block({[w.i]: 'reject', [v.i]: 'reject'});
      await delay(300);
      await block({[w.i]: 'reject'});
    }});
    await block({});
    await ready(w);
  },
  async missing() {
    // Nobody can take its part.
    const spare = workers.find(x => !chain().includes(x)), w = middle(), from = session.log.length;
    spare.run.kill('SIGTERM');
    await spare.run.done;
    await fault('a worker is away for 60 s, without a spare one', {limit: 85, hit: () => cut([w], 60_000)});
    say('  the owner reads:', session.log.slice(from).filter(l => l.startsWith('moenet_waiting,')).join(' | ') || 'NOTHING');
    work(spare);
    await ready(spare);
  },
  async loading() {
    // A link ends while the first chain loads.
    await finish();
    const before = workers.map(w => w.run.log.length);
    await begin();
    await session.line('moenet_estimate,', 120_000);
    const w = middle();
    await w.run.line('moenet_assigned,', 60_000, before[w.i]);
    await delay(load * 500);
    await fault('a link is cut while the chain loads', {when: 'idle', hit: () => cut([w]), limit: 30 + 3 * R, reload: 2 * N});
  },
  async slow() {
    for (const [name, change] of [['150 ms and 20 Mbit/s', {delay: 75, up: 20, down: 20}], ['10 to 30 ms each way', {delay: 20, jitter: 10}], ['1% of the packets lost', {loss: 1}], ['5% of the packets lost', {loss: 5}], ['an upload of 5 Mbit/s', {up: 5}]]) {
      const w = middle();
      await shape(w.i, change);
      const r = await ask({patience: 600_000}), ok = !!correct(r);
      bad += !ok;
      const row = {workers: N, fault: 'one link with ' + name, ok, seconds: Number((r.ms / 1000).toFixed(1)), usual_s: Number((usual.ms / 1000).toFixed(1)), client: short(ok ? [] : [r.error ?? 'WRONG TOKENS'])};
      note(row);
      say(ok ? 'ok  ' : 'FAIL', `${row.fault}: an answer takes ${row.seconds} s instead of ${row.usual_s} s, client: ${row.client}`);
      await shape(w.i);
    }
  },
  async coordinator() {
    await fault("the coordinator's network program is killed and started again", {limit: 45, hit: async () => { server.kill('SIGKILL'); await server.done; await serve(); }});
    await fault('the session is ended and started again with the same folder', {limit: 30 + 2 * R, reload: N, hit: async () => { await finish(); await begin(); await session.line('moenet_estimate,', 120_000); }});
  },
};

/** Programs of this test that still run: engines and their links. */
const left = () => readdirSync('/proc').filter(p => /^\d+$/.test(p) && Number(p) !== process.pid).flatMap(p => {
  try { const a = readFileSync(`/proc/${p}/cmdline`, 'utf8').split('\0'); return a.some(x => x.includes(root)) ? [a.slice(0, 4).join(' ').replaceAll(root, '.')] : []; } catch { return []; }
});

process.on('SIGTERM', async () => { for (const p of children) p.kill('SIGTERM'); while (children.size) await delay(50); process.exit(3); });
try {
  assert.ok(world.offers.length > N, 'one offer more than workers, please');
  await until(() => existsSync(join(shaper, 'up')), 'faults-net.sh is missing', 30_000);
  await network(N + 1);
  await block({});
  await serve();
  await run('enrol', '--state', S, '--minutes', '30');
  const pin = await server.line('moenet_pin,');
  for (let i = 0; i <= N; i++) {
    const w = {i, state: join(root, 'worker-' + i), offer: save(`offer-${i}.json`, {engine: world.engine, ...world.offers[i]}), all: []};
    const j = start(['join', '--state', w.state, '--server', `10.9.0.${10 + i}:${PORT}`, '--pin', pin, '--name', 'gpu-' + i], 'join');
    w.id = (await j.line('moenet_code,')).slice(0, 32);
    await server.line('moenet_pending,' + w.id);
    await run('approve', '--state', S, '--worker', w.id);
    assert.equal((await j.done).code, 0);
    workers.push(w);
    work(w);
    await ready(w);
  }
  for (const name of process.env.ONLY?.split(',') ?? Object.keys(cases)) {
    try {
      if (!session || !world.reuse) {
        await finish();
        for (const w of workers) await ready(w);
        await begin();
        await session.line('serving,', (120 + 20 * load) * 1000);
      }
      const r = await ask();
      if (r.error) throw Error('no answer before the fault: ' + r.error);
      reference ??= r.ids;
      usual ??= r;
      assert.ok(correct(r), 'another answer before the fault');
      assert.ok(world.reuse || chain().length === N, 'a chain with all workers but one');
      await cases[name]();
    } catch (e) { bad++; note({workers: N, fault: name, ok: false, error: e.message.split('\n')[0]}); say('FAIL', name, e.message, '\n' + (session?.log.slice(-25).join('\n') ?? '')); await finish(); }
    await block({});
  }
  await finish();
} catch (e) { bad++; say('FAIL', e.stack); }
for (const p of children) p.kill('SIGTERM');
for (let i = 0; i < 1200 && children.size; i++) await delay(100);
await delay(1000);
const still = left();
if (children.size || still.length) { bad++; say('FAIL still running:', still.join(' | ')); }
else say('ok   every program has ended');
say(`${N} workers, usual answer ${((usual?.ms ?? 0) / 1000).toFixed(1)} s:`, bad ? 'FAILED ' + bad : 'PASSED');
process.exit(bad ? 1 : 0);
