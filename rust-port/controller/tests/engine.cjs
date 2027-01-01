// A stand-in for the GPU engine, without model or card. It follows the
// interface in README.md: probe, reach, version, prefill and serve.
'use strict';
const {createHash} = require('node:crypto');
const {spawn} = require('node:child_process');
const {appendFileSync, existsSync, readFileSync} = require('node:fs');
const {basename, isAbsolute} = require('node:path');
const assert = require('node:assert/strict');

const command = basename(process.argv[1]), args = process.argv.slice(2);
const json = f => JSON.parse(readFileSync(f, 'utf8'));
const sha = f => createHash('sha256').update(readFileSync(f)).digest('hex');
const words = (...v) => { const b = Buffer.alloc(4 * v.length); v.forEach((x, i) => b.writeUInt32LE(x, 4 * i)); return b; };
const ROUTED = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37];
const count = (first, end) => ROUTED.filter(b => b >= first && b < end).length;
const size = (network, rows) => 16 + rows * 3 * (network === 'wan' ? 3072 + 384 : 4 * 3072);

/** Reads exactly n bytes, or null at a clean end. */
function reader(stream) {
  let have = Buffer.alloc(0), ended = false, wake = () => {};
  stream.on('data', b => { have = Buffer.concat([have, b]); wake(); });
  stream.on('end', () => { ended = true; wake(); });
  stream.on('error', () => { ended = true; wake(); });
  return async n => {
    while (have.length < n) {
      if (ended) { assert.equal(have.length, 0, 'cut frame'); return null; }
      await new Promise(r => { wake = r; });
    }
    const b = have.subarray(0, n);
    have = have.subarray(n);
    return b;
  };
}

async function prefill(file) {
  const a = json(file);
  if (a.mode) return require('./mock.cjs');
  appendFileSync('events', JSON.stringify({start: a}) + '\n');
  const {first, device} = a.stage, {end} = [a.stage, ...a.more].at(-1);
  assert.equal(a.host_cards, 1 + a.more.length);
  // Like a damaged model file.
  if (json('cards.json').broken === device.index) throw Error('invalid tensor');
  assert.ok(a.tile_rows >= 16);
  assert.equal(a.prompt_tokens, 0);
  assert.equal(a.rows, 16);
  assert.ok(device.budget_mib > 0);
  assert.ok(['auto', 'direct'].includes(device.path)); // without it, the engine takes its slow portable kernels
  process.stdout.write(Buffer.concat([words(0x33474452, count(first, end), a.capacity, 1 << 24 | 7 << 16 | 16 << 8, 1000, 0),
    words(0x31524644, first, end, 0, 3072, 0, 128, a.network === 'wan' ? 6 : 0), Buffer.from(a.dflash2_target_sha256, 'hex')]));
  console.error('admission_and_load_ns,5000000');
  const read = reader(process.stdin);
  let last = 0, batches = 0, resets = 0, all = 0;
  for (let h; (h = await read(16));) {
    const seq = h.readUInt32LE(4), packed = h.readUInt32LE(12), pos = packed >>> 16, rows = packed & 65535;
    assert.ok(seq > last && h.readUInt32LE(8) === first);
    last = seq;
    batches++;
    all += rows;
    if (!pos) resets++;
    const body = Buffer.from(await read(size(a.network, rows) - 16));
    for (let i = 0; i < body.length; i++) body[i] ^= 255;
    process.stdout.write(Buffer.concat([h, body]));
  }
  console.error('segment_total,' + [batches, all, 1000 * batches, 0]);
  appendFileSync('events', JSON.stringify({end: {first, batches, resets}}) + '\n');
}

async function serve(file) {
  const config = json(file), {plan, remote} = config;
  let stopping = false;
  const fail = why => { console.error('stand-in: ' + why); process.exit(1); };
  let links = [], lost;
  const gone = (r, why) => { console.error(`remote_lost,${r.first},${r.end},${why}`); return r; };
  const connect = () => remote.map(r => {
    const {transport, link} = r.endpoint, l = json(link.file);
    assert.ok(isAbsolute(transport.file) && sha(transport.file) === transport.sha256 && sha(link.file) === link.sha256);
    assert.equal(l.direction + ' ' + l.protocol, 'dial moenet-prefill/2');
    for (const k of ['plan_sha256', 'peer_sha256']) assert.match(l[k], /^[0-9a-f]{64}$/);
    const p = spawn(transport.file, [link.file], {stdio: ['pipe', 'pipe', 'inherit']});
    p.stdin.on('error', () => {});
    const ended = new Promise(done => p.on('close', code => {
      if (!stopping && !lost && up) lost = gone(r, 'the link ended');
      done(code);
    }));
    return {...r, p, ended, read: reader(p.stdout), seq: 0};
  });
  /** False if a worker isn't there. Nothing is sent twice. */
  let up = false, served = false;
  const open = async () => {
    links = connect();
    for (const l of links) {
    const b = await l.read(88);
    if (!b) { lost = l; if (!served) gone(l, 'no link'); return false; }
    assert.equal(b.readUInt32LE(4), count(l.first, l.end));
    assert.equal(b.readUInt32LE(8), plan.capacity);
    assert.equal(b.subarray(56).toString('hex'), plan.shards[0].sha256);
    }
    return up = true;
  };
  const close = () => {
    up = false;
    for (const l of links) console.error('remote_total,' + [l.first, l.end, l.seq, l.seq, 0, 100, 200]);
    for (const l of links) l.p.stdin.end(); return Promise.all(links.map(l => l.ended));
  };
  if (!await open()) return fail('no worker');
  served = true;
  console.error('serving,' + config.listen);
  const once = async rows => {
    for (let pos = 0; pos < 64; pos += rows) for (const l of links) {
      const body = Buffer.alloc(size(l.network, rows) - 16, pos + 1), head = words(0x3147534d, ++l.seq, l.first, pos << 16 | rows);
      l.p.stdin.write(Buffer.concat([head, body]));
      const reply = await l.read(16 + body.length);
      if (!reply) return false;
      assert.deepEqual(reply.subarray(0, 16), head);
      assert.ok(reply.subarray(16).every(x => x === (pos + 1 ^ 255)));
    }
  };
  // Several answers on the same connections.
  const three = async () => {
    for (const rows of [16, 4, 16]) if (await once(rows) === false) return;
    for (const n of [64, 32, 16]) console.error('answer,' + n + ',0,8,10,20,length\ndraft,4,8,' + n / 16);
    console.error('answered,3');
  };
  await three();
  // Like the real one: after a signal it can't end its links in order.
  process.on('SIGTERM', () => fail('stopped by a signal'));
  assert.equal(config.stop_with_stdin, true);
  process.stdin.resume().on('end', async () => {
    stopping = true;
    const codes = await close();
    // Like the real one after a loss: its counters don't match any more.
    process.exit(lost || codes.some(Boolean) ? 1 : 0);
  });
  // After a loss: other ranges are closed too, and the next request starts
  // all links again.
  for (let since, both; ;) {
    await new Promise(r => setTimeout(r, 1000));
    if (!lost || stopping) continue;
    await close();
    const was = lost;
    if (stopping) continue;
    // Another link can end at the same time. Its own worker is fine.
    if (!both) {
      both = existsSync('both') ? links.filter(l => l.first !== was.first) : [];
      both.forEach(l => gone(l, 'the link ended'));
    }
    since ??= Date.now();
    if (!await open()) {
      // The real one tries for 30 s. Then this request fails too.
      if (Date.now() - since > 5000) { gone(lost, 'no link'); since = undefined; }
      continue;
    }
    for (const l of [was, ...both]) console.error(`remote_back,${l.first},${l.end}`);
    lost = since = both = undefined;
    await three();
  }
}

const bad = e => { console.error(e.message.split('\n')[0]); process.exit(1); };
if (command === 'probe') {
  const card = json('cards.json').cards[args[1]];
  if (!card || card.backend !== args[0]) process.exit(1);
  console.log(JSON.stringify({...card, architecture: 'none'}));
} else if (command === 'reach') {
  const q = JSON.parse(readFileSync(0, 'utf8'));
  assert.ok(q.shards.every(isAbsolute) && q.rollback === 7);
  // The coordinator's last card also holds the blocks after the routed layers.
  const room = q.stage.device.budget_mib - (q.tail ? 7024 : 1024);
  if (q.tail && room < 0) bad(Error('insufficient device budget'));
  const most = Math.max(Math.floor(room / 1700), 0);
  const ends = ROUTED.map((_, l) => Math.min(l + most, 28));
  console.log(JSON.stringify({reach: q.capacities.flatMap(capacity => q.rows.map(rows => ({capacity, rows, ends})))}));
} else if (command === 'version') {
  const {session} = json('cards.json');
  if (!session) process.exit(1);
  console.log(JSON.stringify({session}));
} else if (command === 'prefill') prefill(args[0]).catch(bad);
else if (command === 'serve') serve(args[0]).catch(bad);
