// A stand-in for the GPU engine, without model or card. It follows the
// interface in README.md: probe, reach, version, prefill and serve.
'use strict';
// Optimizing in a second thread can lock up Node 24 when it ends: that thread
// waits for a garbage collection, and the main thread for that thread.
require('node:v8').setFlagsFromString('--no-concurrent-recompilation');
require('node:v8').setFlagsFromString('--no-maglev');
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
const FLASH = [3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49];
const count = (first, end, flash) => (flash ? FLASH : ROUTED).filter(b => b >= first && b < end).length;
/** The model blocks with tensors in a file. */
const blocks = f => [...readFileSync(f, 'latin1').matchAll(/blk\.(\d+)\./g)].map(m => Number(m[1]));
const pin = shards => createHash('sha256').update(Buffer.concat(shards.map(s => Buffer.from(s.sha256, 'hex')))).digest('hex');
// Session version 2, see remote_control.rs of the engine.
const OFFER = 0x32534553, CONTROL = 0x314c5443;
const [TILE, SAVE, RESTORE, DROP, KEEP, LOAD, FORGET] = [1, 2, 3, 4, 5, 6, 7];
/** Stands for the history on a card: each reply depends on all rows before it. */
const history = (state, body) => createHash('sha256').update(state).update(body).digest();
const EMPTY = Buffer.alloc(32);
/** What a worker answers: the other bits, and its history in the first bytes. */
const answer = (state, body) => { const b = Buffer.from(body.map(x => x ^ 255)); state.copy(b); return b; };
const size = (link, rows) => 16 + rows * (link.link_format ? (link.link_format === 'int8' ? 19008 : 67584) : 3 * (link.network === 'wan' ? 3072 + 384 : 4 * 3072));

/** Reads exactly n bytes, or null at a clean end. With `lossy` also in the middle of a frame, where a link may end. */
function reader(stream, lossy) {
  let have = Buffer.alloc(0), ended = false, wake = () => {};
  stream.on('data', b => { have = Buffer.concat([have, b]); wake(); });
  stream.on('end', () => { ended = true; wake(); });
  stream.on('error', () => { ended = true; wake(); });
  return async n => {
    while (have.length < n) {
      if (ended) { assert.ok(lossy || !have.length, 'cut frame'); return null; }
      await new Promise(r => { wake = r; });
    }
    const b = have.subarray(0, n);
    have = have.subarray(n);
    return b;
  };
}

/** With --keep, both pipes carry pieces, and a piece without bytes ends a link. */
function pieces(stream) {
  const raw = reader(stream);
  return () => {
    let have = Buffer.alloc(0), over = false;
    const read = async n => {
      while (have.length < n && !over) {
        const head = await raw(4);
        if (!head) break;
        const size = head.readUInt32LE(0);
        assert.ok(size <= 2 ** 20);
        if (!size) over = true;
        else have = Buffer.concat([have, await raw(size)]);
      }
      // What the lost link left unfinished.
      if (have.length < n) { assert.ok(over || !have.length, 'cut frame'); return null; }
      const b = have.subarray(0, n);
      have = have.subarray(n);
      return b;
    };
    return {read, over: () => over};
  };
}

/** Like the real one, which takes the slow kernels if nobody asks. */
function kernels(device) {
  if (device.path === 'auto') console.error('native_policy,auto,test,matrix');
}

/** The bit for the greeting. Like the engine, it refuses what its card can't do. */
const attention = (plan, device) => {
  const known = json('cards.json').cards[device.index]?.attention;
  assert.ok(known ? known.includes(plan.attention) : !('attention' in plan), 'attention in the plan');
  return plan.attention === 'precise' ? 2 ** 31 : 0;
};

async function prefill(file, keep) {
  const a = json(file);
  if (a.mode) return require('./mock.cjs');
  const events = a.family === 'flash' ? 'flash-events' : 'events';
  appendFileSync(events, JSON.stringify({start: a}) + '\n');
  await new Promise(r => setTimeout(r, json('cards.json').load_ms ?? 0));
  const {first, device} = a.stage, {end} = [a.stage, ...a.more].at(-1);
  const stages = [a.stage, ...a.more], helpers = stages.flatMap(s => s.helpers ?? []);
  assert.equal(a.host_cards, stages.length + helpers.length);
  // The real one refuses a helper without work, and experts of other blocks.
  for (const s of stages) for (const h of s.helpers ?? []) {
    const blocks = Object.keys(h.blocks).map(Number);
    assert.ok(blocks.length && blocks.every(b => b >= s.first && b < s.end), 'helper assigned outside routed stage');
    assert.ok(h.device.budget_mib > 0 && h.device.path === s.device.path);
  }
  // Like a damaged model file.
  if (json('cards.json').broken === device.index) throw Error('invalid tensor');
  assert.ok(a.tile_rows >= 16);
  assert.equal(a.prompt_tokens, 0);
  assert.equal(a.rows, 16);
  assert.ok(device.budget_mib > 0);
  assert.ok(['auto', 'direct'].includes(device.path)); // without it, the engine takes its slow portable kernels
  const flash = a.family === 'flash';
  if (flash) {
    assert.equal(a.residual_only, true);
    if (a.layer_files) {
      // One file for each layer of the range, and no others.
      const end = [a.stage, ...a.more].at(-1).end;
      assert.deepEqual(a.shards.map(s => blocks(s.file)[0]), FLASH.filter(b => b >= a.stage.first && b < end));
    } else {
      assert.equal(a.target_sha256, pin(a.shards));
    }
    assert.equal(a.attention, 'exact');
    assert.equal(a.rollback, 7);
  }
  // A piece has 1 MiB at most, and a float32 batch of Flash is larger.
  const write = b => {
    for (let i = 0; keep && i < b.length; i += 2 ** 20) process.stdout.write(Buffer.concat([words(Math.min(b.length - i, 2 ** 20)), b.subarray(i, i + 2 ** 20)]));
    if (!keep) process.stdout.write(b);
  };
  const link = keep && pieces(process.stdin);
  for (let n = 1; ; n++) {
    if (!await one(a, n, write, link ? link() : {read: reader(process.stdin), over: () => false})) return;
    console.error('prefill_link_ended');
    process.stdout.write(words(0));
  }
}

/** One link, with the state of a new process. True: another one may follow. */
async function one(a, n, write, {read, over}) {
  const {first, device} = a.stage, {end} = [a.stage, ...a.more].at(-1);
  const flash = a.family === 'flash', events = flash ? 'flash-events' : 'events';
  write(Buffer.concat([words(flash ? 0x34474452 : 0x33474452, count(first, end, flash), a.capacity, 1 << 24 | 7 << 16 | 16 << 8, 1000, 0),
    flash ? words(0x32524644, first, end, 0, 5632, 0, 128, a.link_format === 'int8' ? 5 : 1)
          : words(0x31524644, first, end, 0, 3072, 0, 128, a.network === 'wan' ? 6 : 0),
    Buffer.from(flash ? a.target_sha256 : a.dflash2_target_sha256, 'hex'),
    words(OFFER, a.tile_rows, a.states_mib === 64 ? 4 : 64, (a.chats_mib === 0 ? 0 : 1024) + attention(a, device))]));
  if (n === 1) {
    kernels(device);
    console.error('admission_and_load_ns,5000000');
  }
  let last = 0, batches = 0, all = 0, resets = 0, tiles = 0, left = 0, state = EMPTY, last_row = 0, loaded;
  const states = new Map(), chats = new Map(), controls = {};
  for (let h; (h = await read(16));) {
    if (h.readUInt32LE(0) === CONTROL) {
      const seq = h.readUInt32LE(4), what = h.readUInt32LE(8), op = what & 255, slot = what >>> 8, value = h.readUInt32LE(12);
      assert.ok(seq > last && !left);
      last = seq;
      controls[op] = (controls[op] ?? 0) + 1;
      if (op === TILE) { assert.ok(slot < 2 && value && value <= a.tile_rows); left = value; tiles++; }
      else if (op === SAVE) { assert.ok(value === last_row && loaded === undefined); states.set(slot, {state, pos: value}); }
      else if (op === RESTORE) {
        // Only what this connection has kept.
        assert.ok(states.get(slot)?.pos === value && !(loaded < value), 'refused control message');
        ({state} = states.get(slot));
        [last_row, loaded] = [value, undefined];
      } else if (op === DROP) assert.ok(states.delete(slot));
      else if (op === KEEP) { assert.ok(a.chats_mib !== 0 && value && value <= last_row); chats.set(slot, value); }
      else if (op === LOAD) { assert.ok(value <= chats.get(slot), 'refused control message'); loaded = value; }
      else { assert.equal(op, FORGET); assert.ok(chats.delete(slot)); }
      continue;
    }
    const seq = h.readUInt32LE(4), packed = h.readUInt32LE(12), pos = packed >>> 16, rows = packed & 65535;
    assert.ok(seq > last && h.readUInt32LE(8) === first);
    last = seq;
    batches++;
    all += rows;
    if (left) { assert.equal(rows, Math.min(left, 16)); left -= rows; }
    if (!pos) { resets++; state = EMPTY; }
    else assert.equal(pos, last_row);
    assert.equal(loaded, undefined);
    last_row = pos + rows;
    // Fails in the middle of its second answer, each time.
    if (json('cards.json').flaky === device.index && resets > 1) throw Error('a card fell over');
    const body = await read(size(a, rows) - 16);
    if (!body) break;
    // A long calculation.
    const {slow_ms} = json('cards.json');
    if (slow_ms) await new Promise(r => setTimeout(r, slow_ms));
    state = history(state, Buffer.from(body));
    const tail = flash ? words(0x31504154, seq, pos, rows, first, end, 0, 5632) : Buffer.alloc(0);
    write(Buffer.concat([h, answer(state, Buffer.from(body)), tail]));
  }
  console.error('segment_total,' + [batches, all, 1000 * batches, 0]);
  // Two requests, as fast as the numbers in the tests' session files.
  // One kind of attention is faster, as on real cards.
  const time = us => us * count(first, end, flash) * (a.attention === 'precise' ? 0.75 : 1);
  for (let i = 0; i < 2; i++) console.error(`segment_request,4:40:${time(600)},512:9:${time(25600)}`);
  appendFileSync(events, JSON.stringify(over() ? {lost: {first, n, batches}} : {end: {first, batches, resets, tiles, controls}}) + '\n');
  return over();
}

async function serve(file) {
  const config = json(file), {plan, remote} = config;
  const flash = plan.family === 'flash';
  // Tests without clients name a port that nobody can use.
  const clients = !config.listen.endsWith(':1');
  let stopping = false, finished;
  const fail = why => { console.error('stand-in: ' + why); process.exit(1); };
  // The sizes of 'reach'. A drafter's whole budget has to be free beside them.
  const draft = config.draft?.device;
  if (draft?.backend) {
    const free = json('cards.json').cards[draft.index].free / 2 ** 20 - 2048 - (draft.backend === 'hip' ? 384 : 0) - draft.budget_mib;
    const used = plan.stages.map((t, i, all) => t.device.backend === draft.backend && t.device.index === draft.index
      ? (i + 1 === all.length ? 7024 : 1024) + 1700 * count(t.first, remote[0] && i + 1 === all.length ? remote[0].first : t.end) : 0).reduce((a, b) => a + b);
    if (used > free) return fail("the target needs " + used + " MiB on the draft's card, " + free + ' are left beside the draft budget');
  }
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
    return {...r, p, ended, read: reader(p.stdout, true), seq: 0};
  });
  /** False if a worker isn't there. Nothing is sent twice. */
  let up = false, served = false;
  const open = async () => {
    links = connect();
    for (const l of links) {
    const b = await l.read(104);
    if (!b) { lost = l; if (!served) gone(l, 'no link'); return false; }
    assert.equal(b.readUInt32LE(4), count(l.first, l.end, flash));
    assert.equal(b.readUInt32LE(8), plan.capacity);
    assert.equal(b.subarray(56, 88).toString('hex'), flash ? pin(plan.shards) : plan.shards[0].sha256);
    if (flash) {
      assert.equal(b.readUInt32LE(0), 0x34474452);
      assert.deepEqual(b.subarray(24, 56), words(0x32524644, l.first, l.end, 0, 5632, 0, 128, l.link_format === 'int8' ? 5 : 1));
    }
    assert.equal(b.readUInt32LE(88), OFFER);
    [l.tile, l.slots, l.chunks] = [92, 96, 100].map(i => b.readUInt32LE(i));
    assert.equal(l.chunks >= 2 ** 31, config.attention === 'precise', 'different attention');
    l.chunks %= 2 ** 31;
    }
    return up = true;
  };
  const close = () => {
    up = false;
    for (const l of links) console.error('remote_total,' + [l.first, l.end, l.frames, l.frames, 0, 100, 200]);
    for (const l of links) l.p.stdin.end(); return Promise.all(links.map(l => l.ended));
  };
  if (!await open()) return fail('no worker');
  served = true;
  kernels(config.plan.stages[0].device ?? {});
  if (!clients) console.error('serving,' + config.listen);
  const control = (l, op, slot, value) => l.p.stdin.write(words(CONTROL, ++l.seq, op | slot << 8, value));
  /** Rows of text `text`, in frames that are all on their way together. */
  const frames = async (l, text, from, rows) => {
    const sent = [];
    for (let pos = from; pos < from + rows; pos += 16) {
      const n = Math.min(16, from + rows - pos), body = Buffer.alloc(size(l, n) - 16, text + pos);
      sent.push([words(l.link_format === 'int8' ? 0x0231464d : 0x3147534d, ++l.seq, l.first, pos << 16 | n), body]);
      l.p.stdin.write(Buffer.concat(sent.at(-1)));
      l.frames = (l.frames ?? 0) + 1;
    }
    for (const [head, body] of sent) {
      const reply = await l.read(16 + body.length);
      if (!reply) return false;
      assert.deepEqual(reply.subarray(0, 16), head);
      l.state = history(l.state, body);
      assert.ok(reply.subarray(16).equals(answer(l.state, body)), 'another history');
      if (flash) {
        const packed = head.readUInt32LE(12);
        const end = await l.read(32);
        if (!end) return false;
        assert.deepEqual(end, words(0x31504154, head.readUInt32LE(4), packed >>> 16, packed & 65535, l.first, l.end, 0, 5632));
      }
    }
  };
  /** Real requests, one after the other. Every token depends on all rows before it, and not on who computed them. */
  const service = () => {
    let last = Promise.resolve(), waiting = 0;
    const pause = ms => new Promise(r => setTimeout(r, ms));
    const turn = async (q, r) => {
      const {prompt, max_tokens: cap} = JSON.parse(q);
      const failed = () => {
        const error = {message: stopping ? 'the service is stopping' : 'a remote machine was lost, try again', type: 'server_error', code: 503};
        if (!r.headersSent) r.writeHead(503, {'content-type': 'application/json'}).end(JSON.stringify({error}));
        else r.end('data: ' + JSON.stringify({error}) + '\n\n');
      };
      if (lost) {
        const was = lost;
        for (const since = Date.now(); ; await pause(200)) {
          if (stopping || r.destroyed) return failed();
          await interrupt();
          if (await open()) break;
          if (Date.now() - since > 30_000) { gone(lost, 'no link'); return failed(); }
        }
        console.error(`remote_back,${was.first},${was.end}`);
        lost = undefined;
      }
      for (const l of links) l.state = EMPTY;
      const step = async (value, pos, rows) => {
        for (const l of links) if (await frames(l, value, pos, rows) === false) {
          for (let i = 0; !lost && !stopping && i < 500; i++) await pause(10);
          lost ??= gone(l, 'the link ended');
          return false;
        }
        return true;
      };
      let token = createHash('sha256').update(JSON.stringify(prompt)).digest()[0], pos = prompt.length;
      if (!await step(token, 0, pos)) return failed();
      for (let n = 0; n < cap; n++, pos += 4) {
        if (stopping) return failed();
        if (r.destroyed) return;
        token = links.at(-1).state.readUInt16LE(0);
        if (!r.headersSent) r.writeHead(200, {'content-type': 'text/event-stream'});
        r.write('data: ' + JSON.stringify({choices: [{index: 0, token_ids: [token]}]}) + '\n\n');
        if (!await step(token & 255, pos, 4)) return failed();
      }
      r.end('data: [DONE]\n\n');
    };
    const [host, port] = config.listen.split(':');
    const server = require('node:http').createServer((q, r) => {
      let body = '';
      q.on('data', b => { body += b; }).on('end', () => {
        if (waiting > (config.queue ?? 8)) return r.writeHead(503).end(JSON.stringify({error: {message: 'the queue is full', code: 503}}));
        waiting++;
        last = last.then(() => turn(body, r)).catch(e => fail(e.message)).finally(() => waiting--);
      });
    }).listen(port, host, () => console.error('serving,' + config.listen));
    process.stdin.on('end', () => server.close());
    finished = () => last;
  };
  const once = async rows => {
    for (const l of links) l.state = EMPTY;
    for (let pos = 0; pos < 64; pos += rows) for (const l of links) if (await frames(l, 1, pos, rows) === false) return false;
  };
  // Two chats take turns. Each one goes on from its state on the workers.
  // That only works on one and the same connection.
  const chats = async () => {
    const tile = Math.min(...links.map(l => l.tile)), waiting = Math.min(...links.map(l => l.chunks)) > 0;
    const read = async (chat, from, rows) => {
      for (const l of links) { control(l, TILE, 0, rows); if (await frames(l, 100 * chat, from, rows) === false) return false; }
    };
    const change = (now, next, end) => links.forEach(l => {
      if (now !== undefined && waiting) control(l, KEEP, now, end);
      if (next === undefined) return;
      if (waiting) control(l, LOAD, next, end);
      control(l, RESTORE, next, end);
      l.state = l.kept[next];
    });
    const save = (chat, pos) => links.forEach(l => { control(l, SAVE, chat, pos); (l.kept ??= [])[chat] = l.state; });
    let end = tile + 16;
    for (const chat of [0, 1]) {
      links.forEach(l => { l.state = EMPTY; });
      if (await read(chat, 0, tile) === false || await read(chat, tile, 16) === false) return false;
      save(chat, end);
      change(chat, undefined, end);
    }
    for (const chat of [0, 1, 0]) {
      // Chat 0 is one answer longer at its second turn.
      const from = chat ? tile + 16 : end;
      change(undefined, chat, from);
      for (const l of links) if (await frames(l, 100 * chat, from, 4) === false) return false;
      if (!chat) end = from + 4;
      save(chat, from + 4);
      change(chat, undefined, from + 4);
    }
    for (const chat of [0, 1]) for (const l of links) {
      control(l, DROP, chat, 0);
      if (waiting) control(l, FORGET, chat, 0);
    }
  };
  // Several answers on the same connections.
  const three = async () => {
    for (const rows of [16, 4, 16]) if (await once(rows) === false) return;
    if (await chats() === false) return;
    for (const n of [64, 32, 16]) console.error('answer,' + n + ',0,8,10,20,length\ndraft,4,8,' + n / 16 + '\nanswer_times,10,20,30,40,50,60,,\nlink_times,18,38,3,46000,61000,7,44500,49900');
    console.error('answered,3');
  };
  if (!clients) await three();
  // Like the real one: after a signal it can't end its links in order.
  process.on('SIGTERM', () => fail('stopped by a signal'));
  assert.equal(config.stop_with_stdin, true);
  process.stdin.resume().on('end', async () => {
    stopping = true;
    // No part waits any longer for a worker that is away.
    if (lost) interrupt();
    await finished?.();
    const codes = await close();
    // Like the real one after a loss: its counters don't match any more.
    process.exit(lost || codes.some(Boolean) ? 1 : 0);
  });
  // After a loss: other ranges are ended too, like lost ones, and the next
  // request starts all links again.
  const interrupt = () => { for (const l of links) l.p.kill('SIGKILL'); return close(); };
  if (clients) return service();
  for (let since, both; ;) {
    await new Promise(r => setTimeout(r, 1000));
    // Nobody asks for an answer while there is such a file.
    if (!lost || stopping || existsSync('no-requests')) continue;
    const was = lost;
    await interrupt();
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
      await interrupt();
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
  console.log(JSON.stringify({keep: true, ...card, architecture: 'none'}));
} else if (command === 'reach') {
  const q = JSON.parse(readFileSync(0, 'utf8'));
  assert.ok(q.shards.every(isAbsolute) && q.rollback === 7);
  // The coordinator's last card also holds the blocks after the routed layers.
  const room = q.stage.device.budget_mib - (q.tail ? 7024 : 1024);
  if (q.tail && room < 0) bad(Error('insufficient device budget'));
  const most = Math.max(Math.floor(room / 1700), 0);
  const layers = q.family === 'flash' ? FLASH : ROUTED;
  // A worker can have the files of some layers only.
  const some = q.family === 'flash' && !q.front && !q.tail ? q.shards.flatMap(blocks) : [];
  const ends = layers.map((_, l) => {
    let end = l;
    while (end < layers.length && end < l + most && (!some.length || some.includes(layers[end]))) end++;
    return end;
  });
  console.log(JSON.stringify({reach: q.capacities.flatMap(capacity => q.rows.map(rows => ({capacity, rows, ends})))}));
} else if (command === 'version') {
  const {session} = json('cards.json');
  if (!session) process.exit(1);
  console.log(JSON.stringify({session, flash_remote: 1}));
} else if (command === 'prefill') prefill(args.at(-1), args[0] === '--keep').catch(bad);
else if (command === 'serve') serve(args[0]).catch(bad);
