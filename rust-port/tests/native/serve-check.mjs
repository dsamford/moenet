// serve-check.mjs WORKER serve.json [--no-generate | --edges]
// Checks the local service on one machine: greedy tokens against `generate`,
// kept conversations, JSON schema, tools, a client that leaves, a clean end.
// With --edges instead: prompts around tile ends and the 2,048 rows that a
// drafter reads last, restored conversations and cancelled requests. Each
// answer is compared with a full read. The last line has a digest of all
// answers: runs with and without a drafter must agree if the rest is the same.
// Prints counts and times only. Private files go to a new temporary folder.
import {spawn, spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {request} from 'node:http';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const [worker, file, ...flags] = process.argv.slice(2);
if (!worker || !file || flags.length > 1 || flags.some(f => !['--no-generate', '--edges'].includes(f))) {
  console.error('usage: serve-check.mjs WORKER serve.json [--no-generate | --edges]');
  process.exit(2);
}
const program = resolve(worker);
const config = JSON.parse(readFileSync(file, 'utf8'));
const edges = flags.includes('--edges');
const folder = mkdtempSync(join(tmpdir(), 'moenet-serve-'));
const path = name => join(folder, name);
const [, host, port] = /^(127\.0\.0\.1|\[::1\]):(\d+)$/.exec(config.listen ?? '') ?? [];
if (!port) throw new Error('"listen" must be 127.0.0.1:PORT or [::1]:PORT');

let failed = 0;
function check(name, ok, detail = '') {
  failed += !ok;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail && `, ${detail}`}`);
}
// The place only: the tokens belong to a private prompt in real use.
function difference(a, b) {
  const n = Math.max(a?.length ?? 0, b?.length ?? 0);
  for (let i = 0; i < n; i++) if (a?.[i] !== b?.[i]) return `first difference at token ${i}`;
  return `${n} tokens`;
}
const same = (a, b) => Array.isArray(a) && a.length > 0 && a.length === b?.length && a.every((v, i) => v === b[i]);

function call(method, route, body, leave, key) {
  const start = performance.now();
  return new Promise((done, fail) => {
    const text = body && JSON.stringify(body);
    const q = request({host: host.replace(/[[\]]/g, ''), port, method, path: route,
      headers: {...key && {authorization: `Bearer ${key}`},
        ...text && {'content-type': 'application/json', 'content-length': Buffer.byteLength(text)}}}, r => {
      let out = '';
      r.setEncoding('utf8').on('data', d => {
        out += d;
        if (leave === true) { q.destroy(); done(); }
      }).on('error', e => leave ? done() : fail(e)).on('end', () => {
        let json;
        try { json = JSON.parse(out); } catch { json = {}; }
        done({status: r.statusCode, json, out, ms: performance.now() - start});
      });
    });
    q.on('error', e => leave ? done() : fail(e));
    q.end(text);
    // A promise instead of true: leave when it resolves.
    if (leave?.then) leave.then(() => { q.destroy(); done(); }, fail);
  });
}
const ids = r => r.json.choices?.[0]?.token_ids;
const kept = r => r.json.usage?.prompt_tokens_details?.cached_tokens ?? 0;
const rows = r => r.json.usage?.prompt_tokens;
const facts = r => `${rows(r)} prompt tokens, ${kept(r)} kept, ${Math.round(r.ms)} ms`;
const chat = (messages, more) => call('POST', '/v1/chat/completions',
  {messages, temperature: 0, max_tokens: 60, reasoning_effort: 'low', return_token_ids: true, ...more});
const complete = (prompt, more) => call('POST', '/v1/completions',
  {prompt, temperature: 0, max_tokens: 64, return_token_ids: true, ...more});
const user = content => ({role: 'user', content});
const shelves = n => Array.from({length: n}, (_, i) =>
  `Shelf ${i + 1} holds ${(i + 1) * 37 % 91} red and ${(i + 1) * 53 % 87} blue boxes.`).join(' ');

let child, log = '';
async function start(more) {
  log = '';
  writeFileSync(path('serve.json'), JSON.stringify({...config, stop_with_stdin: true,
    ...edges && {share_beginnings: false}, ...more}), {mode: 0o600});
  child = spawn(program, ['serve', path('serve.json')], {stdio: ['pipe', 'ignore', 'pipe']});
  child.ended = new Promise(r => child.on('close', (code, signal) => r(code ?? signal)));
  child.on('exit', () => { child.over = true; });
  child.on('error', e => { child.over = true; log += e.code; });
  child.stderr.setEncoding('utf8').on('data', d => { log += d; });
  let early;
  while (!/^serving,/m.test(log)) {
    if (child.over) throw new Error(`the service ended while it loaded: ${log.trim().split('\n').at(-1)}`);
    early ??= await call('GET', '/health').then(r => r.status, () => undefined);
    await sleep(100);
  }
  return early;
}
async function stop() {
  const begin = performance.now();
  child.stdin.end();
  const code = await Promise.race([child.ended, sleep(60_000).then(() => 'no end after 60 s')]);
  return [code === 0 && /^stopped$/m.test(log), `exit ${code}, ${Math.round(performance.now() - begin)} ms`];
}

// Ordinary small IDs, another text for every seed.
const words = (seed, n) => Array.from({length: n}, (_, i) => 1000 + (i * 7919 + i * i % 1009 * 31 + seed * 104729) % 50000);
const until = async (ok, what) => {
  for (let i = 0; i < 60_000; i++) {
    if (ok()) return;
    if (child.over) break;
    await sleep(10);
  }
  throw new Error(`no ${what}`);
};
async function edgeCases() {
  await start();
  const tile = config.plan?.tile || Number(/^prompt_rows,(\d+)/m.exec(log)?.[1]);
  const room = (await call('GET', '/v1/models')).json.data[0].context_length - 100;
  if (!(tile >= 16)) throw new Error('the service names no prompt rows');
  // The service reports its progress each 8,192 rows. Enough must follow.
  const long = 8192 + 5 * tile;
  if (long > room) throw new Error('the context is too short for these cases');
  const digest = createHash('sha256');
  const before = n => Math.floor((n - 1) / tile) * tile;
  let next = 0;
  const ask = (prompt, key, max_tokens = 32) => call('POST', '/v1/completions',
    {prompt, max_tokens, temperature: 0, return_token_ids: true}, undefined, key);
  const full = new Map();
  // `want` rows must come from a kept state, or any tile end if undefined.
  async function expect(name, prompt, key, want) {
    const got = await ask(prompt, key);
    const id = prompt.join();
    if (!full.has(id)) {
      const r = await ask(prompt, `full-${next++}`);
      if (kept(r) !== 0 || !ids(r)?.length) throw new Error('no full read to compare with');
      full.set(id, ids(r));
      digest.update(JSON.stringify(ids(r)));
    }
    const reused = want === undefined ? kept(got) % tile === 0 : kept(got) === want;
    check(name, reused && same(full.get(id), ids(got)), `${difference(full.get(id), ids(got))}, ${facts(got)}`);
  }
  const lengths = [tile - 1, tile, tile + 1, 2047, 2048, 2049, 2047 + tile, 2048 + tile, 2049 + tile];
  for (const n of [...new Set(lengths)].sort((a, b) => a - b)) {
    const prompt = words(n, n);
    await expect(`${n} rows`, prompt, `edge-${n}`, 0);
    await expect(`${n} rows, continued`, prompt, `edge-${n}`, before(n));
  }
  const [a, b] = [words(1, 2 * tile + 100), words(2, 3 * tile + 50)];
  await expect('conversation A', a, 'a', 0);
  await expect('conversation B', b, 'b', 0);
  await expect('A restored, one row more', a.slice(0, before(a.length) + 1), 'a', before(a.length));
  await expect('B restored, one row more', b.slice(0, before(b.length) + 1), 'b', before(b.length));
  await expect('A restored, more than a tile more', [...a, ...words(3, tile + 300)], 'a', before(a.length));
  await expect('B restored again', b, 'b', before(b.length));

  // A cancel counts only if the service itself says so.
  async function leave(name, prompt, key, seen) {
    const from = log.length;
    const gone = until(() => seen.test(log.slice(from)), `progress for "${name}"`);
    await call('POST', '/v1/completions', {prompt, max_tokens: 1000, temperature: 0, stream: true}, gone, key);
    const line = /^answer,(?:\d+,){5}(\w+)/m;
    await until(() => line.test(log.slice(from)), `end of "${name}"`);
    check(name, line.exec(log.slice(from))[1] === 'cancelled');
    // The service names the row where it kept a state for the cancelled prompt.
    const stopped = /^prompt_stopped,(\d+)/m.exec(log.slice(from));
    const other = prompt.with(0, prompt[0] + 1);
    await expect(`${name}, asked again`, prompt, key, stopped ? Number(stopped[1]) : undefined);
    await expect(`${name}, then another beginning`, other, key, 0);
  }
  await leave('cancel in a prompt', words(4, long), 'c', /^prefill_progress,/m);
  await leave('cancel in an answer', words(5, 2049), 'd', /^generation_progress,/m);
  check('clean end', ...await stop());
  console.log(`answers ${digest.digest('hex').slice(0, 16)}`);
}

async function ordinary() {
  const early = await start();
  if (early !== undefined) check('health while loading', early === 503, `status ${early}`);
  check('health when ready', (await call('GET', '/health')).status === 200);

  // Prompt IDs come from the service's own tokenizer: a model can't be
  // expected to know them, so ordinary small IDs serve as an exact prompt.
  const prompt = [1, ...Array.from({length: 699}, (_, i) => 1000 + i * 7919 % 50000)];
  const first = await complete(prompt);
  check('token IDs accepted', first.status === 200 && ids(first)?.length > 0, facts(first));
  const again = await complete(prompt);
  check('same request, same tokens', same(ids(first), ids(again)), `${difference(ids(first), ids(again))}, ${facts(again)}`);
  check('same request continues', kept(again) > 0, `${kept(again)} kept`);

  const talk = [user(`${shelves(80)}\nHow many red boxes are on shelf 7?`)];
  const one = await chat(talk);
  check('first turn', one.status === 200, facts(one));
  const next = [...talk, {role: 'assistant', content: '77'}, user('And blue ones on shelf 9?')];
  const two = await chat(next);
  check('second turn continues', kept(two) > 0, facts(two));
  await complete('Another conversation. '.repeat(40), {max_tokens: 1});
  const back = await chat(next);
  // Without memory for waiting conversations, the prompt is read again.
  check('back after another conversation, same tokens', kept(back) > 0 === (config.chats_mib !== 0) &&
    same(ids(two), ids(back)), `${difference(ids(two), ids(back))}, ${facts(back)}`);

  const schema = {type: 'object', additionalProperties: false, required: ['item', 'count'],
    properties: {item: {type: 'string'}, count: {type: 'integer', minimum: 1}}};
  for (const temperature of [0, 1]) {
    const r = await chat([user('Invoice 7: two lamps, 49 euros. Which item, how many?')], {temperature, seed: 5,
      max_tokens: 400, response_format: {type: 'json_schema', json_schema: {name: 'invoice', schema}}});
    let v;
    try { v = JSON.parse(r.json.choices[0].message.content); } catch { v = {}; }
    check(`JSON schema at temperature ${temperature}`,
      Object.keys(v).sort().join() === 'count,item' && Number.isInteger(v.count) && v.count >= 1, facts(r));
  }
  const draw = () => chat([user('Write one line about the sea.')], {temperature: 1, min_p: 0.005, seed: 11, max_tokens: 200});
  const [left, right] = [await draw(), await draw()];
  check('same seed, same tokens', same(ids(left), ids(right)), `${difference(ids(left), ids(right))}, ${facts(right)}`);
  const weather = {type: 'function', function: {name: 'get_weather', description: 'Weather of a city',
    parameters: {type: 'object', properties: {city: {type: 'string'}}, required: ['city']}}};
  const tool = await chat([user('What is the weather in Oslo right now?')],
    {tools: [weather], tool_choice: 'required', max_tokens: 400});
  let city;
  try {
    const f = tool.json.choices[0].message.tool_calls[0].function;
    city = f.name === 'get_weather' && JSON.parse(f.arguments).city;
  } catch { city = ''; }
  check('tool call', /^Oslo/.test(city), facts(tool));
  check('broken grammar refused', (await chat(talk, {grammar: 'root ::= "a" ('})).status === 400);

  const stream = await chat([user('Name three rivers.')], {stream: true, max_tokens: 200});
  check('stream', stream.status === 200 && stream.out.trimEnd().endsWith('data: [DONE]'), `${Math.round(stream.ms)} ms`);
  await call('POST', '/v1/chat/completions', {messages: talk, max_tokens: 300, stream: true}, true);
  const after = await complete(prompt);
  check('same tokens after a client left', same(ids(first), ids(after)), `${difference(ids(first), ids(after))}, ${facts(after)}`);
  check('clean end', ...await stop());

  // Nothing waits in host memory now, so each of these prompts is read in full.
  await start({chats_mib: 0});
  const fresh = await complete(prompt);
  check('new process, same tokens', kept(fresh) === 0 && same(ids(first), ids(fresh)),
    `${difference(ids(first), ids(fresh))}, ${facts(fresh)}`);
  const full = await chat(next);
  check('read in full, same tokens', kept(full) === 0 && same(ids(two), ids(full)),
    `${difference(ids(two), ids(full))}, ${facts(full)}`);
  await complete('Another conversation. '.repeat(40), {max_tokens: 1});
  const dropped = await chat(next);
  check('dropped and read in full again, same tokens', kept(dropped) === 0 && same(ids(two), ids(dropped)),
    `${difference(ids(two), ids(dropped))}, ${facts(dropped)}`);
  check('clean end', ...await stop());

  if (!flags.length) {
    writeFileSync(path('generate.json'), JSON.stringify({plan: config.plan, draft: config.draft, remote: config.remote,
      prompt_ids: prompt, cap: 64, return_completion: true}), {mode: 0o600});
    const g = spawnSync(program, ['generate', path('generate.json'), path('generate.out')],
      {encoding: 'utf8', maxBuffer: 1 << 28});
    let own;
    try { own = JSON.parse(readFileSync(path('generate.out'), 'utf8')).completion.ids; } catch { own = undefined; }
    check('same tokens as generate', g.status === 0 && same(ids(first), own?.slice(0, ids(first)?.length)) &&
      own.length - ids(first).length <= 1, g.status === 0 ? difference(ids(first), own) : g.stderr.trim().split('\n').at(-1));
  }
}

try {
  if (edges) await edgeCases();
  else await ordinary();
} catch (e) {
  check('run', false, e.message);
  if (child && !child.over) child.stdin.end();
} finally {
  if (child && !child.over) await Promise.race([child.ended, sleep(60_000)]);
  rmSync(folder, {recursive: true, force: true});
}
for (const l of log.split(/\r?\n/)) if (/^(rust_gpu|prompt_rows|answer),/.test(l)) console.log(l);
console.log(failed ? `${failed} FAILED` : 'all passed');
process.exitCode = failed ? 1 : 0;
