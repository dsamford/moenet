// The existing fork issues one-day ECDSA test credentials and deletes them.
// Test only. The Rust release has no Node, OpenSSL or C build dependency.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash, X509Certificate} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, rmdirSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createInterface} from 'node:readline';

const [, , binary, baseline = '.'] = process.argv;
const exe = resolve(binary);
const wan = name => import(pathToFileURL(resolve(baseline, 'runtime/wan', name)));
const {dialChain, listenChain} = await wan('chain-tls.mjs');
const {labTls} = await wan('lab-tls.mjs');
const host = '127.0.0.1';
const dir = mkdtempSync(join(tmpdir(), 'moenet-transport-'));
const children = new Set();
const sha = data => createHash('sha256').update(data).digest('hex');
const pin = identity => sha(new X509Certificate(readFileSync(identity.cert)).raw);
const payload = Buffer.alloc(1_048_593);
for (let i = 0; i < payload.length; i++) payload[i] = i * 19 + 11;
const reply = Buffer.from('hello from the adjacent layer');
let seq = 0;

function launch(config) {
  const plan = join(dir, 'link-' + seq++ + '.json');
  writeFileSync(plan, JSON.stringify(config), {flag: 'wx', mode: 0o600});
  const proc = spawn(exe, [plan], {cwd: dir, windowsHide: true, timeout: 30_000});
  children.add(proc);
  const lines = createInterface({input: proc.stderr});
  const chunks = [], log = [];
  proc.stdout.on('data', x => chunks.push(x));
  proc.stdin.on('error', () => {}); // a refused connection closes the pipe
  const address = Promise.withResolvers();
  lines.on('line', line => {
    log.push(line);
    const m = /^moenet_listening,(\d+)$/.exec(line);
    if (m) address.resolve(Number(m[1]));
  });
  const done = new Promise((resolve, reject) => {
    proc.on('error', reject);
    proc.on('close', (code, signal) => {
      children.delete(proc);
      address.resolve(null);
      resolve({code, signal, bytes: Buffer.concat(chunks), log: log.join('\n')});
    });
  });
  return {stdin: proc.stdin, done, port: address.promise};
}

async function exchange(child, socket) {
  const got = [];
  socket.on('data', x => got.push(x));
  const closed = new Promise((resolve, reject) => {
    socket.on('error', reject);
    socket.on('end', resolve);
  });
  socket.write(reply);
  child.stdin.end(payload);
  await closed;
  socket.end();
  const result = await child.done;
  assert.equal(result.code, 0, result.log);
  assert.deepEqual(result.bytes, reply);
  assert.deepEqual(Buffer.concat(got), payload);
}

async function test(lab, alternate) {
  const {client, clientName, workers: [server]} = lab;
  const link = (direction, identity, peer_name, peer, port = 0) => ({
    direction, address: host + ':' + port, peer_name, peer_sha256: pin(peer),
    cert: identity.cert, key: identity.key, ca: identity.ca,
    timeout_ms: 10_000, protocol: 'moenet-chain/1',
  });
  const listener = link('listen', server, clientName, client);
  const dial = port => link('dial', client, server.name, server, port);
  const a = launch(listener);
  const port = await a.port;
  if (!port) throw Error((await a.done).log);
  await exchange(a, await dialChain({...client, host, port, servername: server.name,
    peerSha256: pin(server), timeoutMs: 10_000}));
  console.log('Passed Node dial to Rust listener with mTLS and binary pipes.');
  const node = await listenChain({...server, host, port: 0, clientName, peerSha256: pin(client), timeoutMs: 10_000});
  try {
    const b = launch(dial(node.port));
    await exchange(b, await node.accept());
  } finally { await node.close(); }
  console.log('Passed Rust dial to Node listener with mTLS and binary pipes.');

  // A test-only process in a fresh private directory stands in for the
  // GPU worker and sends a 24-byte readiness record before reading input.
  const admission = join(dir, 'worker.json');
  writeFileSync(admission, '{}', {flag: 'wx'});
  writeFileSync(join(dir, 'prefill'), `
    process.getBuiltinModule('node:assert/strict').equal(process.getBuiltinModule('fs').readFileSync(process.argv[2], 'utf8'), '{}');
    process.stdout.write(Buffer.alloc(24, 19));
    process.stdin.pipe(process.stdout);
  `, {flag:'wx'});
  const config = {protocol: 'moenet-prefill/1', plan_sha256: sha('{}')};
  const worker = {exe: process.execPath, sha256: sha(readFileSync(process.execPath)), plan: admission};
  const serverPlan = {...listener, ...config, worker};
  const s = launch(serverPlan);
  const peer = launch({...dial(await s.port), ...config});
  peer.stdin.end(payload);
  const [tx, rx] = await Promise.all([s.done, peer.done]);
  assert.equal(tx.code, 0, tx.log);
  assert.equal(rx.code, 0, rx.log);
  assert.deepEqual(rx.bytes, Buffer.concat([Buffer.alloc(24, 19), payload]));
  console.log('Passed pinned prefill worker launch, readiness, round trip and EOF.');

  for (const [label, changes, listenerChanges] of [
    ['server certificate pin', {peer_sha256: pin(client)}],
    ['client certificate pin', {}, {peer_sha256: pin(server)}],
    ['server DNS name', {peer_name: 'elsewhere.example'}],
    ['client DNS name', {}, {peer_name: 'elsewhere.example'}],
    ['client CA', {cert: alternate.client.cert, key: alternate.client.key},
      {peer_sha256: pin(alternate.client)}],
    ['ALPN', {protocol: 'moenet-chain/1', plan_sha256: undefined}],
    ['admission', {plan_sha256: sha('different')}],
  ]) {
    const server = launch({...serverPlan, ...listenerChanges});
    const client = launch({...dial(await server.port), ...config, ...changes});
    client.stdin.end(payload.subarray(0, 128));
    const [tx, rx] = await Promise.all([server.done, client.done]);
    assert.equal(tx.code, 1, label + ' listener ' + tx.log);
    assert.equal(rx.code, 1, label + ' dialer ' + rx.log);
    assert.equal(rx.bytes.length, 0);
    console.log('Refused mismatched ' + label + ' before worker data.');
  }
}
let lab, alternate;
try {
  lab = await labTls(1);
  alternate = await labTls(1);
  await test(lab, alternate);
} finally {
  for (const p of children) p.kill();
  await lab?.close();
  await alternate?.close();
  for (const f of ['worker.json', 'prefill', ...Array.from({length: seq}, (_, i) => 'link-' + i + '.json')]) {
    rmSync(join(dir, f), {force: true});
  }
  rmdirSync(dir);
}
