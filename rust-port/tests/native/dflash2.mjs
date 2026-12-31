// node rust-port/tests/native/dflash2.mjs --runner EXE --template PLAN.json --id NAME
// Synthetic Nano readouts, no target generation. Each replay starts a clean worker.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync, mkdtempSync, readFileSync, realpathSync, rmdirSync, unlinkSync, writeFileSync} from 'node:fs';
import {cpus, tmpdir} from 'node:os';
import {isAbsolute, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const targetSha256 = 'ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347';
// Independent NumPy CPU calculation for the pinned tlwu BF16 drafter with
// this Q8_0 embedding/head. Values include the learned top-32 corrections.
const tokens = [2407,1046,1380,1050,1058,5183,1327,3682,2134,5183,1452,1119,15264,6185,40838];
const gaps = [529,157,375,1197,288,462,174,459,463,1453,488,1556,506,1434,884];
const width = 5 * 3072;
const states = (start, count) => Array.from({length: count * width},
  (_, i) => (((start * width + i) * 17 + 23) % 2039 - 1019) / 512);
const prefix = [1,42,99];
const pending = 123;
const correction = 517;
const emitted = [tokens[0], tokens[1], correction];

function fixture() {
  const target = [...tokens, 871];
  target[2] = correction;
  return {
    verify: [
      {tokens: prefix, pending, states: states(0, 3), depth: 15},
      {position: 3, target, states: states(3, 16), depth: 3},
    ],
    replay: [{
      tokens: [...prefix, pending, ...tokens.slice(0, 2)],
      pending: correction, states: states(0, 6), depth: 3,
    }],
  };
}

function check(row, position, depth, accepted) {
  assert.equal(row.drafter, 'dflash2');
  assert.equal(row.position, position);
  assert.deepEqual(row.emitted, accepted);
  assert.equal(row.tokens.length, depth);
  assert.equal(row.gaps.length, depth);
  assert(row.tokens.every(t => Number.isInteger(t) && t >= 0 && t < 262144));
  assert(row.gaps.every(g => Number.isInteger(g) && g >= 0 && g <= 100000));
  assert.match(row.sha256, /^[0-9a-f]{64}$/);
  assert.match(row.stateSha256, /^[0-9a-f]{64}$/);
  assert(Number.isSafeInteger(row.timing_ns) && row.timing_ns > 0);
  return {tokens: row.tokens, gaps: row.gaps, sha256: row.sha256, stateSha256: row.stateSha256};
}

function compare({verify, replay}) {
  assert.equal(verify.length, 2);
  assert.equal(replay.length, 1);
  const first = check(verify[0], 3, 15);
  assert.deepEqual(first.tokens, tokens, 'CPU selector token mismatch');
  // The independent NumPy oracle uses a different FP32 reduction tree.
  // Keep the two GPU profiles and the clean replay byte-exact below.
  const gapDelta = Math.max(...first.gaps.map((g, i) => Math.abs(g - gaps[i])));
  assert(gapDelta <= 2, 'CPU selector milli-gap delta ' + gapDelta);
  first.maxCpuMilliGapDelta = gapDelta;
  const next = check(verify[1], 6, 3, emitted);
  assert.deepEqual(next, check(replay[0], 6, 3), 'rejected suffix changed the replay');
  return {first, next};
}

function sample() {
  return cpus().reduce(([idle,total], {times: t}) =>
    [idle + t.idle, total + t.idle + t.user + t.sys + t.nice + t.irq], [0,0]);
}

function run(runner, template, path, requests) {
  const plan = {...template, state_digest: true, device: {...template.device, path}};
  delete plan.rounds;
  const dir = mkdtempSync(join(tmpdir(), 'moenet-dflash2-'));
  const file = join(dir, 'plan.json');
  writeFileSync(file, JSON.stringify(plan), {flag: 'wx', mode: 0o600});
  const timing = {};
  function session(kind) {
    const input = requests[kind].map(x => JSON.stringify(x) + '\n').join('');
    const [idle, total] = sample();
    const start = performance.now();
    const result = spawnSync(runner, ['draft-serve', file],
      {input, encoding: 'utf8', windowsHide: true, timeout: 600000, maxBuffer: 4 << 20});
    const wallMs = Math.round(performance.now() - start);
    const [nowIdle, nowTotal] = sample();
    if (result.error) throw result.error;
    assert.equal(result.status, 0, `${path} ${kind} failed: ${result.stderr.slice(-1500)}`);
    const rows = result.stdout.trim().split(/\r?\n/).map(s => JSON.parse(s));
    const cpuPct = nowTotal > total ? Math.round(1000 * (1 - (nowIdle - idle) / (nowTotal - total))) / 10 : null;
    timing[kind] = {wallMs, cpuPct, roundNs: rows.map(r => r.timing_ns)};
    return rows;
  }
  try {
    const results = compare({verify: session('verify'), replay: session('replay')});
    return {results, timing};
  } finally {
    unlinkSync(file);
    rmdirSync(dir);
  }
}

function selfTest() {
  const {verify, replay} = fixture();
  assert.equal(verify[1].target.length, 16);
  assert.notEqual(verify[1].target[2], tokens[2]);
  assert.deepEqual(replay[0].states, [...verify[0].states, ...verify[1].states.slice(0, 3 * width)]);
  const first = {drafter: 'dflash2', position: 3, tokens, gaps, timing_ns: 1,
    sha256: 'a'.repeat(64), stateSha256: 'b'.repeat(64)};
  const next = {...first, position: 6, tokens: tokens.slice(0,3), gaps: gaps.slice(0,3)};
  const data = {verify: [first, {...next, emitted}], replay: [next]};
  compare(data);
  for (const [i, key, value] of [[0,'gaps',Array(15).fill(0)], [0,'tokens',Array(15).fill(0)],
    [1,'emitted',tokens.slice(0,3)], [1,'stateSha256','f'.repeat(64)], [1,'sha256','c'.repeat(64)]]) {
    const bad = structuredClone(data);
    bad.verify[i][key] = value;
    assert.throws(() => compare(bad));
  }
  console.log('Passed synthetic DFlash2 fixture and verification checks.');
}

function main() {
  const {values: v} = parseArgs({options: {
    runner: {type:'string'}, template: {type:'string'}, id: {type:'string'}, 'self-test': {type:'boolean'},
  }});
  if (v['self-test']) return selfTest();
  assert.match(v.id ?? '', /^[a-zA-Z0-9_-]{1,60}$/);
  const runner = realpathSync(v.runner);
  const plan = JSON.parse(readFileSync(v.template, 'utf8').replace(/^\uFEFF/, ''));
  assert.equal(plan.family, 'nano');
  assert(['auto', 'dflash2'].includes(plan.strategy ?? 'auto'));
  assert.equal(plan.dflash2.target.length, 1);
  assert.equal(plan.dflash2.target[0].sha256, targetSha256);
  assert(isAbsolute(plan.dflash2.target[0].file) && isAbsolute(plan.dflash2.checkpoint));
  const dir = join(root, 'results/local', v.id);
  mkdirSync(dir, {mode: 0o700});
  const workerSha256 = createHash('sha256').update(readFileSync(runner)).digest('hex');
  const requests = fixture();
  const matrix = run(runner, plan, 'matrix', requests);
  const direct = run(runner, plan, 'direct', requests);
  assert.deepEqual(matrix.results, direct.results, 'direct vs matrix mismatch');
  const summary = {family: plan.family, backend: plan.device.backend, product: plan.device.product,
    workerSha256, targetSha256, syntheticReadouts: true, matchedOracle: 15, emitted, rollback: 13,
    ...matrix.results, matrix: matrix.timing, direct: direct.timing};
  writeFileSync(join(dir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', {flag:'wx', mode:0o600});
  console.log('Passed 15 exact IDs and CPU gap bounds, forced rollback, clean replay and matrix/direct hashes.');
}
main();
