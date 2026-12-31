import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { closeSync, mkdirSync, mkdtempSync, openSync, rmdirSync, unlinkSync, writeSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { score, workload } from './quality.mjs';

const width = 262144, bytes = width * 4;
const cli = fileURLToPath(new URL('./quality.mjs', import.meta.url));

// Construct actual little-endian vocabulary rows. Reuse one row and clean
// only the two fixture files created under a fresh local test directory.
function traces(t, reference, candidate = reference) {
  const root = fileURLToPath(new URL('../../results/local/', import.meta.url));
  mkdirSync(root, { recursive: true });
  const dir = mkdtempSync(join(root, 'quality-'));
  const paths = [];
  t.after(() => {
    for (const path of paths) unlinkSync(path);
    rmdirSync(dir);
  });
  const buf = Buffer.alloc(bytes);
  for (const rows of [reference, candidate]) {
    const path = join(dir, paths.length + '.f32');
    const fd = openSync(path, 'wx', 0o600);
    paths.push(path);
    try {
      for (const row of rows) {
        buf.fill(0);
        for (const [id, value] of row) buf.writeFloatLE(value, 4*id);
        assert.equal(writeSync(fd, buf), bytes);
      }
    } finally { closeSync(fd); }
  }
  return paths;
}

test('teacher forcing scores the following token, compares the final row and splits targets', t => {
  const ids = [1, 99, 0, 7, 8, 4, 5];
  const files = traces(t, [[[99, 1e20]], [], [], [], [], [], [[3, 1e20]]]);
  const r = score(ids, ...files);
  assert(r.exact);
  assert.equal(r.positions, 7);
  assert.equal(r.values, 7 * width);
  assert.equal(r.top1Agreement, 1);
  assert.equal(r.oracle.logitsSha256, r.candidate.logitsSha256);
  assert.equal(r.meanNllDelta, 0);
  assert.equal(r.candidate.all.targets, 6);
  assert.equal(r.candidate.all.top1Hits, 2);
  assert.equal(r.candidate.all.top5Hits, 3);
  assert.equal(r.candidate.all.top1Rate, 2/6);
  assert.equal(r.candidate.all.top5Rate, 3/6);
  assert.equal(r.candidate.early.targets, 2);
  assert.equal(r.candidate.early.top1Hits, 2);
  assert.equal(r.candidate.late.targets, 2);
  assert.equal(r.candidate.late.top1Hits, 0);
  assert.equal(r.candidate.late.top5Hits, 1);
  assert(Math.abs(r.candidate.all.meanNll - 5*Math.log(width)/6) < 1e-12);
  assert(Math.abs(r.candidate.late.perplexity - width) < 1e-8);
});

test('score includes nonfinite rejection, large equal logits and signed-zero mismatches', t => {
  const files = traces(t, [[[0, 1e20], [1, 1e20]], []], [[[0, 1e20], [1, 1e20]], [[width - 1, -0]]]);
  const r = score([1, 1], ...files);
  assert(!r.exact);
  assert.equal(r.top1Agreement, 1);
  assert.equal(r.oracle.all.perplexity, 2);
  assert.equal(r.oracle.all.top1Hits, 0);
  assert.equal(r.candidate.early, null);
  assert.equal(r.maxAbsError, 0);
  assert.deepEqual(r.firstMismatch, {
    row: 1, id: width - 1, oracleBits: 0, candidateBits: 0x80000000, absError: 0,
  });
  assert.throws(() => score([1, 0], ...traces(t, [[], [[width - 1, NaN]]])), /Nonfinite oracle/);
  assert.throws(() => score([1, 0], ...traces(t, [[], []], [[[0, Infinity]], []])), /Nonfinite candidate/);
});

test('prefixes and pass selection are explicit and require complete traces', t => {
  const files = traces(t, [[], [], []], [[], [], [], [], [], [[2, 6]]]);
  const ids = [1, 5, 2];
  assert(score(ids, ...files).exact);
  assert(score(ids, ...files, { candidatePass: 2, positions: 2 }).exact);
  const r = score(ids, ...files, { candidatePass: 2 });
  assert.equal(r.bitMismatches, 1);
  assert.equal(r.maxAbsError, 6);
  assert.equal(r.top1Agreement, 2/3);
  assert.equal(r.meanNllDelta, 0);
  assert.deepEqual(r.firstTop1Mismatch, { row: 2, oracleId: 0, candidateId: 2 });
  assert.throws(() => score(ids, ...files, { oraclePass: 2 }), /Pass not present/);
  assert.throws(() => score(ids, ...files, { positions: 4 }), /Invalid prefix/);
  assert.throws(() => score([1, 2], ...files), /Incomplete/);
  assert.throws(() => score(ids, files[0], files[0]), /distinct/);
  for (const bad of [[1], [1, -1], [1, width], [1, 0.1], new Array(4097).fill(1)]) {
    assert.throws(() => score(bad, ...files), /Invalid token/);
  }
});

test('CLI returns failure and diagnostics for a changed ranking and NLL', t => {
  const [oracle, candidate] = traces(t, [[[10, 12]], []], [[[10, 1], [1, 4]], [[15, -3]]]);
  const child = spawnSync(process.execPath, [cli, 'score', '--ids', '1,10', '--oracle', oracle,
    '--candidate', candidate, '--probe', '1'], { windowsHide: true, encoding: 'utf8' });
  assert.equal(child.status, 1);
  const result = JSON.parse(child.stdout);
  assert.equal(result.bitMismatches, 3);
  assert.equal(result.mismatchedRows, 2);
  assert.equal(result.maxAbsError, 11);
  assert.equal(result.firstMismatch.row, 0);
  assert.equal(result.firstMismatch.id, 1);
  assert.equal(result.oracle.all.top1Hits, 1);
  assert.equal(result.candidate.all.top1Hits, 0);
  assert(result.meanNllDelta > 0);
  assert.equal(result.probe.position, 1);
  assert.equal(result.probe.target, 10);
  assert.equal(result.probe.oracle.rank, 1);
  assert.equal(result.probe.candidate.rank, 2);
  assert.equal(result.probe.candidate.top, 1);
  assert(result.probe.candidate.probability < result.probe.oracle.probability);
  for (const probe of [0, 2, 0.5]) {
    assert.throws(() => score([1, 10], oracle, candidate, { probe }), /Probe/);
  }
});

test('workload is deterministic across lengths and includes code and prose', () => {
  const short = workload(128);
  assert(short.includes('Mira') && short.includes('def high_days'));
  assert(workload(4096).startsWith(short));
  assert.equal(short, workload(128));
});
