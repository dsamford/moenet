// Node 22+, from the checkout root. No checkpoint execution.
// prepare --tokenizer EXE --vocab FIRST_GGUF --rows N   -> CSV with BOS
// score --ids CSV --oracle REFERENCE.f32 --candidate RUST.f32   -> JSON
// Options --oracle-pass 1 --candidate-pass 1 --positions PREFIX_LENGTH
// --probe N reports the rank and probability assigned to ids[N] at row N-1.
// Always supply every forced ID of one pass. --positions limits scoring.
// Both files must be the original unmodified f32 outputs for those IDs.
// Exit 1 on any mismatch, even signed zeros or the last prediction.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const vocab = 262144;
const context = 4096;

function unsigned(text, low, high) {
  assert(/^(0|[1-9]\d*)$/.test(text) && Number(text) >= low && Number(text) <= high,
    'Integer missing or out of range');
  return Number(text);
}

function tokens(csv) {
  assert(typeof csv === 'string' && csv.length <= context * 7, 'Missing or excessive token input');
  const ids = csv.split(',').map(t => unsigned(t, 0, vocab - 1));
  assert(ids.length >= 2 && ids.length <= context, 'Expected 2..4096 tokens');
  return ids;
}

// Original, fixed text for a teacher-forcing smoke test. The first passage
// mixes prose, code and a delayed reference. Longer inputs add varying field
// notes. Template repetition makes this unsuitable as a general quality score.
export function workload(rows) {
  const intro = `On the first morning of the survey, Mira tied a blue ribbon to the third post above the creek. The ribbon marked the highest water level recorded in April. By noon the water had fallen twelve centimeters. She wrote a short function to count the days above the mark.

def high_days(levels, mark):
    return sum(level > mark for level in levels)

The field station had two gauges. One reported depth in meters and the other in centimeters. Before comparing the readings, Mira converted both series to centimeters and checked the timestamps against the paper log.

When the rain stopped, a volunteer found a loose ribbon in the reeds. Mira checked her notebook. The ribbon on the third post was blue, but the one in the reeds was yellow. It had come from a different survey farther upstream.

The first gauge had recorded an empty interval during a battery change. A value of zero would have implied that the creek was dry. The team left the interval blank and added a note explaining why no reading appeared there.`;
  const sites = ['mill', 'stone bridge', 'reed bed', 'orchard', 'footpath', 'landing', 'weir'];
  const weather = ['light rain', 'clear skies', 'dense fog', 'a steady wind', 'high clouds'];
  const notes = [];
  for (let i = 0; i < Math.ceil(rows / 32); i++) {
    const site = sites[i % sites.length];
    const level = 85 + ((37 * i + 12) % 70);
    const change = ((i * 13) % 23) - 10;
    const sky = weather[i % weather.length];
    notes.push(`Day ${i + 1}. At the ${site}, the morning reading was ${level} cm. We worked under ${sky}. By evening the gauge read ${level + change} cm. The next crew will check the ${site} before replacing the chart.`);
  }
  return [intro, ...notes].join('\n\n');
}

function prepare({ tokenizer, vocab: file, rows }) {
  const n = unsigned(rows, 2, context);
  assert(tokenizer && file, 'Expected --tokenizer and --vocab');
  const text = Buffer.from(workload(n));
  const invoke = (args, input) => {
    const child = spawnSync(resolve(tokenizer), args, { input, windowsHide: true, maxBuffer: 2 ** 20 });
    assert(!child.error && child.status === 0, 'Tokenizer command failed');
    return child.stdout;
  };
  const csv = invoke(['tokenize', file], text).toString('utf8').trim();
  const ids = csv.split(',').map(t => unsigned(t, 0, vocab - 1));
  assert(ids.length >= n && ids[0] === 1, 'Expected a complete token sequence starting with BOS');
  const decoded = [];
  // Bound command lengths on Windows even when the corpus exceeds 4096 IDs.
  for (let at = 1; at < ids.length; at += 3900) {
    decoded.push(invoke(['detokenize', file, ids.slice(at, at + 3900).join(',')]));
  }
  assert(Buffer.concat(decoded).equals(text), 'Tokenizer roundtrip failed');
  return ids.slice(0, n).join(',');
}

// Require full trace passes so a truncated run or a mistaken row count
// cannot shift the comparison. Pass numbers start at one, rows at zero.
function trace(fd, rows, pass) {
  const file = fstatSync(fd, { bigint: true });
  const passes = Number(file.size) / (rows * vocab * 4);
  assert(file.isFile() && Number.isInteger(passes) && passes >= 1 && passes <= 16, 'Incomplete or excessive trace');
  assert(Number.isInteger(pass) && pass >= 1 && pass <= passes, 'Pass not present');
  const bytes = Buffer.allocUnsafe(vocab * 4);
  const hash = createHash('sha256');
  const stats = () => ({ targets: 0, top1Hits: 0, top5Hits: 0, loss: 0 });
  const all = stats(), early = stats(), late = stats();
  return {
    file, bytes,
    read(row) {
      const pos = ((pass - 1) * rows + row) * bytes.length;
      let done = 0;
      while (done < bytes.length) {
        const n = readSync(fd, bytes, done, bytes.length - done, pos + done);
        assert(n > 0, 'Short logit row');
        done += n;
      }
      hash.update(bytes);
    },
    observe({ loss, rank }, row, targets, segment) {
      if (row >= targets) return;
      function add(s) {
        s.targets++;
        s.loss += loss;
        s.top1Hits += Number(rank === 1);
        s.top5Hits += Number(rank <= 5);
      }
      add(all);
      if (row < segment) add(early);
      if (row >= targets - segment) add(late);
    },
    finish() {
      const end = fstatSync(fd, { bigint: true });
      assert(end.size === file.size && end.mtimeNs === file.mtimeNs, 'Trace changed while scoring');
      function metrics({ targets, top1Hits, top5Hits, loss }) {
        if (!targets) return null;
        const meanNll = loss / targets;
        const ppl = Math.exp(meanNll);
        return { targets, top1Hits, top5Hits, top1Rate: top1Hits/targets,
          top5Rate: top5Hits/targets, meanNll, perplexity: Number.isFinite(ppl) ? ppl : null };
      }
      return { pass, passes, logitsSha256: hash.digest('hex'),
        all: metrics(all), early: metrics(early), late: metrics(late) };
    },
  };
}

// The fork writes one full row *after* consuming each input. The observation
// for row i is token i+1, including across all context and segment boundaries.
// Ascending token ID breaks ties. The last row only contributes to parity.
function predict(bytes, target, row, source) {
  let best = -Infinity, top = 0;
  for (let i = 0; i < vocab; i++) {
    const x = bytes.readFloatLE(4*i);
    if (!Number.isFinite(x)) throw Error('Nonfinite ' + source + ' logit at row ' + row + ', ID ' + i);
    if (x > best) { best = x; top = i; }
  }
  if (target === undefined) return { top };
  const y = bytes.readFloatLE(4*target);
  let rank = 1, sum = 0, correction = 0;
  for (let i = 0; i < vocab; i++) {
    const x = bytes.readFloatLE(4*i);
    if (x > y || (x === y && i < target)) rank++;
    const term = Math.exp(x - best) - correction;
    const next = sum + term;
    correction = (next - sum) - term;
    sum = next;
  }
  return { top, rank, loss: (best - y) + Math.log(sum) };
}

export function score(ids, oracle, candidate, { oraclePass = 1, candidatePass = 1, positions = ids.length, probe } = {}) {
  assert(Array.isArray(ids) && ids.length >= 2 && ids.length <= context &&
    ids.every(t => Number.isInteger(t) && t >= 0 && t < vocab), 'Invalid token IDs');
  assert(Number.isInteger(positions) && positions >= 2 && positions <= ids.length, 'Invalid prefix length');
  assert(probe === undefined || (Number.isInteger(probe) && probe >= 1 && probe < positions),
    'Probe must name an observed next token within the scored prefix');
  let observation;
  assert(oracle && candidate, 'Expected --oracle and --candidate');
  const left = openSync(oracle, 'r');
  let right;
  try {
    right = openSync(candidate, 'r');
    const a = trace(left, ids.length, oraclePass), b = trace(right, ids.length, candidatePass);
    assert(a.file.dev !== b.file.dev || a.file.ino !== b.file.ino, 'Expected distinct oracle and candidate files');
    const targets = positions - 1;
    const segment = targets < 2 ? 0 : Math.max(1, Math.floor(targets/3));
    const idsSha256 = createHash('sha256').update(ids.slice(0, positions).join(',')).digest('hex');
    let bitMismatches = 0, mismatchedRows = 0, top1Matches = 0, maxAbsError = 0;
    let firstMismatch = null, firstTop1Mismatch = null;
    for (let row = 0; row < positions; row++) {
      a.read(row);
      b.read(row);
      const same = a.bytes.equals(b.bytes);
      const observed = row < targets ? ids[row + 1] : undefined;
      const x = predict(a.bytes, observed, row, 'oracle');
      const y = same ? x : predict(b.bytes, observed, row, 'candidate');
      if (row + 1 === probe) {
        const report = ({ top, rank, loss }) => ({ top, rank, probability: Math.exp(-loss) });
        observation = { position: probe, target: observed, oracle: report(x), candidate: report(y) };
      }
      if (x.top === y.top) top1Matches++;
      else firstTop1Mismatch ??= { row, oracleId: x.top, candidateId: y.top };
      a.observe(x, row, targets, segment);
      b.observe(y, row, targets, segment);
      if (!same) {
        mismatchedRows++;
        for (let id = 0; id < vocab; id++) {
          const off = 4*id;
          const u = a.bytes.readUInt32LE(off), v = b.bytes.readUInt32LE(off);
          if (u === v) continue;
          bitMismatches++;
          const absError = Math.abs(a.bytes.readFloatLE(off) - b.bytes.readFloatLE(off));
          firstMismatch ??= { row, id, oracleBits: u, candidateBits: v, absError };
          maxAbsError = Math.max(maxAbsError, absError);
        }
      }
    }
    const ref = a.finish(), rust = b.finish();
    return { metric: 'teacher-forced next token', idsSha256, positions, vocab, values: positions*vocab,
      exact: bitMismatches === 0, mismatchedRows, bitMismatches, firstMismatch, maxAbsError,
      top1Matches, top1Agreement: top1Matches/positions, firstTop1Mismatch,
      targets, segmentTargets: segment, meanNllDelta: rust.all.meanNll - ref.all.meanNll,
      oracle: ref, candidate: rust, probe: observation };
  } finally {
    closeSync(left);
    if (right !== undefined) closeSync(right);
  }
}

function main() {
  assert(Number(process.versions.node.split('.')[0]) >= 22, 'Requires Node 22+');
  const [command, ...args] = process.argv.slice(2);
  const names = command === 'prepare' ? ['tokenizer', 'vocab', 'rows'] :
    ['ids', 'oracle', 'candidate', 'oracle-pass', 'candidate-pass', 'positions', 'probe'];
  const { values } = parseArgs({ args, options: Object.fromEntries(names.map(k => [k, { type:'string' }])) });
  if (command === 'prepare') return console.log(prepare(values));
  assert.equal(command, 'score', 'Expected prepare or score');
  const ids = tokens(values.ids);
  const result = score(ids, values.oracle, values.candidate, {
    oraclePass: unsigned(values['oracle-pass'] ?? '1', 1, 16),
    candidatePass: unsigned(values['candidate-pass'] ?? '1', 1, 16),
    positions: unsigned(values.positions ?? String(ids.length), 2, ids.length),
    probe: values.probe === undefined ? undefined : unsigned(values.probe, 1, ids.length-1),
  });
  console.log(JSON.stringify(result, null, 2));
  if (!result.exact) process.exitCode = 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
