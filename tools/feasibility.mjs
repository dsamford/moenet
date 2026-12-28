// Planning arithmetic only. No network, inference, keys or private input.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
function number(x, name, min = 0, max = Infinity, integer = false) {
  if (!Number.isFinite(x) || x < min || x > max || (integer && !Number.isInteger(x))) {
    throw new RangeError('Invalid ' + name);
  }
  return x;
}
const pos = (x, name) => number(x, name, Number.MIN_VALUE);
const count = (x, name) => number(x, name, 1, 1e6, true);
export function committed(k, accept) {
  number(k, 'draft length', 0, 256, true);
  number(accept, 'conditional acceptance', 0, 1);
  // Standard chain with correction or bonus token, no early EOS.
  let c = 1;
  for (let i = 0; i < k; i++) c = 1 + accept * c;
  return c;
}
export function bank({layers, rttMs, k = 0, accept = 0, goalTPS = 5, localTPS, rounds = 2}) {
  const tokens = committed(k, accept);
  const barriers = count(layers, 'layers') * count(rounds, 'rounds');
  const waitMs = barriers * pos(rttMs, 'RTT');
  const budgetMs = 1000 * tokens / pos(goalTPS, 'goal rate');
  return {
    barriers, tokens, waitMs, ceilingTPS: 1000 * tokens / waitMs,
    remainingMs: budgetMs - waitMs, maxRttMs: budgetMs / barriers,
    ...(localTPS === undefined ? {} : {maxRttForDoubleMs: 500 * tokens / (barriers * pos(localTPS, 'local rate'))})
  };
}
export function link({upMB, downMB, upMbps, downMbps, barriers = 0, rttMs = 0}) {
  const send = 8000 * number(upMB, 'MB sent') / pos(upMbps, 'uplink');
  const receive = 8000 * number(downMB, 'MB received') / pos(downMbps, 'downlink');
  const propagation = number(barriers, 'barriers', 0, 1e6, true) * number(rttMs, 'RTT');
  // Independent necessary bounds, then an illustrative no-overlap schedule.
  return {send, receive, propagation, floorMs: Math.max(send, receive, propagation),
    serialMs: send + receive + propagation};
}
export function locality({layers, topK, experts, hit, rows = 1}) {
  count(experts, 'experts');
  number(topK, 'top K', 1, experts, true);
  number(hit, 'local hit', 0, 1);
  count(layers, 'layers');
  count(rows, 'rows');
  // Two different toy assumptions. The hit model is independent per selection,
  // whereas the union model draws uniform top-k sets independently by row.
  return {remoteLayersPerRow: layers * (1 - hit ** topK),
    remoteLayersPerSweep: layers * (1 - hit ** (topK * rows)),
    uniformUnion: experts * (1 - (1 - topK / experts) ** rows)};
}
export function aggregate(cycles) {
  // Per-cycle actual byte counts and client-observed durations. No token content.
  if (!Array.isArray(cycles) || !cycles.length) throw new RangeError('Expected nonempty array');
  let tokens = 0, ms = 0, up = 0, down = 0;
  for (const c of cycles) {
    tokens += number(c.committed, 'committed', 0, 1e6, true);
    ms += pos(c.elapsedMs, 'elapsedMs');
    up += number(c.upBytes, 'upBytes', 0, Number.MAX_SAFE_INTEGER, true);
    down += number(c.downBytes, 'downBytes', 0, Number.MAX_SAFE_INTEGER, true);
  }
  return {cycles: cycles.length, tokens, ms, upBytes: up, downBytes: down,
    usefulTPS: 1000 * tokens / ms,
    upBytesPerToken: tokens ? up / tokens : null, downBytesPerToken: tokens ? down / tokens : null};
}
function main(file) {
  if (file) {
    console.log(JSON.stringify(aggregate(JSON.parse(readFileSync(file, 'utf8'))), null, 2));
    return;
  }
  console.log('Decode, 32 layers, two dependent rounds each, alpha 0.8. RTT-only ceilings.');
  const rows = [];
  for (const rttMs of [0.5, 2, 12, 30, 60]) {
    for (const k of [0, 8, 16]) {
      const s = bank({layers: 32, rttMs, k, accept: .8, goalTPS: 5, localTPS: 2.5});
      rows.push({rttMs, k, committed: +s.tokens.toFixed(3), waitMs: s.waitMs,
        maxTPS: +s.ceilingTPS.toFixed(3), spareMsAt5TPS: +s.remainingMs.toFixed(1)});
    }
  }
  console.table(rows);
  console.log('Historical 1024-row volume sensitivity, 4.59 decimal MB/row, no compute or propagation.');
  const links = [];
  for (const [upMbps, downMbps] of [[50, 500], [1000, 1000], [10000, 10000]]) {
    for (const share of [.25, .5, .75]) {
      const mb = 1024 * 4.59;
      const s = link({upMB: share * mb, downMB: (1-share) * mb, upMbps, downMbps});
      links.push({upMbps, downMbps, share, floorSec: +(s.floorMs / 1000).toFixed(3),
        serialSec: +(s.serialMs / 1000).toFixed(3)});
    }
  }
  console.table(links);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main(process.argv[2]);
