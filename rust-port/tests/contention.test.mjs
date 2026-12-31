import test from 'node:test';
import assert from 'node:assert/strict';
import { quietStart, quiet, trialOrder } from './contention.mjs';

const samples = (...values) => values.map(busyPct => ({ busyPct }));
const arm = { before: samples(32, 34, 35), externalBeforePct: 35, externalAfterPct: 25,
              passes: samples(70, 75), minFreeMiB: 2048 };

test('start requires three consecutive, recent, valid measurements', () => {
  for (const v of [[0,0], [34,36,0], [0,0,0,null], [0,0,undefined], [0,-1,0]]) {
    assert.equal(quietStart(samples(...v)), false);
  }
  assert(quietStart(samples(100,35,0,35)));
});

test('an overloaded control arm, missing sample or background drift disqualifies a round', () => {
  assert(quiet([arm,arm,arm]).qualified);
  for (const [bad, reason] of [
    [{before:samples(35,36,35)}, 'background-before'],
    [{externalAfterPct:null}, 'background-after'],
    [{externalAfterPct:24}, 'background-spread'],
    [{passes:samples(75,75.01)}, 'pass-load'],
    [{passes:samples(null,70)}, 'pass-load'],
    [{minFreeMiB:2047}, 'low-memory'],
  ]) {
    const result = quiet([arm,arm,{...arm,...bad}]);
    assert(!result.qualified && result.reasons.includes(reason));
  }
});

test('paging comparisons balance position bias and reverse alternate rounds', () => {
  assert.deepEqual(trialOrder(1,false,false), ['oracle','rust']);
  assert.deepEqual(trialOrder(2,false,false), ['rust','oracle']);
  assert.deepEqual(trialOrder(1,true,true), ['rust','oracle','demand']);
  const orders = Array.from({length:6}, (_, i) => trialOrder(i+1,true,false));
  assert.equal(new Set(orders.map(o => o.join())).size, 6);
  for (const i of [0,2,4]) assert.deepEqual(orders[i], [...orders[i+1]].reverse());
});
