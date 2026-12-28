import assert from 'node:assert/strict';
import { test } from 'node:test';
import { aggregate, bank, committed, link, locality } from './feasibility.mjs';
import { nano, size, checkMixedRun } from './nano.mjs';
const approx = (a,b) => assert.ok(Math.abs(a-b)<1e-7, [a,b].join(' vs '));
test('pinned Nano trunk, layouts and native draft budget', () => {
  const s = size();
  assert.deepEqual([s.gdp,s.sparse,s.dense,s.routed], [32,8,4,28]);
  assert.equal(s.expertPlacements,14336);
  assert.equal(s.coreGiB,44.625);
  assert.equal(s.stageFP32Bytes,36864);
  assert.equal(s.wholeExpertBF16Bytes,860160);
  assert.equal(s.splitExpertBF16Bytes,5447680);
  const m=bank({layers:s.routed,rttMs:12,k:nano.mtpProposals,accept:.8});
  assert.equal(m.waitMs,672);
  approx(m.remainingMs,-81.6);
});
test('mixed run records require useful work from both vendors on the same step', () => {
  for (const order of [['cuda','hip'],['hip','cuda']]) {
    const rows=order.map((backend,stage)=>({request:'public-1',step:0,stage,
      profile:'fixture',revision:nano.revision,backend,fallback:false,consumed:true,
      completedRows:4,deviceMs:2}));
    assert.ok(checkMixedRun(rows,order));
    for (const change of [{backend:order[0]},{step:1},{profile:'other'},{fallback:true},
        {request:'other'},{revision:'old'},{completedRows:0},{deviceMs:0},{consumed:false}]) {
      assert.equal(checkMixedRun([rows[0],{...rows[1],...change}],order),false);
    }
  }
});
test('ordinary step, rejection, perfect and partial acceptance', () => {
  assert.equal(committed(0,.8), 1);
  assert.equal(committed(8,0), 1);
  assert.equal(committed(16,1), 17);
  approx(committed(8,.8), 4.32891136);
});
test('sequential network barriers and threshold', () => {
  assert.equal(bank({layers:24,rttMs:30}).waitMs,1440);
  assert.equal(bank({layers:60,rttMs:30}).waitMs,3600);
  const s = bank({layers:32,rttMs:12,k:8,accept:.8,localTPS:2.5});
  approx(s.remainingMs, 97.782272);
  approx(s.maxRttForDoubleMs, s.maxRttMs);
  assert.equal(bank({layers:48,rttMs:30,rounds:1}).waitMs,1440);
});
test('duplex bounds with decimal MB and megabits per second', () => {
  const s = link({upMB:4.59*512,downMB:4.59*512,upMbps:50,downMbps:500});
  approx(s.floorMs, 376012.8);
  approx(s.serialMs, 413614.08);
  assert.equal(link({upMB:0,downMB:0,upMbps:100,downMbps:100,barriers:64,rttMs:30}).floorMs,1920);
});
test('locality and unique experts are distinct', () => {
  const s=locality({layers:48,topK:8,experts:128,hit:.99});
  approx(s.remoteLayersPerRow,3.7082547);
  approx(locality({layers:48,topK:8,experts:128,hit:.99,rows:9}).remoteLayersPerSweep,24.72041423);
  assert.equal(s.uniformUnion,8);
  approx(locality({layers:32,topK:2,experts:8,hit:.9,rows:9}).uniformUnion,7.39932251);
});
test('count failed attempts and use ratio of totals', () => {
  const s=aggregate([{committed:2,elapsedMs:180,upBytes:600,downBytes:30},
                     {committed:0,elapsedMs:20,upBytes:10,downBytes:0}]);
  assert.equal(s.usefulTPS,10);
  assert.equal(s.upBytesPerToken,305);
});
test('keep all-failure runs', () => {
  const s=aggregate([{committed:0,elapsedMs:1,upBytes:1,downBytes:1}]);
  assert.equal(s.usefulTPS,0);
  assert.equal(s.upBytes,1);
  assert.equal(s.upBytesPerToken,null);
});
test('invalid inputs fail closed', () => {
  assert.throws(()=>committed(1.1,1));
  assert.throws(()=>committed(1,1.1));
  assert.throws(()=>bank({layers:0,rttMs:1}));
  assert.throws(()=>link({upMB:0,downMB:0,upMbps:0,downMbps:1}));
  assert.throws(()=>aggregate([]));
  assert.throws(()=>aggregate([{committed:1,elapsedMs:0,upBytes:1,downBytes:1}]));
});
