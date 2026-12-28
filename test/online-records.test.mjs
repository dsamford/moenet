import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {check} from '../tools/spec-check.mjs';
import {summarize} from '../tools/adaptive-summary.mjs';
import {calibrationReport,auditRequest,shiftReport} from '../tools/calibration.mjs';
import {profiles,residential} from '../runtime/wan/network.mjs';
import {calibration,quote} from '../runtime/wan/online-cost.mjs';

const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)));
const local=read('../results/online-local.json');
const wan=read('../results/online-wan.json');

test('live calibration covers every task with all four policies over both 28-block paths',()=>{
  assert.deepEqual(local.inputs,read('../tools/network-prompts.json'));
  assert.equal(local.rows.length,20);
  assert.equal(wan.rows.length,32);
  assert.equal(wan.policy.calibration,calibration);
  assert.equal(wan.placement,'simulated');
  assert.equal(wan.count,28);
  assert.deepEqual(wan.layout.banks.map(x=>x.blocks.length),[7,7,7,7]);
  assert.deepEqual(wan.links,{residential:residential(read('../tools/residential.json')),gig8:profiles.gig8});
  assert.equal(summarize(local,wan).length,13);
  for(const r of [...local.rows,...wan.rows]) {
    assert.equal(r.generatedTokens,64);
    assert.ok(r.matchesGreedy&&r.matchesLogits&&r.stop==='cap');
    assert.equal(r.replayRows,0);
    if(r.network) assert.equal(r.network.calls,28*(1+r.passes));
    if(r.k==='online') {
      assert.deepEqual(r.steps[0].quote,quote(r.cost,[]));
      assert.equal(r.steps.at(-1).quote.samples,12);
      assert.ok(r.steps.some(s=>s.quote.baseUs!==r.steps[0].quote.baseUs));
    }
  }
  assert.deepEqual(wan.recovery.steps.slice(0,4).map(s=>s.trimmed),[3,2,1,0]);
});

test('pre-step errors and decision changes are paired on the same online prefixes',()=>{
  const shift=shiftReport(local,wan);
  assert.equal(shift.length,26);
  for(const r of shift) {
    assert.equal(r.extraDelayMs,560);
    if(!r.completedDelayedSteps) assert.equal(r.meanPredictedIncreaseMs,0);
    if(r.completedDelayedSteps===12) assert.ok(r.meanPredictedIncreaseMs>0);
  }
  const groups=calibrationReport(local,wan);
  assert.equal(groups.length,3);
  for(const g of groups) {
    assert.equal(g.requests,4);
    assert.ok(g.observations>0&&g.targetSlopeFits<=g.observations);
    assert.ok(g.deeper+g.shallower<=g.observations);
    assert.ok(g.priorMaeMs>0&&g.onlineMaeMs>0);
  }
  const rows=[...local.rows,...wan.rows].filter(r=>r.k==='online');
  // The network-aware mode uses the identical first quote. Later steps can differ.
  assert.ok(rows.flatMap(auditRequest).some(s=>s.choice!==0));
  const observed=rows.flatMap(r=>r.steps).filter(s=>s.quote.pairs>=3);
  assert.ok(observed.length);
});

test('audit rejects stale prices, invalid native times, misreported group service and changed post-trim logits',()=>{
  for(const change of [
    (r,b)=>delete b.policy.calibration,
    r=>r.steps[0].quote.samples++,
    r=>r.steps[1].quote.extraUs++,
    r=>r.steps[2].quote.headUs++,
    r=>r.steps.at(-1).elapsedUs++,
    r=>r.steps[0].draftUs+=1000,
    r=>r.steps[0].targetUs=1,
    r=>r.network.groupTimings[1].serviceMs++,
    r=>delete r.network.groupTimings,
    r=>{const i=r.steps.findIndex(s=>s.trimmed);
      const next=1+r.steps.slice(0,i+1).reduce((a,s)=>a+s.committed,0);
      r.logitHashes[next]='0'.repeat(64);}
  ]) {
    const altered=structuredClone(wan);
    change(altered.rows.find(r=>r.k==='online'&&r.trimmed),altered);
    assert.throws(()=>check(local,altered));
  }
  assert.throws(()=>summarize(local,{...wan,rows:wan.rows.slice(1)}));
});
