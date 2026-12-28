import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {check} from '../tools/spec-check.mjs';
import {summarize} from '../tools/adaptive-summary.mjs';
import {inspect} from '../tools/network-sensitivity.mjs';
import {profiles,residential} from '../runtime/wan/network.mjs';
import {defaults} from '../runtime/wan/net-cost.mjs';

const read=name=>JSON.parse(readFileSync(new URL(name,import.meta.url),'utf8'));
const base=read('../results/network-local.json');
const wan=read('../results/network-wan.json');

test('held-out network study covers all 28 routed blocks, three WAN modes and exact greedy outputs',()=>{
  assert.deepEqual(base.inputs,read('../tools/network-prompts.json'));
  assert.equal(base.rows.length,16);
  assert.equal(wan.rows.length,24);
  assert.equal(wan.placement,'simulated');
  assert.deepEqual(wan.links,{residential:residential(read('../tools/residential.json')),gig8:profiles.gig8});
  assert.deepEqual(wan.policy,defaults);
  assert.deepEqual(wan.layout.banks.map(b=>b.blocks.length),[7,7,7,7]);
  assert.equal(wan.count,28);
  assert.equal(wan.recovery.network.calls,28*(wan.recovery.passes+1));
  const groups=summarize(base,wan);
  assert.equal(groups.length,10);
  for(const r of [...base.rows,...wan.rows]) {
    assert.equal(r.cap,64);
    assert.ok(r.matchesGreedy&&r.matchesLogits);
    assert.equal(r.replayRows,0);
    assert.equal(r.logitHashes.length,r.generatedTokens);
  }
  for(const g of groups.filter(g=>g.link!=='local')){
    assert.equal(g.calls*g.requests,(g.passes+g.requests)*28);
    assert.equal(g.width0+g.width1+g.width2+g.width3,g.passes);
    assert.ok(g.rollbacks>0);
  }
});

test('changing the price of the same prefix changes measured draft decisions',()=>{
  const groups=summarize(base,wan).filter(g=>g.k==='net');
  const depths=groups.map(g=>g.proposed/g.passes);
  assert.ok(new Set(depths).size===3);
  const sensitivity=inspect(base,wan);
  assert.equal(sensitivity.length,17);
  const choice=name=>sensitivity.find(r=>r.condition===name);
  assert.ok(choice('rtt30_up5_down300').meanDepth<choice('rtt30_up8000_down300').meanDepth);
  assert.ok(choice('rtt12_up100_down300').meanDepth<choice('rtt60_up100_down300').meanDepth);
  for(const row of sensitivity) {
    assert.equal(row.positions,sensitivity[0].positions);
    assert.equal(row.positions,row.depth1+row.depth2+row.depth3);
  }
});

test('reject forged costs, changed confidence, missing evidence and a changed target after rollback',()=>{
  for(const change of [
    (r,b)=>r.cost.fixedUs++,
    (r,b)=>r.cost.rowUs++,
    (r,b)=>r.cost.extraUs++,
    (r,b)=>delete b.policy,
    (r,b)=>b.policy.version='unknown',
    (r,b)=>b.policy.estimate=b.links.residential,
    (r,b)=>r.network.workers[2].calls++,
    (r,b)=>r.steps[0].gaps[0]++,
    (r,b)=>{const i=r.steps.findIndex(s=>s.trimmed>0);
      const next=1+r.steps.slice(0,i+1).reduce((n,s)=>n+s.committed,0);
      r.logitHashes[next]='0'.repeat(64);},
    (r,b)=>b.rows.pop()
  ]) {
    const b=structuredClone(wan);
    change(b.rows.find(r=>r.k==='net'&&r.trimmed>0),b);
    assert.throws(()=>summarize(base,b));
  }
  const b=structuredClone(wan);
  b.rows.find(r=>r.k==='net').cost.fixedUs=0;
  assert.throws(()=>check(base,b),/cost/);
});
