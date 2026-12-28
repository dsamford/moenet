import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {validate,methodFor,maxDepth} from '../runtime/wan/decoder.mjs';
import {config,sequence,compare,recoveryReference} from '../runtime/wan/suite.mjs';
import {check} from '../tools/spec-check.mjs';
import {summarize,sensitivity} from '../tools/adaptive-summary.mjs';
import {profiles} from '../runtime/wan/network.mjs';

const digest='b'.repeat(64);
const step=(proposals,gaps,accepted,committed=accepted+1,trimmed=proposals.length-accepted)=>({
  draft:proposals.length,proposals,gaps,accepted,committed,trimmed,ms:20,replay:0});
function sample(tokens,steps) {
  const n=tokens.length;
  return {method:'adaptive',k:'auto',cap:n,steps,tokens,generatedTokens:n,promptTokens:3,
    checkpointBytes:0,stop:tokens.at(-1)===2?'eog':'cap',eog:[2],logitHashes:tokens.map(()=>digest),
    syncRows:3+n-1-(steps.at(-1)?.committed??0),draftMs:steps.some(s=>s.draft)?1:0,
    syncMs:1,wallMs:100,firstTokenMs:10};
}

test('adaptive width is opt-in, requires MTP, and cannot inject probes into timing',()=>{
  const base=['--model','a','--out','test.json','--widths','0,3,auto'];
  const args=[...base,'--mtp','b','--probe-recovery'];
  const c=config(args);
  assert.equal(methodFor('auto'),'adaptive');
  assert.equal(maxDepth('auto'),3);
  assert.deepEqual(c.widths,[0,3,'auto']);
  assert.deepEqual(sequence(c).map(x=>x.k),Array(4).fill([0,3,'auto']).flat());
  assert.throws(()=>config(base));
  assert.throws(()=>config([...args,'--tokens','13']));
  assert.throws(()=>config(['--model','a','--out','test.json','--mtp','b','--widths','0,probe']));
});

test('conditional confidence learns from verified positions only and resets across requests',()=>{
  const r=sample([7,10,11,12,13,14,15,16,17],[
    step([9,8,18],[1000,1300,1],0), // reject first, later evidence censored
    step([11],[1249],1),           // trust[0]=1 requires 1250
    step([13,14,15],[1000,1300,1],3), // trust[0]=2, trust[1] still 2
    step([],[],0)
  ]);
  for(let i=0;i<2;i++) {
    const s=validate(r,'auto',9);
    assert.equal(s.accepted,4);
    assert.equal(s.trimmed,3);
    assert.equal(s.passes,4);
    assert.equal(s.replayRows,0);
  }
  for(const [i,j,g] of [[0,0,999],[1,0,1250],[2,1,1299],[0,2,-5]]) {
    const bad=structuredClone(r);
    bad.steps[i].gaps[j]=g;
    assert.throws(()=>validate(bad,'auto',9));
  }
  assert.throws(()=>validate({...r,logitHashes:undefined},'auto',9));
  assert.throws(()=>validate({...r,method:'mtp'},3,9),/depth/);
});

test('end-of-generation can occur at prefill, in an accepted draft, at correction or bonus',()=>{
  const early=sample([2],[]);
  const terminal=sample([7,8,2],[step([8,2],[1800,2000],2,2)]);
  const correction=sample([7,2],[step([11,12],[1800,10],0,1,0)]);
  const bonus=sample([7,8,2],[step([8],[50],1)]);
  for(const r of [early,terminal,correction,bonus]) {
    validate(r,'auto',64);
    assert.throws(()=>validate({...r,stop:'cap'},'auto',64));
    assert.throws(()=>validate({...r,eog:[2,2]},'auto',64));
  }
  assert.throws(()=>validate({...terminal,tokens:[7,8,9],stop:'cap'},'auto',64));
  const noSpace=sample([7,8],[step([],[],0)]);
  assert.equal(validate(noSpace,'auto',2).drafted,0);
  assert.throws(()=>validate(noSpace,'auto',3));
});

test('a single logit change suppresses the performance comparison even with identical tokens',()=>{
  const ref={...sample([7,8],[step([],[],0)]),k:0,workload:'test',tokenHash:'same'};
  const r={...ref,k:'auto',logitHashes:[digest,'f'.repeat(64)]};
  compare([r],[ref]);
  assert.equal(r.matchesGreedy,true);
  assert.equal(r.matchesLogits,false);
  assert.equal(r.firstLogitDifference,1);
  assert.equal(r.speedupVsLocalGreedy,null);
  const full={...ref,workload:'long',cap:64,tokens:Array(14).fill(10),logitHashes:Array(14).fill(digest)};
  const short={...full,workload:'short',tokens:[...full.tokens.slice(0,13),2]};
  assert.equal(recoveryReference([full,short],['short','long'],64),full);
  assert.throws(()=>recoveryReference([short],['short'],64));
});

const read=place=>JSON.parse(readFileSync(new URL('../results/adaptive-'+place+'.json',import.meta.url)));

test('both WAN profiles verify every decision, all expert visits, and subsequent post-rejection logits',()=>{
  const base=read('local'),wan=read('wan');
  const summary=summarize(base,wan);
  assert.equal(wan.placement,'simulated');
  assert.equal(wan.rows.length,16);
  assert.deepEqual(wan.links.gig8,profiles.gig8);
  assert.deepEqual(wan.links.residential.paths.map(p=>p.rttMs),[30,45,12,60]);
  assert.deepEqual(wan.layout.banks.map(b=>b.blocks.length),[7,7,7,7]);
  assert.equal(summary.length,7);
  assert.ok(wan.rows.every(r=>r.matchesLogits&&r.matchesGreedy&&r.generatedTokens===64&&r.stop==='cap'));
  assert.ok(wan.recovery.network.calls>0);
  for(const g of summary) {
    assert.equal(g.tokens,256);
    assert.equal(g.replayRows,0);
    assert.equal(g.width0+g.width1+g.width2+g.width3,g.passes);
    if(g.link!=='local') assert.equal(g.calls*g.requests,(g.passes+g.requests)*28);
    if(g.k==='auto') assert.ok(g.width1&&g.width2&&g.width3);
  }
  const rates=sensitivity(summary);
  assert.deepEqual(rates.map(r=>r.upMbps),[5,25,100,1000,8000]);
  assert.ok(rates[0].adaptiveSavingSeconds>0);
  assert.ok(rates.at(-1).adaptiveSavingSeconds<0);
  for(const row of rates) {
    assert.ok(Math.abs(row.fixedNetworkSeconds-row.adaptiveNetworkSeconds-row.adaptiveSavingSeconds)<1e-9);
  }
});

test('audit rejects hidden extra calls, changed decisions, stale logits and incomplete measurements',()=>{
  const base=read('local'),wan=read('wan');
  for(const mutate of [
    r=>r.recovery.network.workers[1].calls++,
    r=>r.rows[0].steps[0].gaps[0]++,
    r=>r.rows[1].logitHashes[4]=digest,
    r=>r.rows[2].matchesLogits=false,
    r=>r.rows[3].network.decodeRows++,
    r=>r.rows.pop(),
    r=>delete r.recovery
  ]) {
    const bad=structuredClone(wan);
    mutate(bad);
    assert.throws(()=>summarize(base,bad));
  }
});
test('real Nano greedy fingerprints survive all rollback depths and follow-up tokens',()=>{
  const base=read('local'),p=base.recovery;
  assert.equal(check(base,base).length,12);
  assert.deepEqual(p.steps.slice(0,4).map(s=>[s.accepted,s.committed,s.trimmed]),
    [[0,1,3],[1,2,2],[2,3,1],[3,4,0]]);
  const ref=base.rows.find(r=>r.workload===p.workload&&r.k===0);
  assert.deepEqual(p.logitHashes,ref.logitHashes.slice(0,14));
  for(const mutate of [
    q=>q.steps[0].proposals[2]++,
    q=>q.steps[1].trimmed--,
    q=>q.logitHashes[11]=digest,
    q=>q.tokens[13]++
  ]) {
    const bad=structuredClone(base);
    mutate(bad.recovery);
    assert.throws(()=>check(base,bad));
  }
});

test('the local study verifies corrections and the immediately following target rows independently',()=>{
  const base=read('local');
  for(const r of base.rows.filter(r=>r.k)) {
    assert.ok(r.steps.some(s=>s.trimmed>0));
    const bad=structuredClone(r);
    const step=bad.steps.findIndex(s=>s.trimmed>0);
    const next=1+bad.steps.slice(0,step+1).reduce((n,s)=>n+s.committed,0);
    assert.ok(next<bad.tokens.length);
    for(const i of [next-1,next]) {
      const changed=structuredClone(bad);
      changed.logitHashes[i]=digest;
      assert.throws(()=>check(base,{...base,rows:[changed]}),/logits/);
    }
  }
});
