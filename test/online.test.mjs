import assert from 'node:assert/strict';
import test from 'node:test';
import {calibration,quote,replayPrice} from '../runtime/wan/online-cost.mjs';
import {validate} from '../runtime/wan/decoder.mjs';
import {config,sequence} from '../runtime/wan/suite.mjs';
import {auditRequest,stepResponse} from '../tools/calibration.mjs';
import {defaults} from '../runtime/wan/net-cost.mjs';

const prior={baseUs:defaults.baseUs,extraUs:defaults.extraUs,fixedUs:0,rowUs:0};
const sample=(draft,base=500000,slope=50000,head=64000)=>{
  const targetUs=base+draft*slope,draftUs=draft*head,elapsedUs=targetUs+draftUs;
  return {draft,targetUs,draftUs,elapsedUs,ms:elapsedUs/1000};
};

test('online uses the same priors and link estimates as net, rotating all four placements',()=>{
  const args=['--dir','split','--control','base.json','--out','new.json','--widths','3,auto,net,online'];
  assert.throws(()=>config(args));
  const c=config([...args,'--mtp','head','--links','residential,gig8']);
  assert.equal(c.policy.calibration,calibration);
  assert.equal(c.policy.baseUs,400000);
  assert.equal(c.policy.extraUs,110000);
  assert.throws(()=>config([...args,'--mtp','head','--peers','remote.json']));
  for(const link of ['residential','gig8']) {
    const rows=sequence(c).filter(r=>r.link===link);
    assert.equal(rows.length,16);
    for(const k of [3,'auto','net','online'])
      assert.deepEqual(rows.flatMap((r,i)=>r.k===k?[i%4]:[]).sort(),[0,1,2,3]);
  }
});

test('first prediction counts fixed and per-row network delays once, including the pending input',()=>{
  const cost={...prior,fixedUs:1029053,rowUs:10240};
  const q=quote(cost,[]);
  assert.deepEqual(q,{samples:0,pairs:0,baseUs:1439293,extraUs:120240,headUs:44000});
  const step={...sample(2),quote:q};
  assert.deepEqual(replayPrice(cost,[],step),{fixedUs:0,rowUs:0,baseUs:1439293,extraUs:120240});
  for(const change of [{targetUs:0},{draftUs:0},{elapsedUs:1},{ms:2},{draftUs:-1},{targetUs:NaN},
    {quote:{...q,baseUs:q.baseUs+1}},{quote:{...q,samples:1}}])
    assert.throws(()=>replayPrice(cost,[],{...step,...change}));
});

test('one width updates the draft and base, leaving the unidentified target slope at its prior',()=>{
  const samples=Array.from({length:4},()=>sample(2));
  assert.deepEqual(quote(prior,samples),
    {samples:4,pairs:0,baseUs:434000,extraUs:120000,headUs:54000});
  const extra=[...samples,sample(3),sample(3)];
  const q=quote(prior,extra);
  assert.equal(q.pairs,0);
  assert.equal(q.extraUs-q.headUs,66000);
});

test('two depths identify a shrunk marginal cost using synchronized target time and evaluated width',()=>{
  const steps=[1,1,1,3,3,3].map(d=>({...sample(d,500000,100000),accepted:0,committed:1}));
  const q=quote(prior,steps);
  assert.equal(q.pairs,3);
  assert.equal(q.extraUs-q.headUs,Math.trunc((4*66000+3*100000)/7));
  assert.equal(q.headUs,56000);
  const bad=[1,1,1,3,3,3].map(d=>sample(d,600000,-100000));
  const floor=quote(prior,bad);
  assert.equal(floor.extraUs-floor.headUs,Math.trunc((4*66000+3*16500)/7));
  // At the minimum prior the target increment is zero. Only the head learns.
  const minimal=quote({...prior,extraUs:1},steps);
  assert.equal(minimal.headUs,2);
  assert.equal(minimal.extraUs,minimal.headUs);
});

test('recent observations respond to sustained delay, reject a single outlier and forget old samples',()=>{
  const a=Array.from({length:12},(_,i)=>sample(i%3+1));
  const slow=a.map(s=>sample(s.draft,1500000));
  const initial=quote(prior,a);
  assert.ok(quote(prior,[...a,...slow]).baseUs>initial.baseUs);
  assert.deepEqual(quote(prior,[...slow,...a]),initial);
  const spike=a.slice();
  spike[0]=sample(1,30000000);
  assert.deepEqual(quote(prior,spike),initial);
  const clamp=quote(prior,Array(12).fill(sample(3,100000000)));
  assert.equal(clamp.baseUs,1300000);
});

function trial(timings) {
  const tokens=[7,8,9,10,11,12,13];
  const steps=timings.map((s,i)=>({...s,quote:quote(prior,timings.slice(0,i)),
    proposals:[tokens[1+2*i]],gaps:[0],accepted:1,committed:2,replay:0,trimmed:0}));
  return {method:'online',k:'online',cap:7,promptTokens:5,generatedTokens:7,tokens,steps,
    firstTokenMs:50,wallMs:50+steps.reduce((n,s)=>n+s.ms,0),cost:prior,
    checkpointBytes:0,syncMs:1,syncRows:9,draftMs:steps.reduce((n,s)=>n+s.draftUs,0)/1000,
    logitHashes:Array(7).fill('a'.repeat(64)),eog:[2],stop:'cap'};
}

test('an unannounced extra 20 ms RTT has no lookahead and changes later estimates without changing evidence',()=>{
  const timings=Array.from({length:20},()=>sample(2));
  const steady={cost:prior,steps:timings.map((s,i)=>({...s,quote:quote(prior,timings.slice(0,i))}))};
  const copy=structuredClone(steady);
  const response=stepResponse(steady,560000);
  assert.equal(response[0],0);
  assert.equal(response[12],420000);
  assert.deepEqual(steady,copy);
});

test('a timing shift can only affect later decisions, and an unchanged width cannot hide a stale quote',()=>{
  const a=trial([sample(1),sample(1),sample(1)]);
  const b=trial([sample(1),sample(1,1200000),sample(1)]);
  validate(a,'online',7);
  validate(b,'online',7);
  assert.deepEqual(a.steps.slice(0,2).map(s=>s.quote),b.steps.slice(0,2).map(s=>s.quote));
  assert.notDeepEqual(a.steps[2].quote,b.steps[2].quote);
  assert.equal(auditRequest(a).length,1);
  b.steps[2].quote=a.steps[2].quote;
  assert.throws(()=>validate(b,'online',7),/quote/);
  assert.throws(()=>validate({...a,draftMs:1},'online',7),/clock/);
  assert.throws(()=>validate({...a,cost:undefined},'online',7));
});
