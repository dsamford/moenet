import test from 'node:test';
import assert from 'node:assert/strict';
import {draftOpportunities,gatedWidth,lookupProposal} from '../tools/gpu-draft-opportunities.mjs';

const key=[1,2,3,4],tail=[5,6,7,8,9,10,11],block=[...key,...tail];
const prefix=[...block,...block,...key];
const fixed=tokens=>({
  kind:'moenet-strict-gpu-v2',strictGpu:true,draftMode:'fixed',maxDraft:3,
  promptTokens:100,outputTokens:tokens.length,generatedTokens:tokens.length,tokens,stop:'cap',
  steps:tokens.slice(1).map((_,i)=>({position:100+i,proposals:i===tokens.length-2?[]:[999],
    accepted:0,committed:1,ms:50}))
});

test('lookup requires two disjoint historical keys and matching continuations',()=>{
  assert.deepEqual(lookupProposal(prefix,100),tail);
  assert.deepEqual(lookupProposal([...block,...key],100),[]);
  assert.deepEqual(lookupProposal(Array(25).fill(1),100),[]);
  assert.deepEqual(lookupProposal(Array(26).fill(1),100),Array(7).fill(1));
  assert.deepEqual(lookupProposal(prefix,prefix.length+5),tail.slice(0,4));
  assert.deepEqual(lookupProposal(prefix,prefix.length+4),[]);
  const changed=block.with(8,999);
  assert.deepEqual(lookupProposal([...block,...changed,...key],100),tail.slice(0,4));
  // Do not select older agreeing sources if the latest continuation differs.
  assert.deepEqual(lookupProposal([...block,...block,...block.with(4,77),...key],100),[]);
});

test('future answers can change match counts but cannot choose or extend a proposal',()=>{
  const tokens=[...prefix,...tail,100];
  const a=draftOpportunities(fixed(tokens));
  const b=draftOpportunities(fixed(tokens.with(prefix.length,777)));
  for(const r of [a,b]) {
    assert.equal(r.lookup.rounds,1);
    assert.equal(r.lookup.proposed,7);
    assert.equal(r.lookup.originalAccepted,0);
    assert.equal(r.lookup.originalProposed,1);
    assert.equal(r.weakMargin.available,false);
    assert.match(r.interpretation,/No end-to-end speedup/);
  }
  assert.equal(a.lookup.matches,7);
  assert.equal(b.lookup.firstMisses,1);
  assert.equal(b.lookup.matches,0);
  // Do not shorten the candidate to fit an analysis cutoff.
  assert.equal(draftOpportunities(fixed(tokens),{through:tokens.length-1}).lookup.rounds,0);
});

test('a weak margin only suppresses proposals after that margin is visible',()=>{
  assert.equal(gatedWidth([100,900,800]),3);
  assert.equal(gatedWidth([100,5000,5000,5000,6000,6000,6000]),4);
  assert.equal(gatedWidth([1000,5000,5000,5000,999,1,1]),5);
  assert.equal(gatedWidth([1000,5000,5000,5000,1000,1000,1000]),7);
});

function trace() {
  return {...fixed([1,2,3,4,5,6,7,8,9,10]),draftMode:'adaptive',draftPolicy:'marginal',maxDraft:7,
    steps:[
      {position:100,proposals:[2,3,4,5,6,17,18],gaps:[4500,4800,12,5100,2200,1300,2300],
        accepted:5,committed:6,ms:200},
      {position:106,proposals:[8,9],gaps:[4999,500],accepted:2,committed:3,ms:160}
    ]};
}

test('counts attempts, censored matches and omitted bytes, prices only useful proposals',()=>{
  const r=draftOpportunities(trace());
  assert.equal(r.meanMsPerCommittedToken,40);
  assert.deepEqual(r.byProposal.map(p=>[p.attempted,p.compared,p.accepted,p.breakEvenMs]),
    [[2,2,2,40],[2,2,2,40],[1,1,1,40],[1,1,1,40],[1,1,1,40],[1,1,0,0],[1,0,0,0]]);
  assert.equal(r.byProposal[6].conditionalAcceptance,null);
  assert.deepEqual(r.byProposal[2].prefixAtLeast4000,{attempted:1,accepted:1});
  assert.deepEqual(r.byProposal[3].prefixBelow1000,{attempted:1,accepted:1});
  assert.equal(r.weakMargin.omittedBytesEachWay,3*36864);
  assert.equal(r.weakMargin.omittedMatches,1);
  assert.equal(r.weakMargin.breakEvenMsPerOmittedRow,40/3);
  const partial=draftOpportunities(trace(),{through:8});
  assert.equal(partial.scoredThrough,7);
  assert.equal(partial.rounds,1);
  assert.equal(partial.meanMsPerCommittedToken,200/6);
});

test('an accepted stop token earns no additional bonus, malformed or forced reports fail closed',()=>{
  const eog={...fixed([1,2,3,4]),outputTokens:8,stop:'eog',
    steps:[{position:100,proposals:[2,3,4],accepted:3,committed:3,ms:90}]};
  const end=draftOpportunities(eog);
  assert.equal(end.byProposal[2].accepted,1);
  assert.equal(end.byProposal[2].breakEvenMs,0);
  assert.throws(()=>draftOpportunities({...trace(),kind:'moenet-prefix-replay-v1'}),/free-generation/);
  assert.throws(()=>draftOpportunities(trace(),{through:11}),/through/);
  for(const update of [{position:110},{accepted:3},{ms:-1},{gaps:[9]},{proposals:[8,91]}]) {
    const row=trace();
    Object.assign(row.steps[1],update);
    assert.throws(()=>draftOpportunities(row),/evidence|gaps/);
  }
});
