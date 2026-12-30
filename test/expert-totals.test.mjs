import test from 'node:test';
import assert from 'node:assert/strict';
import {routed,maxContext} from '../runtime/wan/network.mjs';
import {flashRouted,flashId} from '../runtime/wan/flash-model.mjs';
import {extractExpertTotals,validateExpertTotals,summarizeExpertTotals,renderExpertTotals} from '../tools/expert-totals.mjs';

const selects=(n,first=0)=>Array.from({length:512},(_,i)=>i>=first&&i<first+10?n:0);
const entry=(block,phase='verify',evaluatedRows=8,keptRows=5,undecidedRows=0)=>({
  block,phase,evaluatedRows,keptRows,undecidedRows,evaluated:selects(evaluatedRows),kept:selects(keptRows)
});
const worker=(ids,stream=1)=>({stream,complete:true,blocks:ids.flatMap(id=>[entry(id,'prefill',10,10),entry(id)])});
function snapshot() {
  const stream=worker([3],2);
  return {kind:'moenet-expert-stats-v1',model:flashId,complete:true,droppedBatches:0,
    run:'private',modelDigest:'private',startedAt:1,updatedAt:12,device:77,arch:'private',notCounted:['draft'],
    layers:[{block:3,experts:512,topK:10,sharedExperts:1,fingerprint:'private'},{block:6,experts:0}],
    coactivations:[{top:[[1,2,3]]}],totals:[entry(3,'verify',400,123)],
    streams:[{...worker([3]),open:false},{...stream,startedAt:5,updatedAt:10,promptTokens:10,finalPosition:15,
      open:false,blocks:stream.blocks.map(b=>({...b,timing:'private'}))},{...worker([3],3),open:true}]};
}
const invalid=fn=>assert.throws(fn,{name:'Error',message:'Invalid expert totals'});

test('export exactly one stream without private fields, history, or shared references',()=>{
  const p=snapshot(),out=extractExpertTotals(p,2);
  assert.deepEqual(out,worker([3],2));
  p.streams[1].blocks[0].evaluated.fill(0);
  p.streams[1].blocks[0].kept.fill(0);
  assert.deepEqual(out,worker([3],2));
  assert.doesNotMatch(JSON.stringify(out),/private|fingerprint|coactivations|startedAt|promptTokens|timing|finalPosition/);
  assert.equal(extractExpertTotals(p,4),null);
  delete p.streams;
  assert.equal(extractExpertTotals(p,1),null);
});

test('open, dropped or incomplete stream stays incomplete even with valid vectors',()=>{
  assert.equal(extractExpertTotals(snapshot(),3).complete,false);
  for(const mutate of [p=>p.complete=false,p=>p.droppedBatches=1,p=>p.streams[1].complete=false,p=>delete p.streams[1].open]) {
    const p=snapshot();
    mutate(p);
    assert.deepEqual(extractExpertTotals(p,2),{...worker([3],2),complete:false});
  }
});

test('reject ambiguous streams, checker fixtures, unsafe stream numbers and incorrect model block IDs',()=>{
  for(const mutate of [p=>p.kind='private',p=>p.model='synthetic-nano',p=>p.streams.push(p.streams[1]),
    p=>p.streams=Array(6).fill(p.streams[0]),p=>p.streams[1].blocks=[entry(6)],
    p=>p.streams[1].blocks=[entry(10)],p=>p.streams[1].blocks.push(null)]) {
    const p=snapshot();
    mutate(p);
    invalid(()=>extractExpertTotals(p,2));
  }
  const nano={...snapshot(),model:'mistral-5-nano-mxfp4'};
  nano.streams[1].blocks=[entry(10)];
  assert.equal(extractExpertTotals(nano,2).blocks[0].block,10);
  for(const n of [0,-1,2**32,1.25,null,'1',NaN]) invalid(()=>extractExpertTotals(nano,n));
});

test('revalidate untrusted wire counts and reject any additional wire fields',()=>{
  for(const mutate of [w=>w.private='private',w=>w.blocks[0].path='private',w=>w.blocks[0].pairs=[],
    w=>w.blocks[0].evaluated.secret='private',w=>w.stream=0,w=>w.stream='private',w=>w.complete=1,
    w=>delete w.complete,w=>delete w.blocks[0].kept,w=>w.blocks.push(w.blocks[0]),
    w=>w.blocks=Array(109).fill(w.blocks[0]),w=>delete w.blocks[1],w=>w.blocks.push(null),
    w=>w.blocks[0].phase='warmup',w=>w.blocks[0].block=6,w=>w.blocks[0].block='3',
    w=>w.blocks[1].kept.pop(),w=>w.blocks[1].evaluated.push(0),w=>delete w.blocks[0].kept[12],
    w=>w.blocks[1].kept.fill(0),w=>w.blocks[0].evaluated[0]++,w=>w.blocks[0].evaluated[0]=NaN,
    w=>w.blocks[1].undecidedRows=4,w=>w.blocks[1].undecidedRows=-1,w=>w.blocks[1].evaluatedRows=Number.MAX_SAFE_INTEGER,
    w=>w.blocks[1].evaluatedRows=1.2,w=>w.blocks[1].kept=selects(5,1),
    w=>{w.blocks[1].kept[0]--;w.blocks[1].kept[10]++;w.blocks[1].evaluated[1]--;w.blocks[1].evaluated[10]++;}]) {
    const w=worker([3]);
    mutate(w);
    invalid(()=>validateExpertTotals(w));
  }
  invalid(()=>validateExpertTotals(null));
  invalid(()=>validateExpertTotals(worker([10,49])));
  invalid(()=>validateExpertTotals(worker([49]),'nano'));
  invalid(()=>validateExpertTotals(worker([10]),'flash'));
  invalid(()=>validateExpertTotals(worker([3]),'other'));
  const w=worker([49]),copy=validateExpertTotals(w);
  w.blocks[0].evaluated.fill(0);
  assert.deepEqual(copy,worker([49]));
});

test('pending and kept rows respect limits across phases, including the final speculative suffix',()=>{
  const w=worker([]);
  w.blocks=[entry(3,'prefill',maxContext-7,maxContext-7),entry(3,'verify',13,0,7)];
  assert.deepEqual(validateExpertTotals(w),w);
  w.blocks.push(entry(3,'inference',1,0,1));
  invalid(()=>validateExpertTotals(w));
  w.blocks.pop();
  w.blocks[0]=entry(3,'prefill',maxContext,maxContext);
  invalid(()=>validateExpertTotals(w));
  w.blocks=[entry(3,'inference',8,0,8)];
  invalid(()=>validateExpertTotals(w));
});

for(const [model,ids,count] of [['nano',routed,28],['flash',flashRouted,36]]) {
  test(model+' aggregates routed blocks across workers with independent stream numbers and owner-local expert IDs',()=>{
    const a=worker(ids.slice(0,2),1),b=worker(ids.slice(2),99);
    a.blocks[1].kept=selects(5,502);
    a.blocks[1].evaluated=selects(5,502).map((n,i)=>n+(i<10?3:0));
    const s=summarizeExpertTotals([b,a],model);
    assert.equal(s.complete,true);
    assert.equal(s.expectedBlocks,count);
    assert.equal(s.observedBlocks,count);
    assert.deepEqual(s.selections,{evaluated:180*count,kept:150*count,rejected:30*count,undecided:0});
    assert.deepEqual(s.phases.map(p=>[p.phase,p.coverage,p.rejectedRows]),[['prefill',count,0],['verify',count,3*count]]);
    assert.deepEqual(s.blocks.filter(b=>b.phase==='verify').map(b=>b.block),[...ids]);
    assert.equal(s.blocks.some(b=>b.block===6),false);
    assert.doesNotMatch(JSON.stringify(s),/stream|arch|device/);
    const text=renderExpertTotals(s);
    assert.match(text,/complete/);
    assert.match(text,/Block 3  evaluated rows 8 .*top kept 502 × 5/);
    assert.match(text,/Draft model work is excluded/);
    assert.doesNotMatch(text,/NaN|undefined|Infinity/);
  });
}

test('duplicate ownership excludes the entire ambiguous block and cannot count it a third time',()=>{
  const a=worker(routed),b=worker([3]),c=worker([3]);
  b.blocks.pop();
  const s=summarizeExpertTotals([a,b,c],'nano');
  assert.equal(s.complete,false);
  assert.equal(s.observedBlocks,27);
  assert.deepEqual(s.duplicateBlocks,[3]);
  assert.deepEqual(s.missingBlocks,[]);
  assert.equal(s.selections.evaluated,27*180);
  assert.match(renderExpertTotals(s),/Duplicate owners excluded for blocks  3/);
});

test('missing workers, missing phases and unexplained row differences are visible',()=>{
  const a=worker(routed.slice(1));
  a.complete=false;
  const partial=summarizeExpertTotals([a,null],'nano');
  assert.equal(partial.complete,false);
  assert.equal(partial.missingWorkers,1);
  assert.equal(partial.incompleteWorkers,1);
  assert.deepEqual(partial.missingBlocks,[3]);
  assert.match(renderExpertTotals(partial),/Missing native blocks  3/);
  for(const update of [w=>w.blocks.pop(),w=>w.blocks[0]=entry(3,'prefill',8,8)]) {
    const w=worker(routed);
    update(w);
    const s=summarizeExpertTotals([w],'nano');
    assert.equal(s.complete,false);
    assert.match(renderExpertTotals(s),/unequal or missing rows/);
  }
  assert.match(renderExpertTotals(summarizeExpertTotals([null],'nano')),/No attributable/);
  invalid(()=>summarizeExpertTotals([worker([3])],'wrong'));
  invalid(()=>summarizeExpertTotals(Array(257).fill(null),'nano'));
});

test('pending work is separate from rejection and is never assigned to specific experts',()=>{
  const w=worker([]);
  w.blocks=routed.map(id=>entry(id,'inference',8,4,3));
  const s=summarizeExpertTotals([w],'nano');
  assert.equal(s.complete,false);
  assert.deepEqual(s.selections,{evaluated:2240,kept:1120,rejected:280,undecided:840});
  assert.match(renderExpertTotals(s),/evaluated 2240  kept 1120  rejected 280  pending 840/);
  for(const b of s.blocks) assert.deepEqual(Object.keys(b),['block','phase','evaluatedRows','keptRows','undecidedRows','evaluated','kept']);
});
