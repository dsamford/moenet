import test from 'node:test';
import assert from 'node:assert/strict';
import {renderProfile,summarizeProfile} from '../tools/expert-profile.mjs';
import {inspectPairs} from '../tools/expert-pairs.mjs';

// Reproduce the native top-64 export from known row selections. One batch
// per width keeps the timing fixture simple while exercising width pooling.
function fixture(batches,model='synthetic-nano') {
  const p={kind:'moenet-expert-stats-v1',model,backend:'hip',arch:'gfx1201',path:'matrix',device:0,
    helper:{device:1,block:3,firstExpert:48},overlap:false,batches:[],blocks:[],coactivations:[],
    privateValue:'private-sentinel'};
  const ms={mean:2,p50:2,p95:2};
  const groups=new Map();
  for(const [phase,rows] of batches) {
    const shape={rows:rows.length,count:1,phase};
    p.batches.push({...shape,decodeMs:ms,rolledBackRows:0});
    const b={...shape,block:3,activationCounts:Array(512).fill(0),routedMs:ms,
      selections:rows.flat().length,distinctExpertSum:new Set(rows.flat()).size,
      helperSelections:rows.flat().filter(e=>e>=48).length,helperRows:rows.filter(r=>r.some(e=>e>=48)).length};
    b.helperBatches=Number(b.helperRows>0);
    p.blocks.push(b);
    if(!groups.has(phase)) groups.set(phase,new Map());
    const pairs=groups.get(phase);
    for(const row of rows) for(const [i,a] of row.entries()) {
      b.activationCounts[a]++;
      for(const other of row.slice(i+1)) {
        const key=a*512+other;
        pairs.set(key,(pairs.get(key)??0)+1);
      }
    }
  }
  for(const [phase,counts] of groups) {
    const list=Array.from(counts,([k,n])=>[Math.floor(k/512),k%512,n])
      .sort((a,b)=>b[2]-a[2]||a[0]-b[0]||a[1]-b[1]);
    p.coactivations.push({block:3,phase,distinctPairs:list.length,
      pairs:list.reduce((s,x)=>s+x[2],0),top:list.slice(0,64)});
  }
  return p;
}

test('pair diagnostics pool only like phases, measure both directions and preserve helper attribution',()=>{
  for(const model of ['synthetic-nano','synthetic-flash']) {
    const p=fixture([['verify',[[0,1,49,50],[0,1,49,50],[0,1,49,50]]],
      ['prefill',[[1,2,3,4]]],['verify',[[0,1,3,50],[0,2,3,50]]]],model);
    const block=summarizeProfile(p,64).blocks[0],prior=structuredClone({p,block});
    const result=inspectPairs(p,block,64);
    const find=(a,b)=>result.pairs.find(({experts:[x,y]})=>a===x&&b===y);
    const pair=find(1,49);
    assert.deepEqual(pair.marginals,[4,3]);
    assert.deepEqual(pair.devices,[0,1]);
    assert.equal(pair.coLocated,false);
    assert.equal(find(49,50).coLocated,true);
    assert.deepEqual(find(49,50).devices,[1,1]);
    assert.equal(pair.observed,3);
    assert.equal(pair.expected,2.4);
    assert.ok(Math.abs(pair.excess-0.6)<1e-10);
    assert.equal(pair.lift,1.25);
    assert.equal(pair.jaccard,0.75);
    assert.equal(pair.bGivenA,0.75);
    assert.equal(pair.aGivenB,1);
    assert.equal(find(1,3).score,0);
    assert.ok(find(1,3).excess<0);
    assert.equal(find(3,49),undefined);
    assert.deepEqual(result.coverage,{rows:5,pairs:30,distinctPairs:12,exportedPairs:12,exportedEvents:30,
      eventFraction:1,pairFraction:1,sameDeviceEvents:12,crossDeviceEvents:18,returnedPairs:12,returnedEvents:30});
    assert.equal(result.truncated,false);
    assert.ok(result.cautions.some(c=>c.includes('fewer')));
    assert.doesNotMatch(JSON.stringify(result),/private-sentinel|activationCounts/);
    assert.deepEqual({p,block},prior);
  }
});

test('mixed expert profiles distinguish equal ordinals by backend in either direction',()=>{
  const vendors=['hip','cuda','sycl'];
  for(const backend of vendors) for(const helper of vendors) if(backend!==helper) {
    const p=fixture([['verify',[[0,1,48,49]]]]);
    p.backend=backend;
    p.helper={...p.helper,device:0,backend:helper};
    const summary=summarizeProfile(p,64),block=summary.blocks[0];
    assert.deepEqual(summary.helper,p.helper);
    assert.deepEqual(block.devices.map(d=>[d.backend,d.device,d.selections]),[[backend,0,2],[helper,0,2]]);
    assert.deepEqual(block.coactivation.top.find(x=>x.experts.join()==='0,48').backends,[backend,helper]);
    const {pairs,coverage}=inspectPairs(p,block,64);
    assert.equal(coverage.crossDeviceEvents,4);
    assert.equal(coverage.sameDeviceEvents,2);
    for(const pair of pairs) {
      const expected=pair.experts.map(id=>id<48?backend:helper);
      assert.deepEqual(pair.devices,[0,0]);
      assert.deepEqual(pair.backends,expected);
      assert.equal(pair.coLocated,expected[0]===expected[1]);
    }
    assert.match(renderProfile(summary),/0\+48 .*?, split\)/);
    for(const bad of [undefined,backend,'metal','unknown']) {
      p.helper.backend=bad;
      assert.throws(()=>summarizeProfile(p),/Invalid native expert profile/);
    }
  }
});

test('arbitrary sets distinguish two helpers of the same backend from their owner',()=>{
  const p=fixture([['verify',[[0,1,49,50],[0,1,49,50]]]]);
  delete p.helper;
  p.placed=[49,50].map(e=>({block:3,backend:'hip',experts:[e]}));
  p.blocks[0].placed=p.placed.map(()=>({selections:2,batches:1,rows:2}));
  const block=summarizeProfile(p,64).blocks[0];
  const {coverage,pairs}=inspectPairs(p,block,64);
  assert.equal(coverage.sameDeviceEvents,2);
  assert.equal(coverage.crossDeviceEvents,10);
  assert.equal(pairs.find(x=>x.experts.join()==='49,50').coLocated,false);
});

test('positive excess with support beats large singleton lift and ubiquitous pairs',()=>{
  const p=fixture([['verify',Array(12).fill([0,1,8,9])],['verify',[...Array(10).fill([2,3,8,9]),[4,5,8,9]]]]);
  const block=summarizeProfile(p,64).blocks[0],result=inspectPairs(p,block,64);
  const [best]=result.pairs,rare=result.pairs.find(p=>p.experts[0]===4&&p.experts[1]===5);
  assert.deepEqual(best.experts,[0,1]);
  assert.ok(best.lift<rare.lift&&best.score>rare.score);
  assert.equal(best.score,(12-144/23)*12/17);
  assert.equal(result.pairs.find(p=>p.experts[0]===8).score,0);
  assert.equal(inspectPairs(p,block).pairs.length,10);
  assert.equal(inspectPairs(p,block,1).truncated,false);
});

test('production pair coverage counts only the export, separate from display length',()=>{
  for(const model of ['mistral-5-nano-mxfp4','mistral-5-flash-mxfp4']) {
    const a=Array.from({length:10},(_,i)=>i),b=a.map(e=>e+48);
    const p=fixture([['verify',[a,a,b]]],model);
    const block=summarizeProfile(p,64).blocks[0],out=inspectPairs(p,block,2);
    assert.equal(out.truncated,true);
    assert.equal(out.coverage.eventFraction,109/135);
    assert.equal(out.coverage.pairFraction,64/90);
    assert.equal(out.coverage.returnedPairs,2);
    assert.equal(out.coverage.returnedEvents,4);
    assert.equal(out.coverage.sameDeviceEvents,109);
    assert.equal(out.coverage.crossDeviceEvents,0);
    assert.ok(out.cautions.some(c=>c.includes('unknown')));
    assert.deepEqual(out.pairs.map(p=>p.experts),[[0,1],[0,2]]);
    assert.equal(inspectPairs(p,block,64).pairs.length,64);
  }
});

test('tiny warm-up samples give finite metrics and mismatched inputs fail closed',()=>{
  const p=fixture([['warmup',[[0,1,2,3]]]]);
  const block=summarizeProfile(p,64).blocks[0],out=inspectPairs(p,block);
  assert.ok(out.cautions.some(c=>c.includes('Warm-up')));
  assert.ok(out.cautions.some(c=>c.includes('No exported pair')));
  assert.ok(out.pairs.every(x=>x.score===0&&x.lift===1&&x.jaccard===1));
  for(const top of [0,1.5,65,NaN]) assert.throws(()=>inspectPairs(p,block,top),/Invalid/);
  assert.throws(()=>inspectPairs(p,summarizeProfile(p,1).blocks[0]),/Invalid/);
  assert.throws(()=>inspectPairs(p,{...block,observedRows:0}),/Invalid/);
  assert.throws(()=>inspectPairs({...p,device:8},block),/Invalid/);
  const bad=structuredClone(p);
  bad.blocks[0].activationCounts[0]=0;
  assert.throws(()=>inspectPairs(bad,block),/Invalid/);
});

test('disabled pair capture is unavailable, incomplete capture cannot be ranked',()=>{
  const p=fixture([['verify',[[0,1,2,3]]]]);
  const block=summarizeProfile(p,64).blocks[0];
  delete p.coactivations;
  const unavailable=summarizeProfile(p,64).blocks[0];
  assert.equal(inspectPairs(p,unavailable),null);
  assert.throws(()=>inspectPairs(p,block),/Invalid/);
  assert.throws(()=>inspectPairs({...p,droppedBatches:2},unavailable),/Incomplete profile/);
});
