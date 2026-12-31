import test from 'node:test';
import assert from 'node:assert/strict';
import {privateQuotes} from '../runtime/wan/private-quotes.mjs';
import {maxPriceAnswer,maxPriceSplits} from '../runtime/wan/private-prices.mjs';
import {choosePrivateFlash} from '../runtime/wan/private-search.mjs';
import {planPrivateFlash} from '../runtime/wan/flash-private-plan.mjs';
import * as geometry from '../runtime/wan/flash-model.mjs';

const modelSha256='1'.repeat(64),GiB=2**30;
const gpu=i=>'Vulkan'+i;
const card=(i,free=80,backend='hip')=>({id:gpu(i),pci:'0000:'+(i+1).toString(16).padStart(2,'0')+':00.0',
  freeBytes:free*GiB,worker:{backend,arch:backend==='hip'?'gfx1201':'sm_120',path:'matrix',experts:'int8',expertIpc:true,expertPoolV1:true}});
const site=(id,n=1,free=80)=>({id,devices:Array.from({length:n},(_,i)=>card(i,free))});
const home={id:'home',devices:[card(0,31,'cuda')]};
const digest=i=>i.toString(16).padStart(64,'0');
const cached=()=>{
  const all=new Map();
  return id=>{
    if(!all.has(id)) all.set(id,{whole:new Map(),splits:new Map()});
    return all.get(id);
  };
};

for(const model of ['flash','nano']) test(model+' quotes cap both wire legs and preserve raw vectors across widths',async()=>{
  const cache=cached(),shapes=Array.from({length:16},(_,k)=>({phase:'prefill',rows:k+1,share:1/16}));
  const cards=Array.from({length:32},(_,k)=>gpu(k)),probe=cards.map((_,i)=>card(i));
  const splits=Array.from({length:480},(_,i)=>({layer:i%20+1,from:gpu(Math.floor(i/20)),
    helpers:[24,25,26,27].map(j=>[gpu(j),64])}));
  let calls=0;
  const ask=async(id,q)=>{
    calls++;
    const answer={version:1,modelSha256,shapes,whole:q.cards.map(card=>({card,
      us:Array.from({length:model==='flash'?36:28},()=>shapes.map(()=>600000000))})),
      splits:q.splits.map(s=>s.layer===1?null:{sets:s.helpers.map((_,i)=>digest(i+1)),
        us:shapes.map(()=>Array(s.helpers.length+2).fill(600000000))})};
    assert.ok(q.splits.length<=maxPriceSplits&&Buffer.byteLength(JSON.stringify(q))<65536);
    assert.ok(Buffer.byteLength(JSON.stringify(answer))<=maxPriceAnswer);
    return answer;
  };
  const request={model,modelSha256,site:'s',probe,cards,splits,cache,ask};
  const a=await privateQuotes(request),before=calls;
  assert.ok(before>4);
  assert.equal(a.whole.length,cards.length);
  assert.equal(a.splits.length,splits.length);
  assert.equal(a.splits[0],null);
  const b=await privateQuotes({...request,cards:cards.toReversed(),splits:splits.toReversed(),probe:probe.toReversed()});
  assert.deepEqual(b.whole,a.whole.toReversed());
  assert.deepEqual(b.splits,a.splits.toReversed());
  assert.equal(calls,before);
  await assert.rejects(privateQuotes({...request,probe:[...probe.slice(1),{...probe[0],pci:'0000:fc:00.0'}]}),/binding/);
  await assert.rejects(privateQuotes({...request,modelSha256:digest(9)}),/binding/);
  assert.equal(calls,before);
});

const shapes=[{phase:'verify',rows:4,share:1},{phase:'prefill',rows:8,share:.5},{phase:'prefill',rows:16,share:.5}];
const answer=(q,vector=[500,1000,4000])=>({version:1,modelSha256,shapes,
  whole:q.cards.map(card=>({card,us:Array.from({length:36},()=>vector)})),splits:q.splits.map(()=>null)});

test('inconsistent shape vectors are rejected before they can replace earlier prices',async()=>{
  const cache=cached(),r={site:'s',model:'flash',modelSha256,cards:[gpu(0)],cache,ask:async(_,q)=>answer(q)};
  await privateQuotes(r);
  await assert.rejects(privateQuotes({...r,cards:[gpu(1)],ask:async(_,q)=>({...answer(q),shapes:shapes.toReversed()})}),/inconsistent batch shapes/);
  assert.equal(cache('s').whole.has(gpu(1)),false);
});

for(const count of [4,5,6]) test('private Flash admission reprices the same quotes at 8 and 16 rows across '+count+' sites',async()=>{
  const sites=[home,...Array.from({length:count-1},(_,i)=>site('s'+i,1,100))];
  const include=sites.slice(1).map(s=>s.id),cache=cached();
  const peerCosts=include.slice(1).map((id,i)=>({ids:[include[i],id],format:'int8',directed:true,link:'internet',rttMs:1,mbps:8000}));
  const run=options=>choosePrivateFlash({sites,include,modelSha256,ask:async(_,q)=>answer(q),cache,...options});
  const a=await run({rows:8}),b=await run({rows:16,peerCosts});
  const total=xs=>xs.reduce((a,b)=>a+b,0);
  assert.equal(total(a.expertCostMs),18);
  assert.equal(total(b.expertCostMs),18);
  assert.equal(total(a.expertPrefillMs),36);
  assert.equal(total(b.expertPrefillMs),144);
  assert.ok(b.roundMs<a.roundMs);
  assert.equal(total(Object.values(b.trips)),0);
  const plan=route=>planPrivateFlash({sites,include,privateExperts:route},{manifestSha256:modelSha256});
  assert.equal(plan(b.route).siteRanges.length,count);
  assert.ok(plan(a.route).devices.every(d=>d.spareBytes>=0));
  const reversed=[home,...sites.slice(1).reverse()];
  assert.equal((await run({sites:reversed,previous:a.route})).kept,false);
});

test('one HIP helper can assist several layers of a single owner without attracting a second optional owner',async()=>{
  const sites=[home,site('s',3,120)];
  const ask=async(_,q)=>({...answer(q,[4000,4000,4000]),splits:q.splits.map(s=>
    s.helpers[0][0]===gpu(2)&&s.helpers[0][1]===64?{sets:[digest(s.layer)],us:shapes.map(()=>[200,150,25])}:null)});
  const result=await choosePrivateFlash({sites,modelSha256,ask});
  assert.ok(result.route.moves.length>1);
  assert.equal(new Set(result.route.moves.map(m=>m.from)).size,1);
  assert.ok(result.route.moves.every(m=>m.to===gpu(2)));
  const plan=planPrivateFlash({sites,privateExperts:result.route},{manifestSha256:modelSha256});
  const idx=plan.devices.findIndex(d=>d.id==='s/Vulkan2');
  assert.equal(result.expertServiceMs[idx],result.expertPrefillMs[idx]+.025*result.route.moves.length);
});

test('a private search always keeps a worker and returns a distinct error for an infeasible roster',async()=>{
  const run=sites=>choosePrivateFlash({sites,modelSha256,ask:async(_,q)=>answer(q)});
  const r=await run([{id:'home',devices:[card(0,450,'cuda')]},site('s')]);
  assert.equal(r.route.layers.length,2);
  await assert.rejects(run([home,site('s')]),{code:'PRIVATE_FLASH_NO_FIT'});
});

if(geometry.flashMaxOffers>36) test('hierarchical Flash evaluates more offers than layers without omitting a required site',async()=>{
  const sites=[home,...Array.from({length:4},(_,i)=>site('s'+i,32,11))];
  const include=sites.slice(1).map(s=>s.id);
  for(const s of sites) for(const d of s.devices) delete d.worker.expertPoolV1;
  const {route}=await choosePrivateFlash({sites,include,modelSha256,ask:async(_,q)=>answer(q)});
  const plan=planPrivateFlash({sites,include,privateExperts:route},{manifestSha256:modelSha256});
  assert.equal(plan.siteRanges.length,sites.length);
  assert.ok(plan.omitted.length>=128-35);
  assert.equal(plan.omitted.length+plan.devices.length,129);
});
