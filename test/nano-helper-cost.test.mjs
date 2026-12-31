import test from 'node:test';
import assert from 'node:assert/strict';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {nanoExpertBytes} from '../runtime/wan/nano-split.mjs';
import {nanoSplitCuts} from '../runtime/wan/nano-split-layout.mjs';
import {residentStages} from '../runtime/wan/resident-experts.mjs';
import {compileExact} from '../tools/resident-exact.mjs';
import {chooseLayers,chooseGpuLayout,repriceNanoLayout} from '../tools/gpu-plan.mjs';
import {reviewResident} from '../tools/gpu-benchmark.mjs';
import {chooseChain,estimateChain,reviewChain} from '../tools/gpu-chain-plan.mjs';

const profile='mxfp4',modelSha256=gpuModel(profile).sha256,id=i=>'Vulkan'+i;
const held=routed.map((_,i)=>i);
function setup(split) {
  const devices=[0,0,1,2].map(i=>({id:id(i),freeBytes:64*2**30,nanoSplit:split,
    worker:{id:id(i),backend:'hip',arch:'gfx1201',index:i,path:'matrix',experts:'int8',
      pci:'0000:0'+(i+1)+':00.0',expertPoolV1:true,expertAdmissionV2:true}}));
  const rates=devices.map(({id},i)=>({site:i?'remote':'coordinator',id,
    memoryGBps:nanoExpertBytes/100000,computeTops:100}));
  const links=[0,1].map(i=>({site:'remote',from:id(i),to:id(2),latencyUs:0,bandwidthGBps:1024,split:true}));
  const fixed=links.flatMap(({site,from,to},i)=>Array.from({length:4},(_,k)=>
    ({site,from,to,layer:9+i*8+k,ids:[0,1,2,3,4]})));
  const batches=routed.map(block=>({block,count:32,phase:'verify',rows:1}));
  const hits=Array.from({length:512},(_,i)=>i<10?32:0);
  const profiles=[{blocks:batches.map(b=>({...b,batchPresence:hits,activationCounts:hits}))}];
  const exact=compileExact('nano',{cards:rates,links,exact:split?{fixed}:{layers:[9]}},profiles,new Map([[1,batches]]));
  const cards=rates.map(({site,id},i)=>({site,id,us:Array(28).fill(1000),
    prefillUs:Array(28).fill(split||i?1000:2000)}));
  const expertPlan={model:'nano',modelSha256,cards,splits:[],exact};
  const coordinator={id:'coordinator',cards:devices.slice(0,1),held};
  const machines=[{id:'remote',cards:devices.slice(1),held,rttMs:1,upMbps:8000,downMbps:8000,link:'internet'}];
  return {profile,tokens:16384,outputCap:4096,rows:16,depth:12,devices,layers:{localCards:1},expertPlan,coordinator,machines};
}

test('Nano balances the combined work of a shared helper without adding it again to generation',()=>{
  // Each of two owners delegates five of ten active experts on four layers.
  // At 100 us per active expert, each saves 2 ms. The helper needs 4 ms.
  const opts=setup(true),layout=chooseGpuLayout(opts),chain=chooseChain(opts);
  for(const plan of [layout,chain]) {
    assert.deepEqual(plan.layerCounts,[7,9,9,3]);
    assert.equal(plan.expertMoves.length,8);
  }
  for(const plan of [layout,chain,repriceNanoLayout(opts,layout,layout)]) {
    assert.deepEqual(plan.expertCostMs,[7,7,7,3]);
    assert.deepEqual(plan.expertPrefillMs,[7,7,7,3]);
    assert.deepEqual(plan.expertServiceMs,[7,7,7,7]);
  }
  assert.equal(chain.roundMs,44+chain.linkMs);
});

test('Nano exact whole layers still use prefill prices when no card offers expert sharing',()=>{
  const opts=setup(false),layout=chooseGpuLayout(opts),chain=chooseChain(opts);
  for(const plan of [layout,chain]) {
    assert.deepEqual(plan.layerCounts,[4,8,8,8]);
    assert.equal(plan.expertMoves,undefined);
  }
  for(const plan of [layout,chain,repriceNanoLayout(opts,layout,layout)]) {
    assert.deepEqual(plan.expertCostMs,[4,8,8,8]);
    assert.deepEqual(plan.expertPrefillMs,[8,8,8,8]);
    assert.deepEqual(plan.expertServiceMs,[8,8,8,8]);
  }
  assert.equal(chain.roundMs,48+chain.linkMs);
  // The old equal cut has lower peak generation cost but prefill takes
  // 14 ms there. Both reviews should see the improvement to 8 ms.
  const unpriced={...opts,expertPlan:undefined};
  const old=chooseGpuLayout(unpriced),oldChain=chooseChain(unpriced);
  for(const [i,d] of opts.devices.entries()) d.freeBytes-=old.devices[i].estimatedVramBytes;
  for(const review of [reviewResident(opts,old),reviewChain(opts,oldChain)]) {
    assert.deepEqual(review.from,[7,7,7,7]);
    assert.deepEqual(review.to,layout.layerCounts);
    assert.equal(review.reason,'balance');
  }
});

test('Nano rechecks feasible rescue cuts after pricing incoming jobs from multiple layers',()=>{
  const site='remote',cards=[0,1].map(i=>({id:id(i),site,budgetBytes:16*2**30,nanoSplit:true,
    worker:{backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8',expertPoolV1:true}}));
  const rates=cards.map(({site,id})=>({site,id,memoryGBps:nanoExpertBytes/100000,computeTops:100}));
  const links=[{site,from:id(0),to:id(1),latencyUs:0,bandwidthGBps:1024,split:true}];
  const blocks=routed.slice(0,3).map(block=>({block,count:512,phase:'verify',rows:1,
    activationCounts:Array(512).fill(10),batchPresence:Array(512).fill(10)}));
  const exact=compileExact('nano',{cards:rates,links,exact:{maxExperts:256}},[{blocks}],new Map([[1,blocks]]));
  const stages=residentStages({model:'nano',exact,cards:rates.map(c=>({...c,us:Array(28).fill(1000)}))},cards,'nano');
  // Both cuts need three half-banks at 0.5 ms each. The equal cut has
  // a 15.5 ms helper queue. One more layer on the owner reduces it to 14.5.
  const vram=i=>i?2**30:cards[0].budgetBytes+3*256*nanoExpertBytes-528*2**20;
  const options={cards,stages,vram,cut:(i,s)=>!i||s===14||s===15};
  assert.deepEqual(nanoSplitCuts({...options,cut:(i,s)=>!i||s===14}),[14,14]);
  assert.deepEqual(nanoSplitCuts(options),[15,13]);
});

test('Nano chain reports the physical helper limit separately from the serial round',()=>{
  const {machines,devices}=setup(false);
  const plan=estimateChain(machines,devices,[7,7,7,7],{rows:16,k:4,tile:5,depth:12,
    expertCostMs:[1,2,3,4],expertPrefillMs:[2,3,4,5],expertServiceMs:[1,2,3,20]});
  assert.equal(plan.promptTokensPerSecond,800);
  assert.equal(plan.roundMs,30+plan.linkMs);
});

test('Nano cut search minimizes the stage peak before breaking ties on generation latency',()=>{
  const cards=[{budgetBytes:8},{budgetBytes:8}];
  const search=(layers,serial)=>chooseLayers(cards,()=>true,()=>1,()=>1,layers,(_i,_s,n)=>n,serial);
  const generation=(i,_s,n)=>n*(i?10:1);
  assert.deepEqual(search(3,generation).counts,[2,1]);
  assert.deepEqual(search(4,generation).counts,[2,2]);
  assert.throws(()=>search(3,()=>NaN),/Invalid resident stage cost/);
});
