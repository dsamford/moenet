import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseGpuLayout} from '../tools/gpu-plan.mjs';
import {chooseAfterUnload,reviewResident} from '../tools/gpu-benchmark.mjs';
import {chooseElastic} from '../runtime/wan/elastic-placement.mjs';
import {planInventory} from '../runtime/wan/elastic-pool.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {nanoExpertBytes,nanoIpcBytes,nanoMargin} from '../runtime/wan/nano-split.mjs';
import {nanoSplits,nanoSplitCuts} from '../runtime/wan/nano-split-layout.mjs';

const GiB=2**30,unit=32*nanoExpertBytes,reserve=nanoIpcBytes+nanoMargin;
const gpu=i=>({id:'Vulkan'+i,worker:{backend:'hip',arch:'gfx1201',path:'matrix',experts:'int8'},
  freeBytes:64*GiB,totalBytes:64*GiB,nanoSplit:true});
const delta=(count,us=-100)=>Array.from({length:15},(_,k)=>k+1===count?us:500);
function setup() {
  const devices=[gpu(0),gpu(0),gpu(1)];
  const expertPlan={model:'nano',modelSha256:gpuModel('mxfp4').sha256,
    cards:devices.map((d,i)=>({site:i?'remote':'coordinator',id:d.id,us:Array(28).fill(1000)})),
    splits:[{site:'remote',from:'Vulkan0',to:'Vulkan1',layer:19,deltaUs:delta(6)}]};
  return {tokens:16384,outputCap:4096,profile:'mxfp4',rows:16,layers:{localCards:1,localTo:10,remoteFrom:10},devices,expertPlan};
}

// Fit exactly 10/9/9 only when 192 experts leave the first remote GPU.
function tight(extra=0) {
  const options=setup(),base=chooseGpuLayout({...options,expertPlan:undefined});
  const allowances=[nanoMargin,reserve-6*unit,reserve+6*unit+extra];
  options.devices.forEach((d,i)=>{d.freeBytes=base.devices[i].estimatedVramBytes+allowances[i];});
  return options;
}
const move={site:'remote',from:'Vulkan0',to:'Vulkan1',layer:19,firstExpert:320,experts:192,bytes:6*unit};

test('an opt-in Nano suffix changes only its local pair and modeled cost, never cache ownership',()=>{
  const opts=setup(),original=structuredClone(opts);
  const base=chooseGpuLayout({...opts,expertPlan:{...opts.expertPlan,splits:[]}});
  const chosen=chooseGpuLayout(opts);
  assert.deepEqual(opts,original);
  assert.deepEqual(chosen.layerCounts,base.layerCounts);
  assert.deepEqual(chosen.expertMoves,[move]);
  assert.deepEqual(chosen.expertCostMs,[10,8.9,9]);
  assert.deepEqual(chosen.devices[0],base.devices[0]);
  assert.deepEqual(chosen.devices.map((d,i)=>d.estimatedVramBytes-base.devices[i].estimatedVramBytes),
    [0,nanoIpcBytes-6*unit,nanoIpcBytes+6*unit]);
  assert.ok(!JSON.stringify(chosen).includes('deltaUs'));
  opts.expertPlan.splits[0].deltaUs.fill(0);
  assert.deepEqual(chooseGpuLayout(opts),base);
});

test('capacity relief allows a positive cost and reserves IPC plus 512 MiB exactly once',()=>{
  const opts=tight();
  opts.expertPlan.splits[0].deltaUs.fill(125);
  assert.throws(()=>chooseGpuLayout({...opts,expertPlan:undefined}),/Insufficient GPU memory/);
  for(const choose of [chooseGpuLayout,chooseAfterUnload]) {
    const plan=choose(opts);
    assert.deepEqual(plan.expertMoves,[move]);
    assert.deepEqual(plan.layerCounts,[10,9,9]);
    assert.deepEqual(plan.expertCostMs,[10,9.125,9]);
    assert.deepEqual(plan.devices.map(d=>d.spareBytes),Array(3).fill(nanoMargin));
    for(const i of [1,2]) for(const limited of [false,true]) {
      const copy=structuredClone(opts),gpu=copy.devices[i];
      if(limited) {gpu.vramLimitBytes=gpu.freeBytes-1;gpu.freeBytes=64*GiB;}
      else gpu.freeBytes--;
      assert.throws(()=>choose(copy),/Insufficient GPU memory/);
    }
  }
});

test('search beyond the closest whole-layer cut and honor both cache boundaries',()=>{
  const opts=setup(),whole=chooseGpuLayout({...opts,expertPlan:undefined});
  opts.layers.localTo=opts.layers.remoteFrom=9;
  opts.devices[2].freeBytes=whole.devices[2].estimatedVramBytes+reserve+6*unit;
  const target=chooseGpuLayout({...opts,expertPlan:undefined});
  assert.deepEqual(target.layerCounts,[9,10,9]);
  opts.layers.localTo=10;
  opts.devices[0].freeBytes=whole.devices[0].estimatedVramBytes-1;
  opts.devices[1].freeBytes=target.devices[1].estimatedVramBytes+reserve-6*unit;
  assert.throws(()=>chooseGpuLayout({...opts,expertPlan:undefined}),/Windows Vulkan0 short by 1 bytes/);
  const result=chooseGpuLayout(opts);
  assert.deepEqual(result.layerCounts,[9,10,9]);
  assert.deepEqual(result.expertMoves,[move]);
  opts.layers.remoteFrom=10;
  assert.throws(()=>chooseGpuLayout(opts),/Insufficient GPU memory/);
});

test('no implicit split on a missing capability, wrong path, different GPU architecture or unpriced layer',()=>{
  for(const disable of [
    o=>delete o.devices[1].nanoSplit,
    o=>o.devices[2].nanoSplit=false,
    o=>o.devices[2].worker.backend='cuda',
    o=>o.devices[2].worker.arch='gfx906',
    o=>o.devices[2].worker.path='dot',
    o=>o.devices[1].worker.experts='nvfp4',
    o=>o.expertPlan.splits[0].layer=18,
    o=>o.expertPlan.splits.length=0,
    o=>o.expertPlan.modelSha256='0'.repeat(64)
  ]) {
    const opts=tight();
    disable(opts);
    assert.throws(()=>chooseGpuLayout(opts),/Insufficient GPU memory/);
  }
  const segments=setup();
  delete segments.layers;
  assert.equal(chooseGpuLayout(segments).expertMoves,undefined);
});

test('keeping a resident pair reprices the exact tile count, including unchanged cuts and GPU roster',()=>{
  const opts=tight(unit);
  opts.layers={localCards:1};
  const first=planInventory(opts);
  assert.deepEqual(first.plan.expertMoves,[move]);
  const costs=opts.expertPlan.splits[0].deltaUs;
  costs[6]=-150;
  assert.equal(chooseElastic(opts).expertMoves[0].experts,224);
  const kept=planInventory(opts,first);
  assert.equal(kept.moved,false);
  assert.deepEqual(kept.plan.devices,first.plan.devices);
  assert.deepEqual(kept.plan.expertCostMs,[10,8.9,9]);
  const live={...opts,devices:opts.devices.map((d,i)=>({...d,freeBytes:d.freeBytes-first.plan.devices[i].estimatedVramBytes}))};
  assert.equal(reviewResident(live,first.plan).reload,false);
  costs[5]=2500;
  const reloaded=planInventory(opts,first);
  assert.deepEqual(reloaded.plan.layerCounts,first.plan.layerCounts);
  assert.equal(reloaded.changed,false);
  assert.equal(reloaded.moved,true);
  assert.equal(reloaded.plan.expertMoves[0].experts,224);
  assert.equal(reviewResident(live,first.plan).reload,true);
});

test('elastic incumbent validation uses the selected subset and drops a withdrawn capability',()=>{
  const opts=setup();
  opts.layers={localCards:1};
  opts.devices.splice(1,0,{...gpu(2),nanoSplit:false,freeBytes:0});
  const {cards,splits}=opts.expertPlan;
  cards.push({...cards[1],id:'Vulkan2'});
  // Price the last routed group regardless of which whole-layer cut wins.
  const link=splits[0];
  opts.expertPlan.splits=Array.from({length:28},(_,k)=>({...link,layer:k+1}));
  const first=chooseElastic(opts);
  assert.equal(first.expertMoves[0].from,'Vulkan0');
  assert.deepEqual(first.omitted,[{id:'Vulkan2',reason:'insufficient-memory'}]);
  link.deltaUs[6]=-120;
  const kept=chooseElastic({...opts,previous:first});
  assert.deepEqual(kept.expertMoves,first.expertMoves);
  opts.devices[3].nanoSplit=false;
  const whole=chooseElastic({...opts,previous:first});
  assert.equal(whole.expertMoves,undefined);
  assert.ok(whole.devices.every(d=>d.ipcBytes===undefined));
});

test('disjoint directed matching does not spend the only usable helper on an optional split',()=>{
  const devices=[0,1,2,3].map(i=>({...gpu(i),site:'lab',estimatedVramBytes:8*GiB,
    budgetBytes:8*GiB+(i===0?reserve-6*unit:reserve+6*unit)}));
  const stages={costs:()=>Array(4).fill(7),split:(i,j)=>({'0/1':.15,'2/1':-.8,'2/3':-.1})[i+'/'+j]};
  const result=nanoSplits({devices,layerCounts:[7,7,7,7],stages});
  assert.deepEqual(result.expertMoves.map(m=>[m.from,m.to,m.layer]),[['Vulkan0','Vulkan1',7],['Vulkan2','Vulkan3',21]]);
  assert.deepEqual(result.expertCostMs,[7.15,7,6.9,7]);
  devices[1].site='elsewhere';
  assert.equal(nanoSplits({devices,layerCounts:[7,7,7,7],stages}),undefined);
});

test('eight-card search handles directed capacity relief in both directions without changing card order',()=>{
  const expected=[4,4,4,4,3,3,3,3],owner=new Set([0,3,4,7]);
  const cards=expected.map((n,i)=>({...gpu(i),site:'lab',budgetBytes:n*2*GiB+reserve+(owner.has(i)?-6:6)*unit}));
  const stages={cost:(i,s,n)=>n,split:(i,j)=>owner.has(i)&&j===(i^1) ? .1 : undefined};
  const counts=nanoSplitCuts({cards,stages,cut:()=>true,vram:(i,s,n)=>n*2*GiB});
  assert.deepEqual(counts,expected);
  cards[6].budgetBytes--;
  assert.equal(nanoSplitCuts({cards,stages,cut:()=>true,vram:(i,s,n)=>n*2*GiB}),undefined);
});

test('large sites can reassign a contested recipient before choosing optional suffixes',()=>{
  const devices=Array.from({length:14},(_,i)=>({...gpu(i),site:'lab',estimatedVramBytes:4*GiB,
    budgetBytes:4*GiB+reserve+(i<3?-6:6)*unit}));
  const prices={'0/3':.01,'0/4':.1,'1/3':.01,'1/5':.02,'2/3':.01,'2/5':.04,'6/4':-.9,'6/7':-.1};
  const stages={costs:counts=>counts.slice(),cost:(i,s,n)=>n,split:(i,j)=>prices[i+'/'+j]};
  const layerCounts=nanoSplitCuts({cards:devices,stages,cut:()=>true,vram:(i,s,n)=>n*2*GiB});
  assert.deepEqual(layerCounts,Array(14).fill(2));
  const plan=nanoSplits({devices,layerCounts,stages});
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to]),
    [['Vulkan0','Vulkan4'],['Vulkan1','Vulkan5'],['Vulkan2','Vulkan3'],['Vulkan6','Vulkan7']]);
  assert.deepEqual(nanoSplits({devices,layerCounts,stages,retain:true,previous:plan}),plan);
  delete prices['0/4'];
  assert.equal(nanoSplits({devices,layerCounts,stages}),undefined);
});
