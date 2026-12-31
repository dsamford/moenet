import test from 'node:test';
import assert from 'node:assert/strict';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {expertRanges} from '../runtime/wan/flash-experts.mjs';

const GiB=2**30,sha='a'.repeat(64);
function setup(sizes=[55,55,55,55],coord=48,context=32768) {
  const card=(size,i)=>({id:'Vulkan'+i,freeBytes:size*GiB,worker:{backend:'hip',arch:'gfx1201',expertIpc:true}});
  const sites=[{id:'coordinator',devices:[{...card(coord,0),worker:{backend:'cuda',arch:'sm_120'}}]},
    {id:'lab',devices:sizes.map(card)}];
  const cards=sites.flatMap(({id:site,devices})=>devices.map(({id})=>({site,id,us:Array(36).fill(1000)})));
  return {context,sites,expertPlan:{model:'flash',modelSha256:sha,cards,splits:[]}};
}
const split=(a,b,layer,k,us)=>({site:'lab',from:'Vulkan'+a,to:'Vulkan'+b,layer,
  deltaUs:Array.from({length:15},(_,i)=>(i+1)*32===k?us:1000)});

test('Flash uses costs of the actual groups and local links while preserving measured timing fields',()=>{
  const input=setup([150],150);
  const normal=planFlashDistributed(input);
  assert.deepEqual(normal.layerCounts,[18,18]);
  input.expertPlan.cards[0].us[0]=9000;
  const priced=planFlashDistributed(input);
  assert.deepEqual(priced.layerCounts,[14,22]);
  assert.deepEqual(priced.expertCostMs,[22,22]);
  assert.ok(priced.devices.every(d=>d.layerMs===undefined&&d.stageMs===null));
  assert.equal(priced.bottleneckMs,null);
  const many=setup();
  many.expertPlan.links=[{site:'lab',from:'Vulkan0',to:'Vulkan1',us:2000}];
  const plan=planFlashDistributed(many);
  assert.equal(plan.devices.length,5);
  assert.deepEqual(plan.expertCostMs,plan.layerCounts.map((n,i)=>i===2?n+2:n));
});

test('Flash selects disjoint resident suffixes together on a viable whole-layer route',()=>{
  const input=setup(),trial={relay:true,manifestSha256:sha};
  const baseline=planFlashDistributed(input,trial);
  const layer=i=>baseline.devices[i+1].lastLayer;
  // The single most profitable move would exclude both of the better pair.
  input.expertPlan.splits=[split(0,1,layer(0),128,-700),split(0,2,layer(0),256,-500),
    split(1,3,layer(1),32,-400),split(3,2,layer(3),64,1)];
  const before=structuredClone(input);
  const plan=planFlashDistributed(input,trial);
  assert.deepEqual(input,before);
  assert.deepEqual(plan.layerCounts,baseline.layerCounts);
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to,m.experts]),
    [['lab/Vulkan0','lab/Vulkan2',256],['lab/Vulkan1','lab/Vulkan3',32]]);
  assert.deepEqual(plan.expertCostMs,plan.layerCounts.map((n,i)=>n-(i===1?0.5:i===2?0.4:0)));
  assert.ok(Math.abs(baseline.networkEstimate.roundMs-plan.networkEstimate.roundMs-.9)<1e-8);
  assert.equal(plan.devices.reduce((s,d)=>s+d.weightBytes,0),plan.weightBytes);
  for(const move of plan.expertMoves) {
    const [a,b]=expertRanges(plan,move.layer);
    assert.equal(a.experts+b.experts,512);
    assert.equal(b.device,move.to);
    assert.equal(b.firstExpert,512-move.experts);
  }
  for(const d of plan.devices.slice(1)) {
    assert.equal(d.ipcBytes,16*2**20);
    assert.ok(d.spareBytes>=GiB/2);
  }
  const previous=structuredClone(plan);
  // An equally good smaller cut cannot evict an already resident assignment.
  input.expertPlan.splits[1].deltaUs[0]=-500;
  assert.deepEqual(planFlashDistributed({...input,previous},trial).expertMoves,plan.expertMoves);
  assert.equal(planFlashDistributed(input,trial).expertMoves[0].experts,32);
});

test('Flash prices only the named host when multiple sites have the same GPU ordinals',()=>{
  const input=setup();
  input.sites[1].devices.length=2;
  input.sites.push({id:'other',devices:structuredClone(input.sites[1].devices)});
  input.expertPlan.cards.length=3;
  input.expertPlan.cards.push(...input.expertPlan.cards.slice(1).map(c=>({...c,site:'other'})));
  const baseline=planFlashDistributed(input);
  const layer=baseline.devices[3].lastLayer;
  input.expertPlan.splits=[split(0,1,layer,32,-800),{...split(0,1,layer,128,-300),site:'other'}];
  const plan=planFlashDistributed(input);
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to,m.experts]),[['other/Vulkan0','other/Vulkan1',128]]);
  assert.equal(plan.expertCostMs[3],baseline.expertCostMs[3]-.3);
});

test('a required 1M Flash cut prices the feasible tiles and reprices after a one-byte cap change',()=>{
  const input=setup([101,106],23,1048576);
  input.sites.push({id:'extra',devices:[{id:'Vulkan0',freeBytes:26*GiB}]});
  input.expertPlan.cards.push({site:'extra',id:'Vulkan0',us:Array(36).fill(1000)});
  const ordinary=planFlashDistributed(input);
  assert.equal(ordinary.expertMoves[0].experts,224);
  const edge=split(0,1,17,256,10);
  // A 32-expert cut is cheaper but cannot free enough memory.
  edge.deltaUs[0]=-100;
  input.expertPlan.splits=[edge];
  const picked=planFlashDistributed(input);
  assert.equal(picked.expertMoves[0].experts,256);
  assert.deepEqual(picked.expertCostMs,[1,16.01,16,3]);
  input.sites[1].devices[1].vramLimitBytes=picked.devices[2].estimatedVramBytes+GiB/2-1;
  const changed=planFlashDistributed({...input,previous:picked});
  assert.equal(changed.expertMoves[0].experts,224);
  assert.ok(changed.devices[2].spareBytes>=GiB/2);
  input.expertPlan.splits=[split(1,0,1,64,12)];
  const fallback=planFlashDistributed(input);
  assert.deepEqual(fallback.expertMoves,ordinary.expertMoves);
  assert.equal(fallback.expertCostMs,undefined);
});

test('Flash keeps unsupported helper pairs local to the owner and rejects incompatible evidence',()=>{
  const input=setup([100,100],80),base=planFlashDistributed(input);
  const a=input.sites[1].devices[0];
  input.expertPlan.splits=[split(0,1,base.devices[1].lastLayer,128,-100)];
  assert.equal(planFlashDistributed(input).expertMoves.length,1);
  for(const change of [{expertIpc:false},{backend:'cuda'},{arch:'gfx906'},{path:'dot-wave'},{experts:'nvfp4'}]) {
    const old=a.worker;
    a.worker={...old,...change};
    assert.deepEqual(planFlashDistributed(input).expertMoves,[]);
    a.worker=old;
  }
  assert.throws(()=>planFlashDistributed(input,{manifestSha256:'b'.repeat(64)}),/expert placement costs/);
  input.expertPlan.cards.shift();
  const {expertPlan,...unpriced}=input;
  assert.deepEqual(planFlashDistributed(input),planFlashDistributed(unpriced));
});
