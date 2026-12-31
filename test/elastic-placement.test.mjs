import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseElastic} from '../runtime/wan/elastic-placement.mjs';
import {chooseAfterUnload} from '../tools/gpu-benchmark.mjs';

const GiB=2**30;
const options={profile:'mxfp4',tokens:16384,outputCap:4096,rows:16,draftMode:'ahead',
  returnHead:true,layers:{localCards:1}};
const cards=(...times)=>times.map((layerMs,i)=>({id:'Vulkan'+Math.max(0,i-1),freeBytes:32*GiB,layerMs}));
const choose=(devices,previous)=>chooseElastic({...options,devices,previous});
const ids=p=>p.devices.map(d=>d.id);

test('choose only active, memory-feasible Linux devices without confusing their ordinals with Windows',()=>{
  const devices=cards(1,1,1,1,1);
  devices[1].freeBytes=0;
  devices[2].id='Vulkan8';
  devices[3].vramLimitBytes=1024;
  devices[4].id='Vulkan5';
  const before=structuredClone(devices);
  const p=choose(devices);
  assert.deepEqual(ids(p),['Vulkan0','Vulkan8','Vulkan5']);
  assert.deepEqual(p.layerCounts,[9,9,10]);
  assert.deepEqual(p.omitted,[{id:'Vulkan0',reason:'insufficient-memory'},{id:'Vulkan2',reason:'insufficient-memory'}]);
  assert.deepEqual(devices,before);
  assert.deepEqual(choose(devices),p);
  devices[0].freeBytes=0;
  assert.throws(()=>choose(devices),/Insufficient GPU memory/);
});

test('an added stage must earn its extra serial work, even when it lowers the peak',()=>{
  const devices=cards(1,1,1,5);
  const all=chooseAfterUnload({...options,devices});
  assert.equal(all.bottleneckMs,9);
  const p=choose(devices);
  assert.deepEqual(p.layerCounts,[9,9,10]);
  assert.equal(p.bottleneckMs,10);
  assert.deepEqual(p.omitted,[{id:'Vulkan2',reason:'no-gain'}]);
  devices[3].layerMs=2;
  assert.deepEqual(choose(devices).layerCounts,[8,8,8,4]);
  assert.deepEqual(choose(cards(2,1,1,1)).layerCounts,[4,8,8,8]);
  assert.deepEqual(choose(cards(1,1,1,1)).layerCounts,[7,7,7,7]);
});

test('unknown timings share a single estimate and never become measured observations',()=>{
  const p=choose(cards(undefined,1,2,40));
  assert.deepEqual(p.layerCounts,[7,14,7]);
  assert.equal(p.policy,'estimated-layer-ms');
  assert.equal(p.devices[0].layerMs,undefined);
  assert.equal(p.devices[0].stageMs,null);
  assert.equal(p.bottleneckMs,null);
  assert.equal(p.linuxBottleneckMs,14);
  const cold=choose(cards(undefined,undefined,undefined));
  assert.equal(cold.policy,'equal-stage-speed');
  assert.equal(cold.linuxBottleneckMs,null);
  assert.deepEqual(cold.layerCounts,[9,9,10]);
});

test('stable rosters survive slight jitter, but lose to a clear improvement or current memory constraints',()=>{
  const devices=cards(1,1,1,1,1,1,1,1);
  const previous=choose(devices);
  assert.deepEqual(previous.layerCounts,[4,4,4,4,4,4,4]);
  assert.deepEqual(previous.omitted,[{id:'Vulkan6',reason:'no-gain'}]);
  devices[3].layerMs=1.01;
  assert.deepEqual(choose(devices).omitted,[{id:'Vulkan2',reason:'no-gain'}]);
  const steady=choose(devices,previous);
  assert.deepEqual(ids(steady),ids(previous));
  assert.equal(steady.devices[3].layerMs,1.01);
  assert.deepEqual(steady.omitted,[{id:'Vulkan6',reason:'stability'}]);
  devices[3].layerMs=1.1;
  assert.deepEqual(choose(devices,previous).omitted,[{id:'Vulkan2',reason:'no-gain'}]);
  devices[3].layerMs=1;
  devices[3].freeBytes=0;
  assert.deepEqual(choose(devices,previous).omitted,[{id:'Vulkan2',reason:'insufficient-memory'}]);
});

test('one byte of VRAM jitter does not reshuffle an otherwise identical resident route',()=>{
  const devices=cards(1,1,1);
  devices[0].freeBytes=26*GiB;
  devices[0].worker={backend:'cuda',arch:'sm_120'};
  for(const d of devices.slice(1)) d.worker={backend:'hip',arch:'gfx1201'};
  // Arrange an exact tie in the smallest spare capacity. Cold selection
  // would switch at the next probe even though both costs are identical.
  const initial=choose(devices);
  devices[2].freeBytes=initial.devices[2].estimatedVramBytes+initial.devices[0].spareBytes;
  const prior=choose(devices);
  assert.deepEqual(prior.layerCounts,[9,9,10]);
  devices[2].freeBytes--;
  assert.deepEqual(choose(devices).layerCounts,[9,10,9]);
  const stable=choose(devices,prior);
  assert.deepEqual(stable.layerCounts,prior.layerCounts);
  assert.equal(stable.devices[2].spareBytes,prior.devices[2].spareBytes-1);
  assert.equal(stable.bottleneckMs,10);
  // The previous counts are not a license to spend the physical buffer
  // when another equally fast layout still fits with the full margin.
  devices[2].freeBytes=prior.devices[2].estimatedVramBytes+512*2**20;
  assert.deepEqual(choose(devices,prior).layerCounts,[9,9,10]);
  devices[2].freeBytes--;
  assert.deepEqual(choose(devices,prior).layerCounts,[9,10,9]);
  devices[2].freeBytes=32*GiB;
  devices[2].vramLimitBytes=prior.devices[2].estimatedVramBytes-1;
  assert.deepEqual(choose(devices,prior).layerCounts,[9,10,9]);
});

test('retained cuts use current stage costs and move for material improvements',()=>{
  const devices=cards(1,1,1),prior=choose(devices);
  devices[2].layerMs=1.01;
  const stable=choose(devices,prior);
  assert.deepEqual(stable.layerCounts,prior.layerCounts);
  assert.equal(stable.devices[2].stageMs,10.1);
  assert.equal(stable.linuxBottleneckMs,10.1);
  assert.equal(stable.bottleneckMs,10.1);
  devices[2].layerMs=1.2;
  const faster=choose(devices,prior);
  assert.deepEqual(faster,choose(devices));
  assert.deepEqual(faster.layerCounts,[10,10,8]);
});

test('only full MXFP4 caches and one local card can opt into the elastic route',()=>{
  const devices=cards(1,1);
  for(const layers of [undefined,{}, {localCards:2}, {localCards:1,localTo:27},{localCards:1,remoteFrom:1}])
    assert.throws(()=>chooseElastic({...options,devices,layers}),/28 MXFP4/);
  assert.throws(()=>chooseElastic({...options,devices,profile:'iq2'}),/28 MXFP4/);
  const p=chooseElastic({...options,devices,layers:{localCards:1,localTo:28,remoteFrom:0},profile:'mxfp4-q8'});
  assert.deepEqual(p.windowsRange,[1,27]);
});

test('one local and eight remote cards can all earn their place in PCI order',()=>{
  const devices=cards(1,...Array(8).fill(4/3));
  const p=choose(devices);
  assert.deepEqual(p.layerCounts,[4,...Array(8).fill(3)]);
  assert.deepEqual(ids(p),devices.map(d=>d.id));
  assert.deepEqual(p.omitted,[]);
});

test('every one of eight cards can earn its place by capacity or speed',()=>{
  const timed=choose(cards(1,1,1,1,4/3,4/3,4/3,4/3));
  assert.deepEqual(timed.layerCounts,[4,4,4,4,3,3,3,3]);
  assert.deepEqual(timed.omitted,[]);
  const small=cards(1,1,1,1,1,1,1,1);
  small.forEach((card,i)=>card.freeBytes=(i?6.5:18.5)*GiB);
  const fitted=choose(small);
  assert.deepEqual(fitted.layerCounts,[7,3,3,3,3,3,3,3]);
  assert.ok(fitted.devices.every(d=>d.spareBytes>=0));
  small.pop();
  assert.throws(()=>choose(small),/Insufficient GPU memory/);
});

test('invalid or duplicate evidence cannot be hidden by subset selection',()=>{
  for(const patch of [{id:'Vulkan0'},{layerMs:-1},{layerMs:NaN},{freeBytes:'1'},{vramLimitBytes:0}]) {
    const devices=cards(1,1,1,200);
    Object.assign(devices[3],patch);
    assert.throws(()=>choose(devices));
  }
  assert.throws(()=>choose(cards(1)));
  assert.equal(choose(cards(...Array(10).fill(1))).layerCounts.reduce((s,n)=>s+n,0),28);
  assert.throws(()=>choose(cards(...Array(30).fill(1))),/remote GPUs/);
  assert.deepEqual(choose(cards(1,1)).layerCounts,[14,14]);
  assert.throws(()=>chooseElastic({...options,devices:cards(1,1),fullCache:'true'}));
});
