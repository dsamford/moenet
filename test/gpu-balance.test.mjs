import {chooseAfterUnload,reviewResident} from '../tools/gpu-benchmark.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {gpuLayout} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {workerArguments} from '../runtime/wan/transport.mjs';
import {chooseGpuLayout,gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';

const profile='mxfp4',tokens=16384,outputCap=4096;
const cards=()=>['Vulkan0','Vulkan0','Vulkan1'].map(id=>({id,freeBytes:32e9}));
const choose=(devices,options={})=>chooseGpuLayout({
  profile,tokens,outputCap,devices,flexible:true,fullCache:true,...options
});

test('a verified Linux shard 0 lets fresh probes shift the site boundary in either direction',()=>{
  const devices=cards();
  for(const [gb,expected] of [[23,[9,9,10]],[16,[5,11,12]],[15,[4,12,12]],
    [8,[1,13,14]],[17,[5,11,12]],[17.25,[6,11,11]],[23,[9,9,10]],[16,[5,11,12]]]) {
    devices[0].freeBytes=gb*1e9;
    const plan=choose(devices);
    assert.deepEqual(plan.windowsRange,[1,14]);
    assert.deepEqual(plan.layerCounts,expected);
    assert.ok(plan.devices.every(d=>d.spareBytes>=0));
  }
  assert.deepEqual(choose(devices).devices.map(d=>d.estimatedVramBytes),
    [15220062912,20354998816,22120281984]);
  assert.deepEqual(choose(devices,{rows:8,draftMode:'fixed'}).devices.map(d=>d.estimatedVramBytes),
    [15181400512,20298424096,22079916928]);
  assert.throws(()=>choose(devices,{fullCache:false}),/Insufficient GPU memory/);
  assert.throws(()=>choose(devices,{flexible:false}),/Insufficient GPU memory/);
  assert.throws(()=>choose(devices,{fullCache:'true'}),/placement mode/);
  devices[0].freeBytes=32e9;
  assert.deepEqual(choose(devices,{fullCache:false}).windowsRange,[7,14]);
  assert.deepEqual(choose(devices,{flexible:false}).layerCounts,[7,10,11]);
  assert.deepEqual(choose(devices,{profile:'iq2'}).layerCounts,[14,7,7]);
  assert.deepEqual(choose(devices.slice(0,2)).layerCounts,[14,14]);
});

test('rebalance respects remote free bytes, local caps and the reserved attention window',()=>{
  const devices=cards();
  devices[0].vramLimitBytes=16e9;
  devices[1].freeBytes=19e9;
  assert.deepEqual(choose(devices).layerCounts,[5,10,13]);
  devices[2].vramLimitBytes=19e9;
  assert.throws(()=>choose(devices),/Insufficient GPU memory/);
  devices[1].freeBytes=32e9;
  assert.deepEqual(choose(devices).layerCounts,[5,13,10]);
  delete devices[2].vramLimitBytes;
  devices[0].vramLimitBytes=23e9;
  assert.deepEqual(choose(devices,{tokens:1000000}).layerCounts,[6,11,11]);
  assert.deepEqual(choose(devices).layerCounts,[9,9,10]);
  devices[0].vramLimitBytes=7875405791;
  assert.throws(()=>choose(devices),/Windows Vulkan0 short by 1 byte/);
});

test('all 90 new cuts preserve the full model, and neither Linux GPU may span four files',async()=>{
  const example=async name=>JSON.parse(await readFile(
    new URL('../examples/gpu-'+name+'-2gpu.json',import.meta.url),'utf8'));
  const win=await example('windows'),lin=await example('linux');
  const ref=gpuPlan(tokens,2,profile,undefined,outputCap);
  let checked=0;
  for(let w=1;w<7;w++) for(let second=w+1;second<28;second++) {
    const layerCounts=[w,second-w,28-second];
    // With a cut inside shard 0, a second cut before shard 1 makes the
    // last GPU span four files. A cut past shard 2 overloads the middle GPU.
    if(second<7||second>21) {
      assert.throws(()=>gpuLayout(2,profile,layerCounts),/three GGUF files/);
      continue;
    }
    const plan=gpuPlan(tokens,2,profile,layerCounts,outputCap);
    const {windows,linux}=plan.sites;
    assert.deepEqual([...windows.routedBlocks,...linux.routedBlocks],routed);
    assert.deepEqual(plan.wan,ref.wan);
    for(const key of ['weightFileBytes','targetStateBytes','headStateBytes'])
      assert.equal(windows[key]+linux[key],ref.sites.windows[key]+ref.sites.linux[key]);
    assert.deepEqual(linux.files,['manifest.json',...[0,1,2,3].map(i=>'segment-'+i+'.gguf')]);
    const config=site=>siteConfig({...site,profile,layerCounts},tokens,outputCap);
    const a=config(win),b=config(lin);
    assert.deepEqual(a.owners,b.owners);
    validateGroups(a.owners,profile);
    for(const owner of [...a.workers,...b.workers]) {
      const paths=owner.segments.map(i=>'segment-'+i+'.gguf');
      const [model,secondModel,thirdModel]=paths;
      assert.deepEqual(workerArguments(owner,model,2,{secondModel,thirdModel}),
        [model,owner.device,'2',owner.blocks.join(','),...paths.slice(1)]);
    }
    checked++;
  }
  assert.equal(checked,90);
});

test('resident free bytes exclude our allocations and a spare-memory tie alone cannot evict the model',()=>{
  const base={profile,tokens,outputCap,flexible:true,fullCache:false};
  const start=chooseGpuLayout({...base,devices:cards()});
  const devices=cards().map((d,i)=>({...d,freeBytes:[9e9,13e9,3e9][i],totalBytes:32e9}));
  const keep=reviewResident({...base,devices},start);
  assert.equal(keep.reload,false);
  assert.deepEqual(keep.to,start.layerCounts);
  devices[0].freeBytes=0;
  const lower=reviewResident({...base,devices},start);
  assert.equal(lower.reload,true);
  assert.equal(lower.reason,'memory-pressure');
  assert.ok(lower.to[0]<start.layerCounts[0]);
  const drained=cards();
  drained[0].freeBytes=20e9;
  const loaded=chooseAfterUnload({...base,devices:drained});
  assert.deepEqual(loaded.layerCounts,[7,10,11]);
  assert.equal(loaded.devices[0].freeBytes,20e9);
  assert.equal(loaded.devices[0].spareBytes,20e9-loaded.devices[0].estimatedVramBytes);
  drained[0].freeBytes=18e9;
  assert.throws(()=>chooseAfterUnload({...base,devices:drained}),/Insufficient/);
  for(const patch of [{freeBytes:-1},{totalBytes:-1},{id:'other'}])
    assert.throws(()=>reviewResident({...base,devices:[{...devices[0],...patch},...devices.slice(1)]},start));
});

test('a tighter spread cannot evict a warm route when the slowest stage is unchanged',()=>{
  // Replay the two-site 16K trial. A cold planner prefers 5/11/12, but it
  // would still leave 12 layers on the longest stage and repeat warm-up.
  const base={profile,tokens,outputCap,flexible:true,fullCache:true};
  const initial=cards();
  initial[0].freeBytes=14789115904;
  const start=chooseAfterUnload({...base,devices:initial});
  assert.deepEqual(start.layerCounts,[4,12,12]);
  const devices=cards().map((d,i)=>({...d,freeBytes:[2882535424,11551862784,11557036032][i]}));
  const cold=devices.map((d,i)=>({...d,freeBytes:d.freeBytes+start.devices[i].estimatedVramBytes}));
  assert.deepEqual(chooseAfterUnload({...base,devices:cold}).layerCounts,[5,11,12]);
  const memory=new ResidentMemory();
  const keep=reviewResident({...base,devices},start,memory);
  assert.equal(keep.reload,false);
  assert.deepEqual(keep.to,start.layerCounts);
  // A single Linux timing cannot be compared against untimed layer counts.
  const partial=devices.map((d,i)=>i===1?{...d,layerMs:3}:d);
  assert.equal(reviewResident({...base,devices:partial},start,memory).reload,false);
  // With both Linux timings, moving one layer off the slower GPU helps. The
  // coordinator needs memory for it that a cold start would find as well.
  partial[0]={...partial[0],freeBytes:partial[0].freeBytes+1e9};
  partial[2].layerMs=2.9;
  const timed=reviewResident({...base,devices:partial},start,memory);
  assert.equal(timed.reload,true);
  assert.deepEqual(timed.to,[5,11,12]);
  // More headroom now improves the actual limiting stage.
  devices[0].freeBytes=6e9;
  const faster=reviewResident({...base,devices},start,memory);
  assert.equal(faster.reload,true);
  assert.equal(faster.reason,'balance');
  assert.deepEqual(faster.to,[6,11,11]);
});

test('a fixed Windows stage cannot mask a faster Linux split on a resident route',()=>{
  const base={profile:'iq2',tokens,outputCap,flexible:true,fullCache:false};
  const initial=cards();
  initial[1].freeBytes=5.8e9;
  const start=chooseAfterUnload({...base,devices:initial});
  assert.deepEqual(start.layerCounts,[14,5,9]);
  const devices=cards().map(d=>({...d,freeBytes:10e9}));
  const change=reviewResident({...base,devices},start);
  assert.equal(change.reason,'balance');
  assert.deepEqual(change.to,[14,7,7]);
});

test('a resident Linux card under pressure sheds work while local operator limits remain hard',()=>{
  const base={profile,tokens,outputCap,flexible:true,fullCache:false};
  const devices=cards();
  devices[0].vramLimitBytes=20e9;
  const start=chooseGpuLayout({...base,devices});
  assert.deepEqual(start.layerCounts,[7,10,11]);
  devices[0].freeBytes=9e9;
  devices[1].freeBytes=120e6;
  devices[2].freeBytes=10e9;
  const change=reviewResident({...base,devices},start);
  assert.equal(change.reload,true);
  assert.equal(change.to[0],7);
  assert.ok(change.to[1]<10);
  assert.ok(change.to[2]>11);
  devices[0].vramLimitBytes=18e9;
  assert.throws(()=>reviewResident({...base,devices},start),/Insufficient/);
  devices[0].vramLimitBytes=19e9;
  devices[0].freeBytes=19e9;
  assert.equal(chooseAfterUnload({...base,devices:cards().map((d,i)=>i?d:devices[0])}).layerCounts[0],7);
});
