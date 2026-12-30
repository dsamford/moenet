import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gpuLayout} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {chooseGpuLayout,gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';

const cards=()=>['Vulkan0','Vulkan0','Vulkan1'].map(id=>({id,freeBytes:32*2**30}));
const example=async site=>JSON.parse(await readFile(
  new URL('../examples/gpu-'+site+'-2gpu.json',import.meta.url),'utf8'));

test('automatic balancing preserves the site boundary at 16K and 1M',()=>{
  for(const tokens of [16384,1000000]) for(const profile of ['mxfp4','iq2']) {
    const fixed=profile==='iq2'?[14,7,7]:[7,7,14];
    const balanced=profile==='iq2'?[14,7,7]:[7,10,11];
    const choose=devices=>chooseGpuLayout({tokens,profile,devices});
    assert.deepEqual(gpuPlan(tokens,2,profile).layerCounts,fixed);
    assert.deepEqual(gpuPlan(tokens,2,profile,fixed),gpuPlan(tokens,2,profile));
    const pair=cards().slice(0,2);
    // The fixed MXFP4 14/14 route cannot fit a full window on a 32 GiB coordinator.
    if(profile==='mxfp4'&&tokens===1000000) {
      assert.throws(()=>choose(pair),/Windows Vulkan0 short/);
      pair[0].freeBytes=40*2**30;
    }
    assert.deepEqual(choose(pair).layerCounts,[14,14]);
    const plan=choose(cards());
    assert.deepEqual(plan.layerCounts,balanced);
    assert.equal(plan.linuxBottleneckMs,null);
    assert.ok(plan.devices.every(d=>d.spareBytes>=0));
    const {sites}=gpuPlan(tokens,2,profile,balanced);
    assert.deepEqual(plan.devices.map(d=>d.estimatedVramBytes),
      [...sites.windows.gpus,...sites.linux.gpus].map(g=>g.estimatedVramBytes));
  }
});

test('longer outputs reserve the full target window and cost every possible verification sweep',async()=>{
  const cfg=await example('windows'),tokens=16384;
  for(const [draftMode,width] of [[undefined,5],['fixed-4',5],['adaptive',8],['fixed',4]]) for(const cap of [2,3,4,5,8,9,16,256,1024,4096]) {
    const p=gpuPlan(tokens,1,'iq2',undefined,cap,undefined,draftMode);
    const site=siteConfig(cfg,tokens,cap,{draftMode});
    assert.ok(site.owners.every(o=>o.maxDraft===(width===4?undefined:7)));
    assert.equal(p.outputCap,cap);
    assert.equal(site.context,p.context);
    assert.equal(p.reservedPositions,tokens+cap);
    assert.equal(p.wan.decodeAllAccepted.rows,cap-1);
    assert.equal(p.wan.decodeAllAccepted.sweeps,Math.ceil((cap-1)/width));
    assert.equal(p.wan.decodeAllRejected.sweeps,cap-1);
    assert.equal(p.wan.decodeAllRejected.rows,
      Array.from({length:cap-1},(_,i)=>Math.min(width,i+1)).reduce((a,b)=>a+b,0));
    assert.ok(site.owners.every(o=>(o.outputCap??16)===cap));
    if(cap%8===0) assert.equal(gpuPlan(1048576-cap,2,'mxfp4',undefined,cap).reservedPositions,1048576);
  }
  for(const cap of [1,'256',0,2.5,4097]) {
    assert.throws(()=>gpuPlan(tokens,1,'iq2',undefined,cap));
    assert.throws(()=>siteConfig(cfg,tokens,cap));
  }
  assert.throws(()=>gpuPlan(1048560,1,'iq2',undefined,256),/context/);
});

test('cross-site placement adapts to per-device budgets, context, timings and negotiated capabilities',()=>{
  const devices=cards();
  devices[0].freeBytes=26481786880;
  const choose=(options={})=>chooseGpuLayout({tokens:16384,profile:'mxfp4',devices,
    outputCap:256,flexible:true,...options});
  const balanced=choose();
  assert.deepEqual(balanced.layerCounts,[9,9,10]);
  assert.deepEqual(balanced.devices.map(d=>d.estimatedVramBytes),[22617475040,16593663040,18484205632]);
  assert.deepEqual(choose({rows:8,draftMode:'fixed'}).devices.map(d=>d.estimatedVramBytes),
    [22559765216,16555000640,18444975680]);
  assert.deepEqual(balanced.windowsRange,[7,14]);
  assert.equal(balanced.bottleneckMs,null);
  assert.deepEqual(choose({flexible:false}).layerCounts,[7,10,11]);
  assert.deepEqual(choose({profile:'iq2'}).layerCounts,[14,7,7]);
  assert.deepEqual(choose({tokens:1000000}).layerCounts,[7,10,11]);
  assert.throws(()=>choose({flexible:'true'}));
  devices[0].vramLimitBytes=balanced.devices[0].estimatedVramBytes;
  assert.deepEqual(choose().layerCounts,[9,9,10]);
  devices[0].vramLimitBytes--;
  assert.deepEqual(choose().layerCounts,[8,10,10]);
  devices[0].vramLimitBytes=20000000000;
  assert.deepEqual(choose().layerCounts,[7,10,11]);
  delete devices[0].vramLimitBytes;
  // Pressure on either Linux card can move its peer or the WAN boundary.
  devices[2].vramLimitBytes=17e9;
  assert.deepEqual(choose().layerCounts,[9,10,9]);
  devices[1].vramLimitBytes=17e9;
  assert.deepEqual(choose().layerCounts,[10,9,9]);
  delete devices[1].vramLimitBytes;
  delete devices[2].vramLimitBytes;
  devices[1].layerMs=2;devices[2].layerMs=1;
  assert.deepEqual(choose().layerCounts,[9,6,13]);
  assert.equal(choose().bottleneckMs,null);
  devices[0].layerMs=1;
  assert.deepEqual(choose().layerCounts,[11,5,12]);
  assert.equal(choose().bottleneckMs,12);
});

test('all 132 dual MXFP4 cuts with the regular cache preserve weights, state, coverage and WAN frame counts',()=>{
  const reference=gpuPlan(16384,2,'mxfp4',undefined,1024);
  const sum=(p,k)=>p.sites.windows[k]+p.sites.linux[k];
  let n=0;
  for(let w=7;w<=14;w++) for(let a=1;a<28-w;a++) {
    const candidate=gpuPlan(16384,2,'mxfp4',[w,a,28-w-a],1024);
    const {windows,linux}=candidate.sites;
    assert.deepEqual([...windows.routedBlocks,...linux.routedBlocks],routed);
    for(const k of ['weightFileBytes','targetStateBytes','headStateBytes'])
      assert.equal(sum(candidate,k),sum(reference,k));
    assert.equal(windows.files.includes('segment-1.gguf'),w>7);
    assert.equal(linux.files.includes('segment-1.gguf'),w<14);
    assert.ok(!linux.files.includes('segment-0.gguf'));
    assert.ok(!windows.files.includes('segment-2.gguf'));
    assert.deepEqual(candidate.wan,reference.wan);
    n++;
  }
  assert.equal(n,132);
});

test('every Linux cut accounts for dense blocks, attention and one context per intersected file',()=>{
  for(const profile of ['mxfp4','iq2']) {
    const fixed=gpuPlan(1000000,2,profile),home=fixed.layerCounts[0];
    for(let n=1;n<28-home;n++) {
      const counts=[home,n,28-home-n];
      const {sites,context,wan}=gpuPlan(1000000,2,profile,counts);
      assert.deepEqual(sites.windows,fixed.sites.windows);
      assert.deepEqual(wan,fixed.wan);
      const linux=sites.linux;
      for(const key of ['files','routedBlocks','weightFileBytes','targetStateBytes'])
        assert.deepEqual(linux[key],fixed.sites.linux[key],key+' '+counts);
      assert.deepEqual(linux.gpus.flatMap(g=>g.routedBlocks),routed.slice(home));
      for(const g of linux.gpus) {
        const start=g.routedBlocks[0],last=routed.indexOf(g.routedBlocks.at(-1));
        const end=routed[last+1]??38;
        const kv=[3,7,12,17,22,27,32,36].filter(id=>id>=start&&id<end).length;
        assert.equal(g.targetStateBytes,kv*1280*context+(end-start-kv)*2910720);
        const touched=[...new Set(g.routedBlocks.map(b=>Math.floor(routed.indexOf(b)/7)))];
        assert.deepEqual(g.segments,touched);
        assert.equal(g.oneScoreMatrixPerGraphBytes,touched.length*context*8*16*4);
      }
    }
  }
});

test('the two sites agree on disjoint partial shard ownership and exact MXFP4 tensor budgets',async()=>{
  const layerCounts=[7,10,11],profile='mxfp4';
  const plan=async site=>siteConfig({...await example(site),profile,layerCounts},16384);
  const win=await plan('windows'),lin=await plan('linux');
  assert.deepEqual(win.owners,lin.owners);
  assert.deepEqual([...win.workers,...lin.workers],lin.owners);
  assert.deepEqual(win.owners.map(o=>o.segments),[[0],[1,2],[2,3]]);
  assert.deepEqual(win.owners.map(o=>o.blocks),[routed.slice(0,7),routed.slice(7,17),routed.slice(17)]);
  for(const owner of win.owners) assert.deepEqual(owner.layerCounts,layerCounts);
  const {linux}=gpuPlan(16384,2,profile,layerCounts).sites;
  // First part of shard 2 includes physical blocks 20, 21 (dense), 22 and 23.
  const slice=19201760+1815127456*2+65777952+1779910880;
  assert.deepEqual(linux.gpus.map(g=>g.weightFileBytes),[12720437568+slice,12786216704*2-slice]);
  assert.equal(linux.files.filter(name=>name==='segment-2.gguf').length,1);
  layerCounts[1]=1;
  assert.deepEqual(win.owners[1].layerCounts,[7,10,11]);
});

test('loaded per-layer timings change the fastest feasible Linux cut',()=>{
  const devices=cards(),choose=profile=>chooseGpuLayout({tokens:16384,profile,devices});
  devices[0].layerMs=10;
  devices[1].layerMs=2;
  assert.deepEqual(choose('mxfp4').layerCounts,[7,10,11]);
  devices[2].layerMs=1;
  const slow=choose('mxfp4');
  assert.deepEqual(slow.layerCounts,[7,7,14]);
  assert.equal(slow.linuxBottleneckMs,14);
  assert.deepEqual(slow.devices.map(d=>d.stageMs),[70,14,14]);
  assert.deepEqual(choose('iq2').layerCounts,[14,4,10]);
  devices[1].layerMs=.5;
  assert.deepEqual(choose('mxfp4').layerCounts,[7,14,7]);
  assert.deepEqual(choose('iq2').layerCounts,[14,10,4]);
});

test('limits constrain each local card independently and a one-byte shortfall prevents admission',()=>{
  const devices=cards(),choose=()=>chooseGpuLayout({devices,tokens:1000000,profile:'mxfp4'});
  const {sites}=gpuPlan(1000000,2,'mxfp4');
  const fixed=[...sites.windows.gpus,...sites.linux.gpus].map(g=>g.estimatedVramBytes);
  devices[0].vramLimitBytes=fixed[0];
  devices[1].freeBytes=fixed[1];
  devices[1].vramLimitBytes=fixed[1]+1;
  devices[2].vramLimitBytes=fixed[2];
  assert.deepEqual(choose().layerCounts,[7,7,14]);
  assert.ok(choose().devices.every(d=>d.spareBytes===0));
  for(const [i,key] of [[0,'vramLimitBytes'],[1,'freeBytes'],[2,'vramLimitBytes']]) {
    devices[i][key]--;
    assert.throws(choose,/Insufficient GPU memory.*short by 1 byte/);
    devices[i][key]++;
  }
});

test('malformed layer counts, device memory and timing evidence fail closed',()=>{
  for(const counts of [null,{},[7,21],[7,10,10],[7,0,21],[7,10.5,10.5],[7,'10',11],[7,,11],[15,6,7],[6,16,6]])
    assert.throws(()=>gpuLayout(2,'mxfp4',counts),/layerCounts/);
  assert.throws(()=>gpuLayout(1,'iq2',[7,21]),/layerCounts/);
  for(const patch of [{freeBytes:-1},{freeBytes:2**53},{vramLimitBytes:0},{vramLimitBytes:null},
    {layerMs:'1'},{layerMs:0},{layerMs:Infinity},{layerMs:NaN},{id:'Vulkan0'}]) {
    const devices=cards();
    Object.assign(devices[2],patch);
    assert.throws(()=>chooseGpuLayout({devices}));
  }
});
