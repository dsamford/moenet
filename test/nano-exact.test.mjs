import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {privateListKind,privateSet,writePrivateDocument} from '../runtime/wan/private-experts.mjs';
import {loadPrivateNano,planPrivateNano} from '../runtime/wan/nano-private-plan.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {compileExact} from '../tools/resident-exact.mjs';
import {chooseGpuLayout,gpuPlan} from '../tools/gpu-plan.mjs';
import {chooseAfterUnload} from '../tools/gpu-benchmark.mjs';
import {chooseElastic} from '../runtime/wan/elastic-placement.mjs';
import {chooseChain} from '../tools/gpu-chain-plan.mjs';
import {bindNanoSplits,confirmNanoAllocations,nanoAllocation,nanoAssignment,nanoExpertBytes,
  nanoIpcBytes,nanoMargin,nanoReportSplits,offersNanoExact,publicNanoPlacement} from '../runtime/wan/nano-split.mjs';

const profile='mxfp4',modelSha256=gpuModel(profile).sha256,GiB=2**30;
const enabled={MOENET_EXPERT_OVERLAP:'1'},id=i=>'Vulkan'+i;
const device=i=>({id:id(i),freeBytes:64*GiB,nanoSplit:true,worker:{id:id(i),expertPoolV1:true,expertAdmissionV2:true,
  backend:['hip','sycl','cuda'][i],arch:['gfx1201','B60','sm_120'][i],pci:'0000:0'+(i+1)+':00.0',
  path:'matrix',index:0,experts:'int8'}});
const options={profile,tokens:16384,outputCap:4096,rows:16,depth:12};
const fixed=(site='remote')=>[{site,from:id(0),to:id(1),layer:23,ids:[3,8,50,511]}];
const records=[
  {from:id(0),to:id(1),layer:9,ids:[3,8]},
  {from:id(0),to:id(2),layer:9,ids:[5,42]},
  {from:id(0),to:id(2),layer:11,ids:[31,310,511]},
  {from:id(1),to:id(2),layer:16,ids:[9,10]}
];
function price(sites,links,exact) {
  const cards=sites.flatMap(([site,n])=>Array.from({length:n},(_,i)=>({site,id:id(i),us:Array(28).fill(1000),
    memoryGBps:250,computeTops:30})));
  const batches=routed.map(block=>({block,count:32,phase:'verify',rows:1}));
  const hits=Array.from({length:512},(_,i)=>i%50===0&&i<500?32:0);
  const profiles=[{blocks:batches.map(b=>({...b,batchPresence:hits,activationCounts:hits}))}];
  const config={cards,links:links.map(l=>({...l,latencyUs:1000,bandwidthGBps:24,split:true})),exact};
  return {inexact:true,model:'nano',modelSha256,cards:cards.map(({site,id,us})=>({site,id,us})),splits:[],
    exact:compileExact('nano',config,profiles,new Map([[1,batches]]))};
}
function setup(exact={fixed:fixed()}) {
  return {...options,layers:{localCards:1,remoteFrom:10,localTo:10},devices:[device(0),device(0),device(1)],
    expertPlan:price([['coordinator',1],['remote',2]],fixed(),exact)};
}

test('Nano fixed IDs constrain whole cuts and active roster even when an unsplit alternative would fit',()=>{
  const opts=setup(),result=chooseGpuLayout(opts);
  assert.deepEqual(result.layerCounts,[10,13,5]);
  assert.deepEqual(result.expertMoves.map(({bytes,experts,...m})=>m),fixed().map(m=>({...m,inexact:true})));
  assert.equal(result.expertMoves[0].bytes,4*nanoExpertBytes);
  assert.ok(result.expertCostMs[1]>13);
  assert.equal(publicNanoPlacement(result).expertMoves[0].ids,undefined);
  assert.deepEqual(result.expertMoves[0].ids,fixed()[0].ids);
  const elastic={...opts,layers:{localCards:1}};
  assert.equal(chooseElastic(elastic).devices.length,3);
  for(const change of [
    o=>delete o.layers,
    o=>o.devices[2].nanoSplit=false,
    o=>o.devices[1].worker.expertPoolV1=false,
    o=>o.devices[1].freeBytes=6*GiB,
    o=>o.expertPlan.modelSha256='a'.repeat(64),
    o=>o.layers.remoteFrom=o.layers.localTo=23
  ]) {
    const copy=structuredClone(opts);
    change(copy);
    assert.throws(()=>chooseGpuLayout(copy),/fixed Nano/);
  }
  elastic.devices[2].nanoSplit=false;
  assert.throws(()=>chooseElastic({...elastic,previous:result}),/fixed Nano/);
});

test('Nano auto searches a tight alternative using a non-suffix expert set inside the owner range',()=>{
  const opts=setup({layers:[12],maxExperts:192}),before=chooseGpuLayout({...opts,expertPlan:undefined});
  const bytes=192*nanoExpertBytes;
  opts.devices.forEach((d,i)=>{d.freeBytes=before.devices[i].estimatedVramBytes+nanoMargin+
      (i?nanoIpcBytes+(i===1?-bytes:bytes):0);});
  assert.throws(()=>chooseGpuLayout({...opts,expertPlan:undefined}),/Insufficient/);
  const result=chooseAfterUnload(opts);
  assert.deepEqual(result.layerCounts,[10,9,9]);
  assert.equal(result.expertMoves.length,1);
  const [m]=result.expertMoves;
  assert.equal(m.layer,12);
  assert.equal(m.ids.length,192);
  assert.ok(m.ids.includes(1)&&!m.ids.includes(50)&&!m.ids.includes(511));
  assert.deepEqual(result.devices.map(d=>d.spareBytes),Array(3).fill(nanoMargin));
  opts.devices[2].freeBytes--;
  assert.throws(()=>chooseAfterUnload(opts),/Insufficient/);
});

test('multi-host fixed expert placement requires its site even when other machines have full caches',()=>{
  const machine=(name,count)=>({id:name,held:routed.map((_,i)=>i),cards:Array.from({length:count},(_,i)=>device(i)),
    rttMs:name==='lab'?200:1,link:'internet',upMbps:100,downMbps:100});
  const sites=[['coordinator',1],['lab',2],['third',1]];
  const [coordinator,...machines]=sites.map(([name,n])=>machine(name,n));
  const group=fixed('lab');
  group[0].layer=15;
  const opts={...options,coordinator,machines,include:['third'],expertPlan:price(sites,group,{fixed:group})};
  const result=chooseChain(opts);
  assert.equal(result.ids.length,2);
  assert.deepEqual(result.expertMoves[0].ids,group[0].ids);
  assert.deepEqual(nanoAssignment(result,'third',profile),{});
  assert.equal(nanoAssignment(result,'lab',profile).nanoSplit.version,2);
  assert.throws(()=>chooseChain({...opts,exclude:['lab']}),/excluded/);
  machines[0].cards[0].nanoSplit=false;
  assert.throws(()=>chooseChain(opts),/fixed Nano/);
});

function fixture() {
  const plan=gpuPlan(16384,3,profile,[7,7,7,7],4096,16,'fixed',false,[true,true,true,true],undefined,{localCards:1});
  const workers=plan.sites.linux.gpus.map((g,i)=>({device:id(i),index:g.index,blocks:g.routedBlocks}));
  const site={profile,workers,natives:Object.fromEntries(workers.map((w,i)=>[w.device,device(i).worker]))};
  const placement={expertMoves:records.map(m=>({...m,site:'lab',inexact:true}))};
  return {site,plan,assignment:structuredClone(nanoAssignment(placement,'lab',profile).nanoSplit)};
}

test('Nano exact IDs cannot silently opt into a different kernel',()=>{
  const opts=setup();
  delete opts.expertPlan.inexact;
  assert.throws(()=>chooseGpuLayout(opts),/inexact:true/);
  for(const bad of [undefined,false,'true',1]) {
    const {plan,site,assignment}=fixture();
    if(bad===undefined) delete assignment.moves[1].inexact;
    else assignment.moves[1].inexact=bad;
    assert.throws(()=>bindNanoSplits(plan,site,'linux',assignment,enabled),/Nano expert placement/);
  }
});

test('Nano exact v2 binds many owners and helpers to local hardware and checks each physical allocation once',async()=>{
  const {plan,site,assignment}=fixture();
  assert.deepEqual(assignment,{version:2,modelSha256,moves:records.map(m=>({...m,inexact:true}))});
  const initial=plan.sites.linux.estimatedVramBytes;
  site.nanoSplits=bindNanoSplits(plan,site,'linux',assignment,enabled);
  assert.equal(plan.sites.linux.estimatedVramBytes,initial+6*nanoIpcBytes);
  assert.deepEqual(plan.sites.linux.gpus.map(g=>g.expertWeightDelta),[-7*nanoExpertBytes,0,7*nanoExpertBytes]);
  const workers=[];
  for(const [i,w] of site.workers.entries()) {
    const binding=site.nanoSplits.get(w.device),memory=nanoAllocation(binding);
    const pools=new Map();
    if(i===2) assert.equal(binding.env,undefined);
    else assert.equal(binding.env.MNB_MODEL_SHA256,modelSha256);
    for(const p of binding.placements) {
      const target=p.backend+' '+p.pci;
      pools.set(target,(pools.get(target)??0)+p.bytes);
      memory.observe('MOENET_EXPERT_PLACED BLOCK '+p.block+' TO '+target+' EXPERTS '+p.experts);
    }
    for(const [target,n] of pools)
      memory.observe('MOENET_EXPERT_HELPER_MEMORY '+target+' PAYLOAD '+n+' WEIGHTS '+(n+16)+' SCRATCH 24 HOST 100');
    memory.observe('MOENET_GPU_MEMORY WEIGHTS 1000 STATE 100 SCRATCH 200 HOST 10');
    workers.push({nanoMemory:await memory.check(p=>p)});
  }
  const totals=[1300,1340+2*nanoExpertBytes,1380+7*nanoExpertBytes];
  site.nanoBudgets=new Map(totals.map((bytes,i)=>[i+1,bytes+nanoMargin]));
  const reported=[];
  confirmNanoAllocations(site,site.workers,workers,{gpu:(i,m)=>reported.push(m)});
  assert.deepEqual(reported.map(m=>m.weightBytes+m.scratchBytes+m.stateBytes),totals);
  assert.doesNotMatch(JSON.stringify(reported),/pools|ids|pci/);
  site.nanoBudgets.set(3,totals[2]+nanoMargin-1);
  assert.throws(()=>confirmNanoAllocations(site,site.workers,workers),/Nano expert placement/);
  const missing=nanoAllocation(site.nanoSplits.get(id(0)));
  missing.observe('MOENET_GPU_MEMORY WEIGHTS 1000 STATE 100 SCRATCH 200 HOST 10');
  await assert.rejects(missing.check(p=>p),/missing helper/);
});

test('Nano exact preflight rejects mismatched owner, duplicate or unordered IDs, wrong model and legacy workers',()=>{
  assert.equal(offersNanoExact(device(0).worker,enabled),true);
  assert.equal(offersNanoExact(device(0).worker,{}),false);
  for(const change of [
    a=>a.modelSha256='a'.repeat(64),
    a=>a.version=1,
    a=>a.moves[0].ids=[2,1],
    a=>a.moves[0].ids=[0,512],
    a=>a.moves[0].layer=16,
    a=>a.moves[1].ids=[8],
    a=>a.moves[0].pci='0000:01:00.0',
    (a,s)=>s.natives.Vulkan2.expertPoolV1=false,
    (a,s)=>s.natives.Vulkan1.expertAdmissionV2=false,
    (a,s)=>s.natives.Vulkan0.pci=s.natives.Vulkan2.pci
  ]) {
    const {plan,site,assignment}=fixture();
    change(assignment,site);
    assert.throws(()=>bindNanoSplits(plan,site,'linux',assignment,enabled),/Nano expert placement/);
  }
});

const key='5c'.repeat(32),hide=({ids,...m})=>({...m,experts:ids.length,set:privateSet(key,modelSha256,m.layer,ids)});

test('a private Nano route has the memory and layers of the same shared list',()=>{
  const worker='0123456789abcdef',opts=setup(),shared=chooseGpuLayout(opts),{expertPlan,...plain}=opts;
  const route={version:1,modelSha256,inexact:true,layers:shared.devices.map((d,i)=>[(i?worker:'coordinator')+'/'+d.id,shared.layerCounts[i]]),
    moves:fixed(worker).map(hide)};
  const plan=(change=x=>x,o=plain,id=worker)=>planPrivateNano({route:change(structuredClone(route)),worker},id,o),mine=plan();
  assert.deepEqual(mine.layerCounts,shared.layerCounts);
  assert.deepEqual(mine.devices,shared.devices);
  assert.deepEqual(mine.expertMoves,shared.expertMoves.map(({ids,...m})=>({...m,set:route.moves[0].set})));
  assert.doesNotMatch(JSON.stringify([mine,nanoAssignment(mine,'remote',profile)]),/"ids"/);
  assert.throws(()=>plan(undefined,plain,'f'.repeat(16)),/is for machine/);
  assert.throws(()=>plan(undefined,{...plain,layers:undefined}),/one file per layer/);
  assert.throws(()=>plan(undefined,{...plain,layers:{localCards:1,remoteFrom:11}}),/lacks layer files/);
  assert.throws(()=>plan(undefined,{...plain,devices:plain.devices.slice(0,2)}),/other cards/);
  assert.throws(()=>plan(r=>({...r,inexact:false})),/inexact:true/);
  const less=(i,d)=>({...plain,devices:plain.devices.map((x,j)=>i===j?{...x,...d}:x)});
  assert.throws(()=>plan(undefined,less(2,{vramLimitBytes:mine.devices[2].estimatedVramBytes+nanoMargin-1})),/Vulkan1 lacks 1 bytes/);
  assert.throws(()=>plan(undefined,less(1,{nanoSplit:undefined})),/needs native INT8 pools/);
});

test('version 3 binds the numbers of this machine exactly like version 2',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-nano-private-')),file=join(dir,'list.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const list=(change={})=>writePrivateDocument(file,'nano',{kind:privateListKind,modelSha256,key,sets:records.map(({layer,ids})=>({layer,ids})),...change});
  await list();
  const open=fixture(),env={...enabled,MOENET_EXPERT_PRIVATE:file};
  const assignment=nanoAssignment({expertMoves:records.map(m=>({...hide(m),site:'lab',inexact:true}))},'lab',profile).nanoSplit;
  assert.equal(assignment.version,3);
  assert.doesNotMatch(JSON.stringify(assignment),/"ids"/);
  const bind=(a=assignment,source=env)=>{const f=fixture();return [bindNanoSplits(f.plan,f.site,'linux',a,source),f.plan];};
  const [bindings,plan]=bind();
  assert.deepEqual([bindings,plan],[bindNanoSplits(open.plan,open.site,'linux',open.assignment,enabled),open.plan]);
  assert.deepEqual(nanoReportSplits(assignment,bindings,id(0)).map(({to,layer,experts,kind,sameKernel})=>[to,layer,experts,kind,sameKernel]),
    [[2,9,2,'private',false],[3,9,2,'private',false],[3,11,3,'private',false]]);
  for(const change of [a=>{a.moves[0].experts=3;},a=>{a.moves[0].layer=10;},a=>{a.moves[0].set='b'.repeat(64);}]) {
    const a=structuredClone(assignment);
    change(a);
    assert.throws(()=>bind(a),/Private experts/);
  }
  const mixed=structuredClone(assignment);
  mixed.moves[0].ids=[3,8];
  assert.throws(()=>bind(mixed),/Nano expert placement/);
  assert.throws(()=>bind(assignment,enabled),/MOENET_EXPERT_PRIVATE/);
  await list({key:'00'.repeat(32)});
  assert.throws(()=>bind(),/no set that matches layer 9/);
});

test('the coordinator reads a private Nano route only in its own form',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-nano-route-')),file=join(dir,'route.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const model=gpuModel(profile),worker='0123456789abcdef',load=async(site=worker,more={})=>{
    await writeFile(file,JSON.stringify({version:1,modelSha256,layers:[['coordinator/Vulkan0',10],[site+'/Vulkan0',18]],moves:[{...hide(fixed()[0]),site:'coordinator',layer:3,to:'Vulkan1'}],...more}));
    return loadPrivateNano(file,model);
  };
  assert.equal(loadPrivateNano(undefined,model),undefined);
  await assert.rejects(load(),/outside the route/);
  const layers=[['coordinator/Vulkan0',5],['coordinator/Vulkan1',5],[worker+'/Vulkan0',18]];
  assert.equal((await load(worker,{layers})).worker,worker);
  await assert.rejects(load('x',{layers:[...layers.slice(0,2),['lab/Vulkan0',18]]}),/16-character/);
  await writeFile(file,'{"ids":[457');
  assert.throws(()=>loadPrivateNano(file,model),e=>/not valid JSON/.test(e.message)&&!e.message.includes('457'));
});
