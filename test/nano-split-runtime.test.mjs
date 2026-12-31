import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseChain,reviewChain} from '../tools/gpu-chain-plan.mjs';
import {gpuBudget,gpuPlan,layerWeights,nanoSegmentLimit} from '../tools/gpu-plan.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {expertEnvironment} from '../runtime/wan/gpu-env.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {matchNative,workerSummary} from '../runtime/wan/gpu-native.mjs';
import {bindNanoSplits,confirmNanoAllocations,nanoAllocation,nanoAssignment,nanoExpertBytes,
  nanoIpcBytes,nanoMargin,nanoWorkerSource,offersNanoSplit} from '../runtime/wan/nano-split.mjs';

const profile='mxfp4',digest=gpuModel(profile).sha256;
const width=256*nanoExpertBytes,enabled={MOENET_EXPERT_OVERLAP:'1'};
const id=i=>'Vulkan'+i,pci=i=>'0000:0'+(i+1)+':00.0';
const worker=i=>({id:id(i),backend:'hip',experts:'int8',path:'matrix',arch:'gfx1201',
  pci:pci(i),index:3-i,nanoExpertSplit:true});
const move={site:'lab',from:id(0),to:id(1),layer:14,firstExpert:256,experts:256,bytes:width};
const request=()=>nanoAssignment({expertMoves:[move]},'lab',profile).nanoSplit;
function fixture() {
  // The requested machine is second in route order. Every site has a Vulkan0.
  const plan=gpuPlan(16384,3,profile,[3,4,7,14],4096,16,'fixed',false,[true,true,true,true],undefined,
    {localCards:1,boxes:[1,2],box:2});
  const site={profile,workers:plan.sites.linux.gpus.map((g,i)=>({index:g.index,device:id(i),blocks:g.routedBlocks})),
    natives:{Vulkan0:worker(0),Vulkan1:worker(1)}};
  return {site,plan};
}

test('legacy suffix support is HIP only and PCI ordinals stay private',()=>{
  const devices=[{deviceId:pci(0),paths:['matrix'],arch:'gfx1201',index:3,nanoExpertSplit:true}];
  const [w]=matchNative([{id:id(0),backend:'native',experts:'int8'}],[{id:id(0),deviceId:pci(0)}],
    {backends:[{backend:'hip',devices}]});
  assert.ok(offersNanoSplit(w,enabled));
  assert.equal(offersNanoSplit(w,{}),false);
  assert.equal(offersNanoSplit({...w,nanoExpertSplit:undefined},enabled),false);
  assert.equal(offersNanoSplit({...w,backend:'cuda'},enabled),false);
  assert.doesNotMatch(JSON.stringify(workerSummary(w)),/pci|index|slots|nanoExpertSplit/);
});

const architectures={hip:'gfx1201',cuda:'sm_120',sycl:'B60'};
function poolFixture(owner,helper) {
  const {site,plan}=fixture();
  const cards=[owner,helper],inventory={backends:[]};
  for(const backend of new Set(cards)) {
    const devices=[];
    for(const [i,name] of cards.entries()) if(name===backend)
      devices.push({index:devices.length,deviceId:pci(i),arch:architectures[name],paths:['matrix'],expertPoolV1:true});
    inventory.backends.push({backend,devices});
  }
  const matched=matchNative(cards.map((_,i)=>({id:id(i),backend:'native',experts:'int8'})),
    cards.map((_,i)=>({id:id(i),deviceId:pci(i)})),inventory);
  site.natives=Object.fromEntries(matched.map(w=>[w.id,w]));
  return {site,plan};
}

for(const owner of Object.keys(architectures)) for(const helper of Object.keys(architectures))
  test('Nano pool v1 resolves '+owner+' to '+helper+' using each backend’s own ordinals',()=>{
    const {site,plan}=poolFixture(owner,helper);
    const ordinal=owner===helper?1:0;
    const opts=chain();
    for(const [i,card] of opts.machines[0].cards.entries()) {
      const w=site.natives[card.id];
      assert.equal(w.index,i?ordinal:0);
      card.worker=workerSummary(w);
      assert.equal(card.worker.expertPoolV1,true);
      assert.doesNotMatch(JSON.stringify(card.worker),/pci|index|slots|deviceId/);
      card.nanoSplit=offersNanoSplit(w,enabled);
    }
    if(owner!==helper) {
      assert.equal(chooseChain(opts).expertMoves,undefined);
      assert.throws(()=>bindNanoSplits(plan,site,'linux',request(),enabled),/Nano expert placement/);
      opts.expertPlan.inexact=true;
    }
    const placement=chooseChain(opts);
    assert.deepEqual(placement.expertMoves,[{...move,...(owner!==helper&&{inexact:true})}]);
    const assignment=nanoAssignment(placement,'lab',profile).nanoSplit;
    const expected=request();
    if(owner!==helper) expected.moves[0].inexact=true;
    assert.deepEqual(assignment,expected);
    const bindings=bindNanoSplits(plan,site,'linux',assignment,enabled);
    const binding=bindings.get(id(0));
    assert.equal(binding.pool,true);
    assert.equal(binding.move,[routed[13],256,ordinal,pci(1),helper,'matrix',pci(0)].join(','));
    assert.equal(binding.to,3);
    assert.deepEqual(bindings.get(id(1)),{index:3});
    assert.deepEqual(plan.sites.linux.gpus.map(g=>g.expertWeightDelta),[-width,width]);
  });

test('Nano prefers pool staging on equal HIP GPUs with both ABIs and preserves the one-sided control',()=>{
  for(const both of [false,true]) {
    const {site,plan}=fixture();
    site.natives.Vulkan0.expertPoolV1=true;
    site.natives.Vulkan1.expertPoolV1=both;
    const bound=bindNanoSplits(plan,site,'linux',request(),enabled).get(id(0));
    assert.equal(Boolean(bound.pool),both);
    assert.equal(bound.move.split(',').length,both?7:4);
  }
});

test('Nano pool bindings reject mismatched ABI, invalid PCI identity and unsupported input paths on either side',()=>{
  for(const side of [0,1]) for(const change of [
    {expertPoolV1:undefined},{expertPoolV1:1},{expertPoolV1:false},{index:65535},{index:-1},
    {pci:pci(1-side)},{pci:'metal:0'},{pci:'missing'},{pci:'0000:01:00.8'},
    {path:'fp4'},{path:'dot-wave'},{experts:'nvfp4'},{backend:'metal'},{arch:''}
  ]) {
    const {site,plan}=poolFixture('cuda','sycl');
    Object.assign(site.natives[id(side)],change);
    const approved=request();
    approved.moves[0].inexact=true;
    assert.throws(()=>bindNanoSplits(plan,site,'linux',approved,enabled),/Nano expert placement|native expert pool binding/);
  }
  const {site,plan}=poolFixture('cuda','cuda');
  site.natives.Vulkan1.index=0;
  assert.throws(()=>bindNanoSplits(plan,site,'linux',request(),enabled),/Nano expert placement/);
});

test('Nano mixed hosts keep overlap on supporting devices and preserve unsupported-only checks',()=>{
  const intel={backend:'sycl'};
  assert.deepEqual(expertEnvironment(intel,nanoWorkerSource(intel,true,enabled)),{});
  assert.throws(()=>expertEnvironment(intel,nanoWorkerSource(intel,false,enabled)),/CUDA or HIP/);
  assert.deepEqual(expertEnvironment(worker(0),nanoWorkerSource(worker(0),true,enabled)),enabled);
});

test('the reported segment budget excludes runtime, coordinator and draft allocations exactly once',()=>{
  for(const head of [true,false]) {
    const card=worker(0),reserve=runtimeReserve(card);
    const plan=gpuPlan(16384,1,profile,[7,7,14],4096,16,'fixed',head,[reserve,reserve,reserve],undefined,
      {localCards:2,boxes:[1]});
    for(const g of plan.sites.windows.gpus) {
      const model=gpuModel(profile);
      const segment=gpuBudget(1,{blocks:g.routedBlocks,segments:g.segments},plan.context,model,
        layerWeights(model,true),plan.prefillRows,plan.maxDraft,head,reserve,false,true);
      assert.equal(nanoSegmentLimit(plan,g,card,head,g.estimatedVramBytes),segment.estimatedVramBytes-reserve);
    }
  }
});

test('approval is scoped to one site, applies local indices and charges both GPUs',()=>{
  const {site,plan}=fixture(),prior=structuredClone(plan);
  const assignment=request();
  assert.deepEqual(nanoAssignment({expertMoves:[move]},'another',profile),{});
  assert.doesNotMatch(JSON.stringify(assignment),/pci|index|bytes|lab|deviceId/);
  assert.equal(bindNanoSplits(plan,site,'linux',undefined),undefined);
  assert.deepEqual(plan,prior);
  const bindings=bindNanoSplits(plan,site,'linux',assignment,enabled);
  assert.equal(bindings.get(id(0)).move,[routed[13],256,2,pci(1)].join(','));
  assert.equal(bindings.get(id(0)).to,3);
  assert.deepEqual(bindings.get(id(1)),{index:3});
  for(const [i,delta] of [-width,width].entries()) {
    const old=prior.sites.linux.gpus[i],g=plan.sites.linux.gpus[i];
    assert.equal(g.estimatedVramBytes,old.estimatedVramBytes+delta+nanoIpcBytes);
    assert.equal(g.targetStateBytes,old.targetStateBytes);
    assert.deepEqual(g.segments,old.segments);
  }
  assert.equal(plan.sites.linux.estimatedVramBytes,prior.sites.linux.estimatedVramBytes+2*nanoIpcBytes);
  assert.deepEqual(plan.sites.windows,prior.sites.windows);
});

test('reject stale or unapproved Nano assignments before opening a helper',()=>{
  for(const edit of [
    (s,m)=>m.layer--,(s,m)=>m.to=m.from,(s,m)=>m.to='Vulkan2',(s,m)=>m.firstExpert=0,
    (s,m)=>m.firstExpert=511,(s,m)=>m.firstExpert=512,(s,m)=>m.pci=pci(1),
    (s,m,a)=>a.version=2,(s,m,a)=>a.moves.push({...m}),(s,m,a)=>a.modelSha256='0'.repeat(64),
    (s,m,a,p)=>p.layout='direct-v4',(s,m,a,p)=>p.profile='iq2',
    s=>s.natives.Vulkan1.nanoExpertSplit=false,s=>s.natives.Vulkan1.backend='sycl',
    s=>s.natives.Vulkan1.index=3,s=>s.natives.Vulkan1.pci=pci(0),
    s=>s.natives.Vulkan0.path='dot',s=>s.natives.Vulkan1.arch='gfx906',
    s=>s.natives.Vulkan1.experts='nvfp4',s=>s.natives.Vulkan0.pci='missing'
  ]) {
    const {site,plan}=fixture(),assignment=request();
    edit(site,assignment.moves[0],assignment,plan);
    assert.throws(()=>bindNanoSplits(plan,site,'linux',assignment,enabled),/Nano expert placement/);
  }
  const {plan,site}=fixture();
  assert.throws(()=>bindNanoSplits(plan,site,'linux',request(),{}),/Nano expert placement/);
});

test('both ready frames need matching native allocation evidence, with physical report attribution',async()=>{
  const {site,plan}=fixture();
  site.nanoSplits=bindNanoSplits(plan,site,'linux',request(),enabled);
  const ok='MOENET_GPU_EXPERT_MOVE BLOCK '+routed[13]+' FIRST 256 WEIGHTS '+width+' SCRATCH 300 HOST 44';
  const memory='MOENET_GPU_MEMORY WEIGHTS 1000 STATE 100 SCRATCH 200 HOST 10';
  const check=(i,...lines)=>{
    const proof=nanoAllocation(site.nanoSplits.get(id(i)));
    for(const line of [...lines,memory]) proof.observe(line);
    return proof.check(p=>p);
  };
  for(const lines of [[],[ok,ok],[ok.replace('FIRST 256','FIRST 224')],[ok.replace('BLOCK '+routed[13],'BLOCK 3')],
    [ok.replace(String(width),'1')],[ok.replace('SCRATCH 300','SCRATCH '+(nanoIpcBytes+1))]])
    await assert.rejects(check(0,...lines),/Nano expert placement/);
  await assert.rejects(check(1,ok),/Nano expert placement/);
  await assert.rejects(check(1,memory.replace('1000','1')),/Nano expert placement/);
  const late=nanoAllocation(site.nanoSplits.get(id(0)));
  late.observe(memory);
  late.observe(ok);
  await assert.rejects(late.check(p=>p),/Nano expert placement/);
  const workers=[{nanoMemory:await check(0,ok)},{nanoMemory:await check(1)}];
  const gpus=new Map();
  site.nanoBudgets=new Map([[2,1300+nanoMargin],[3,width+1600+nanoMargin]]);
  confirmNanoAllocations(site,site.workers,workers,{gpu:(key,m)=>gpus.set(key,m)});
  assert.deepEqual(gpus.get(2).moved,{to:3,layer:14,firstExpert:256,weightBytes:width,scratchBytes:300});
  assert.deepEqual(gpus.get(3),{weightBytes:1000+width,stateBytes:100,scratchBytes:500});
  site.nanoBudgets.set(3,width+1600+nanoMargin-1);
  assert.throws(()=>confirmNanoAllocations(site,site.workers,workers),/Nano expert placement/);
});

function chain() {
  const gpu=i=>({id:id(i),freeBytes:64*2**30,totalBytes:64*2**30,worker:workerSummary(worker(i)),nanoSplit:true});
  const machine=(name,start,n,count)=>({id:name,cards:Array.from({length:count},(_,i)=>gpu(i)),
    held:Array.from({length:n},(_,j)=>j+start),tail:true,rttMs:20,link:'internet',upMbps:1000,downMbps:1000});
  const coordinator=machine('coordinator',0,7,1),machines=[machine('lab',7,14,2),machine('third',21,7,1)];
  const cards=[coordinator,...machines].flatMap(m=>m.cards.map(d=>({site:m.id,id:d.id,us:Array(28).fill(1000)})));
  const splits=[{site:'lab',from:id(0),to:id(1),layer:14,deltaUs:Array.from({length:15},(_,i)=>i===7?-200:50)}];
  return {tokens:16384,outputCap:4096,profile,rows:16,depth:12,coordinator,machines,include:['lab','third'],
    expertPlan:{model:'nano',modelSha256:digest,cards,splits}};
}

test('a kernel path or architecture change needs opt-in, and revocation beats resident hysteresis',()=>{
  for(const different of [{path:'baseline'},{arch:'gfx906'}]) {
    const opts=chain();
    const [a,b]=opts.machines[0].cards;
    a.worker.expertPoolV1=b.worker.expertPoolV1=true;
    Object.assign(b.worker,different);
    assert.equal(chooseChain(opts).expertMoves,undefined);
    opts.expertPlan.inexact=true;
    const before=chooseChain(opts);
    assert.equal(before.expertMoves[0].inexact,true);
    for(const [i,d] of [opts.coordinator,...opts.machines].flatMap(m=>m.cards).entries())
      d.freeBytes-=before.devices[i].estimatedVramBytes;
    assert.equal(reviewChain(opts,before).reload,false);
    delete opts.expertPlan.inexact;
    assert.equal(reviewChain(opts,before).reload,true);
  }
});

test('multi-host planning keeps a remote split on one site and preserves every layer file',()=>{
  const opts=chain(),whole=chooseChain({...opts,expertPlan:undefined});
  const result=chooseChain(opts);
  assert.deepEqual(result.expertMoves,[move]);
  assert.deepEqual(result.expertCostMs,[7,6.8,7,7]);
  assert.deepEqual(result.layerCounts,[7,7,7,7]);
  assert.equal(result.fetch,0);
  assert.equal(result.linkMs,whole.linkMs);
  assert.equal(result.devices[1].estimatedVramBytes,whole.devices[1].estimatedVramBytes-width+nanoIpcBytes);
  assert.equal(result.devices[2].estimatedVramBytes,whole.devices[2].estimatedVramBytes+width+nanoIpcBytes);
  assert.equal(result.devices[3].estimatedVramBytes,whole.devices[3].estimatedVramBytes);
  opts.machines[0].cards[0].deviceId=id(1);
  assert.deepEqual(chooseChain(opts).expertMoves,[move]);
  opts.machines[0].cards[1].nanoSplit=false;
  assert.equal(chooseChain(opts).expertMoves,undefined);
  opts.machines[0].cards[1].nanoSplit=true;
  for(const [i,c] of opts.machines[0].cards.entries())
    c.freeBytes=whole.devices[i+1].estimatedVramBytes+(i?width:-width)+nanoIpcBytes+nanoMargin;
  assert.throws(()=>chooseChain({...opts,expertPlan:undefined}),/Insufficient GPU memory/);
  const tight=chooseChain({...opts,spare:true});
  assert.deepEqual(tight.expertMoves,[move]);
  assert.equal(tight.devices[1].spareBytes,nanoMargin);
  assert.equal(tight.devices[2].spareBytes,nanoMargin);
  opts.machines[0].cards[1].freeBytes--;
  assert.throws(()=>chooseChain(opts),/Insufficient GPU memory/);
});

test('a resident chain preserves a split and drops it on capability loss even at the same layer counts',()=>{
  const opts=chain(),before=chooseChain(opts);
  for(const [i,d] of [opts.coordinator,...opts.machines].flatMap(m=>m.cards).entries())
    d.freeBytes-=before.devices[i].estimatedVramBytes;
  assert.equal(reviewChain(opts,before).reload,false);
  opts.machines[0].cards[1].nanoSplit=false;
  const change=reviewChain(opts,before);
  assert.equal(change.reload,true);
  assert.deepEqual(change.from,change.to);
});
