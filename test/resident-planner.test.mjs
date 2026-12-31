import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {duplexPair} from 'node:stream';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {chooseGpuLayout} from '../tools/gpu-plan.mjs';
import {compileResidentPlan,loadResidentPricing,priceRoster} from '../tools/resident-planner.mjs';
import {residentStages,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {validateFlashAssignment} from '../tools/flash-auto.mjs';

const GiB=2**30,sha='a'.repeat(64),nano=gpuModel('mxfp4').sha256;
const rate=(site,i=0)=>({site,id:'Vulkan'+i,memoryGBps:500,computeTops:50});
const device=i=>({id:'Vulkan'+i,freeBytes:96*GiB,pci:'0000:0'+(i+1)+':00.0',worker:{backend:'hip',arch:'gfx1201'}});
const owner={id:'coordinator',manifestSha256:sha,devices:[{...device(0),worker:{backend:'cuda',arch:'sm_120'}}]};
const lab={id:'lab',manifestSha256:sha,devices:[device(0),device(1)]};
const link={site:'lab',from:'Vulkan0',to:'Vulkan1',latencyUs:20,bandwidthGBps:32,split:true};
const settings={cards:[rate('coordinator'),rate('lab'),rate('lab',1)],modelSha256:sha,links:[link]};

test('fixed Nano enrollment reports missing PCI information without exposing device addresses',()=>{
  const plan=compileResidentPlan('nano',{...settings,modelSha256:nano},[snapshot('nano',routed)]);
  const bindings=structuredClone(settings.cards),worker=structuredClone(lab),logs=[];
  bindings[1].pci=worker.devices[0].pci;
  const run=()=>priceRoster({plan,bindings},nano,[owner,worker],{single:'lab',log:s=>logs.push(s)});
  assert.ok(run());
  delete worker.devices[0].pci;
  assert.equal(run(),undefined);
  assert.match(logs[0],/PCI identity absent from probe/);
  worker.devices[0].pci='0000:ca:00.0';
  assert.equal(run(),undefined);
  assert.match(logs[1],/PCI identity changed/);
  assert.doesNotMatch(logs.join(' '),/0000:/);
});

// Each batch repeatedly selects five IDs on each half of a bank. Compare
// workloads with identical job counts but different reuse across rows.
function snapshot(model,blocks,reuse=true) {
  const rows=4,count=40;
  return {kind:'moenet-expert-stats-v1',model:'mistral-5-'+model+'-mxfp4',modelSha256:model==='nano'?nano:sha,
    runId:'b'.repeat(32),backend:'hip',device:0,arch:'gfx1201',path:'matrix',overlap:false,complete:true,
    droppedBatches:0,pairs:false,batches:[{phase:'verify',count,rows,rolledBackRows:0}],
    blocks:blocks.map(block=>{
      const bin=()=>Array(512).fill(0);
      const b={phase:'verify',block,rows,count,selections:count*rows*10,activationCounts:bin(),batchPresence:bin(),
        batchMinCounts:bin(),batchMaxCounts:bin(),rowMaxCounts:bin(),helperRows:0,helperSelections:0,helperBatches:0};
      const ids=new Set();
      for(let row=0;row<rows;row++) {
        const start=reuse?0:row*5;
        for(let i=start;i<start+5;i++) for(const id of [i,256+i]) {
          b.activationCounts[id]+=count;ids.add(id);
        }
        b.rowMaxCounts[260+start]+=count;
      }
      b.distinctExpertSum=ids.size*count;
      for(const i of ids) b.batchPresence[i]=count;
      b.batchMinCounts[Math.min(...ids)]=b.batchMaxCounts[Math.max(...ids)]=count;
      return b;
    })};
}
function flash(config=settings) {
  const reference=[];
  return {plan:compileResidentPlan('flash',config,[snapshot('flash',flashRouted)],reference),bindings:config.cards,reference};
}

test('the compiler distinguishes repeated expert weights, GPU throughput and directional transfer latency',()=>{
  const source=flash(),p=source.plan;
  assert.equal(p.splits.length,36);
  const price=(plan,n)=>residentStages(plan,[{site:'lab',...device(0)},{site:'lab',...device(1)}],'flash').split(0,1,1,n);
  assert.ok(price(p,256)>0); // serial, equal-speed HIP halves still pay for staging
  assert.ok(price(p,32)>0); // even an unused suffix incurs host staging
  const slower=compileResidentPlan('flash',{...settings,links:[{...link,latencyUs:1000}]},[snapshot('flash',flashRouted)]);
  assert.ok(Math.abs(price(slower,256)-price(p,256)-.98)<1e-8);
  assert.equal(price(slower,32),price(p,32));
  const unique=compileResidentPlan('flash',settings,[snapshot('flash',flashRouted,false)]);
  assert.ok(unique.cards[0].us[0]>3*p.cards[0].us[0]);
  const cards=structuredClone(settings.cards);
  cards[1].memoryGBps/=2;
  cards[2].computeTops=.1;
  const costly=compileResidentPlan('flash',{...settings,cards},[snapshot('flash',[3])]);
  assert.ok(costly.cards[1].us[0]>p.cards[1].us[0]);
  assert.ok(costly.cards[2].us[0]>costly.cards[1].us[0]);
  assert.ok(price(costly,256)>0);
  assert.equal(costly.splits.length,1);
  assert.equal(costly.cards[0].us[1],costly.cards[0].us[0]);
});

test('both HIP geometries account for exact host traffic on misses and dispatch only on hits',()=>{
  for(const [model,blocks,digest,bytes] of [['nano',routed,nano,95312],['flash',flashRouted,sha,190544]]) {
    const p=snapshot(model,blocks);
    // At 4 bytes/us a four-row batch costs one microsecond per byte/row.
    // The top 32 IDs never occur. Half of the bank receives five jobs/row.
    const compile=latencyUs=>compileResidentPlan(model,{...settings,modelSha256:digest,
      links:[{...link,bandwidthGBps:.004,latencyUs}]},[p]);
    const slow=compile(150),fast=compile(0);
    assert.deepEqual(slow.splits.map(s=>s.layer),blocks.map((_,i)=>i+1));
    for(const [i,split] of slow.splits.entries()) {
      assert.equal(split.deltaUs.length,15);
      assert.equal(split.deltaUs[0],bytes);
      assert.equal(split.deltaUs[0],fast.splits[i].deltaUs[0]);
      assert.equal(split.deltaUs[7]-fast.splits[i].deltaUs[7],150);
    }
  }
});

test('only legacy Flash assumes serial work when the owner overlap setting is unknown',()=>{
  // Five distinct experts per GPU. At 500 GB/s these batches are memory
  // bound. The recording's mixer setting says nothing about a live owner.
  for(const [model,digest,bytes] of [['flash',sha,11698176],['nano',nano,3342336]]) {
    const halfUs=5*bytes/500000;
    for(const overlap of [false,true]) {
      const pool=[],p={...snapshot(model,[3]),overlap};
      const plan=compileResidentPlan(model,{...settings,modelSha256:digest,
        links:[{...link,bandwidthGBps:1000000,latencyUs:0}]},[p],[],pool);
      const parallel=Math.round(halfUs)-Math.round(2*halfUs);
      assert.equal(pool[0][7],parallel);
      assert.equal(plan.splits[0].deltaUs[7],model==='flash'?0:parallel);
    }
  }
});

test('live roster prices helper-only pool copies without changing legacy HIP traffic or the plan schema',()=>{
  for(const [model,block,digest,latent] of [['nano',routed[0],nano,768],['flash',flashRouted[0],sha,1536]]) {
    const config={...settings,modelSha256:digest,links:[{...link,bandwidthGBps:.004}]};
    const poolSplits=[],plan=compileResidentPlan(model,config,[snapshot(model,[block])],[],poolSplits);
    const source={plan,bindings:config.cards,poolSplits};
    const hardware=structuredClone(lab);
    const [a,b]=hardware.devices.map(d=>Object.assign(d.worker,{path:'matrix',expertPoolV1:true,experts:'int8'}));
    const live=()=>priceRoster(source,digest,[owner,hardware]);
    assert.deepEqual(live().splits,plan.splits);
    for(const [backend,arch] of [['sycl','bmg'],['cuda','sm_120'],['hip','gfx906']]) {
      Object.assign(b,{backend,arch});
      const priced=live();
      assert.equal(priced.splits.length,1);
      assert.equal(priced.splits[0].deltaUs[0],4*(latent+10));
      const extraCompute=model==='flash'?117:0; // 5 extra serial expert reads at 500 GB/s
      assert.equal(plan.splits[0].deltaUs[7]-priced.splits[0].deltaUs[7],4*(5*(2+3*latent)-10)+extraCompute);
      assert.ok(!('poolSplits' in priced));
    }
    a.expertPoolV1=false;
    assert.deepEqual(live().splits,plan.splits);
  }
});

test('Nano prices only observed widths and local directed suffixes, including the final routed layer',()=>{
  const p=snapshot('nano',[routed[0],routed.at(-1)]);
  const config={...settings,modelSha256:nano};
  const compile=()=>compileResidentPlan('nano',config,[p]);
  assert.deepEqual(compile().splits.map(s=>s.layer),[1,28]);
  for(const key of ['batchPresence','batchMinCounts','batchMaxCounts','rowMaxCounts']) delete p.blocks[0][key];
  const plan=compile();
  assert.deepEqual(plan.splits.map(s=>s.layer),[28]);
  const remote=priceRoster({plan,bindings:config.cards},nano,[owner,lab],{single:'lab'});
  assert.equal(remote.splits[0].site,'remote');
  const {split}=residentStages(remote,remote.cards,'nano');
  assert.ok(split(1,2,28,256)<0);
  for(const args of [[1,2,1,256],[2,1,28,256],[0,2,28,256],[1,2,28,0],[1,2,28,33],[1,2,28,512]])
    assert.equal(split(...args),undefined);
  for(const alter of [
    p=>p.splits[0].layer=29,p=>p.splits[0].layer=0,p=>p.splits[0].deltaUs.pop(),
    p=>delete p.splits[0].deltaUs[4],p=>delete p.cards[0].us[1],p=>p.splits[0].deltaUs[7]=0.5,
    p=>p.splits[0].deltaUs[0]=-p.cards[1].us[27],p=>p.splits[0].deltaUs[0]=600000000,
    p=>p.splits[0].site='coordinator',p=>p.splits[0].file='private',p=>p.splits.push(p.splits[0])
  ]) {
    const bad=structuredClone(plan);alter(bad);
    assert.throws(()=>validateExpertPlan(bad,'nano',nano),/Invalid resident/);
  }
});

test('Nano admission reads profiles relative to the private settings and keeps all 28 banks resident',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'resident-nano-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const id='1'.repeat(16),config={modelSha256:nano,profiles:['local.json'],cards:[
    rate('coordinator'),{...rate(id),memoryGBps:125,arch:'gfx1201'}]};
  await writeFile(join(dir,'local.json'),JSON.stringify(snapshot('nano',routed)));
  await writeFile(join(dir,'settings.json'),JSON.stringify({nano:config}));
  const pricing=await loadResidentPricing(join(dir,'settings.json'));
  const sites=[owner,{id,devices:[device(0)]}];
  const expertPlan=priceRoster(pricing.nano,nano,sites,{single:id});
  const input={profile:'mxfp4',tokens:16384,rows:16,layers:{localCards:1},devices:sites.map(s=>s.devices[0])};
  const plan=chooseGpuLayout({...input,expertPlan});
  assert.ok(plan.layerCounts[0]>chooseGpuLayout(input).layerCounts[0]);
  assert.equal(plan.layerCounts[0]+plan.layerCounts[1],28);
  assert.equal(plan.policy,'resident-experts');
  assert.deepEqual(chooseGpuLayout({...input,expertPlan}),plan);
  assert.doesNotMatch(JSON.stringify(expertPlan),/local.json|activation|runId|computeTops|memoryGBps/);
  sites[1].devices[0].worker.arch='gfx906';
  assert.equal(priceRoster(pricing.nano,nano,sites,{single:id}),undefined);
  assert.throws(()=>priceRoster(pricing.nano,sha,sites),/digest/);
  assert.deepEqual(await loadResidentPricing(),{});
});

test('oversize live timings fall back for the entire roster without changing the saved costs',()=>{
  const source=flash(),sites=structuredClone([owner,lab]),messages=[];
  const saved=structuredClone(source.plan);
  sites[1].devices[0].layerMs=600001;
  assert.equal(priceRoster(source,sha,sites,{rows:4,log:x=>messages.push(x)}),undefined);
  assert.match(messages[0],/standard automatic placement/);
  assert.deepEqual(source.plan,saved);
});

test('measured residual and evidence boundaries are conservative',()=>{
  const source=flash(),sites=structuredClone([owner,lab]);
  sites[1].devices[0].layerMs=2;
  assert.equal(priceRoster(source,sha,sites,{rows:8}).cards[1].us[0],source.plan.cards[1].us[0]);
  const result=priceRoster(source,sha,sites,{rows:4});
  assert.equal(result.cards[1].us[0],2000);
  assert.equal(result.cards[0].us[0],source.plan.cards[0].us[0]);
  assert.equal(priceRoster(source,sha,[owner,{id:'other',devices:[device(0)]}]),undefined);
  for(const alter of [
    p=>p.cards.push(p.cards[0]),p=>p.splits.push(p.splits[0]),p=>p.cards[0].us[0]=-1,
    p=>p.splits[0].deltaUs[0]=-1e8,p=>p.links[0].from='wrong',p=>p.cards[0].device='other',
    p=>p.modelSha256=nano,p=>p.profiles=['hidden']
  ]) {
    const bad=structuredClone(result);alter(bad);
    assert.throws(()=>validateExpertPlan(bad,'flash',sha),/Invalid resident/);
  }
  const p=snapshot('flash',[3]);
  assert.throws(()=>compileResidentPlan('flash',{...settings,minBatches:41},[p]),/enough samples/);
  assert.throws(()=>compileResidentPlan('flash',{...settings,links:[{...link,bandwidthGBps:0}]},[p]),/link/);
  assert.throws(()=>compileResidentPlan('flash',{...settings,cards:[rate('lab'),rate('lab')]},[p]),/duplicate/);
});

// Real discovery and worker validation with in-memory message queues.
// The only stand-ins are transport, hardware probes and the local files.
for(const mode of ['priced','old','baseline']) test('Flash admission and independent replay, '+mode,{timeout:15000},async t=>{
  const [a,b]=duplexPair();
  t.after(()=>{a.destroy();b.destroy();});
  const messages=[],queues=new Map([[a,[]],[b,[]]]),waiters=new Map();
  const get=async socket=>{
    if(queues.get(socket).length) return queues.get(socket).shift();
    return new Promise(resolve=>waiters.set(socket,resolve));
  };
  const put=async (socket,m)=>{
    const other=socket===a?b:a;
    const data=JSON.parse(JSON.stringify(m));
    if(mode==='old'&&data.inventory) delete data.prices;
    messages.push(data);
    const ready=waiters.get(other);
    if(ready) {waiters.delete(other);ready(data);}
    else queues.get(other).push(data);
  };
  const io={put,get,beat:Buffer.alloc(16),log(){}};
  // A genuinely faster helper still earns a split with serial HIP execution.
  const configRates=structuredClone(settings);
  configRates.cards[2].memoryGBps*=2;
  const server=flashDiscovery({...io,busy:()=>false,pricing:mode==='baseline'?undefined:flash(configRates)});
  const config={site:'lab',coordinator:false,manifestSha256:sha,modelDir:'unused'};
  const worker=receiveFlashAssignment({...io,config,id:'worker',socket:b,read:b,inventory:lab,
    probe:async()=>({snapshot:lab}),state:tmpdir()});
  const offered=server.offer(a,a,await get(a));
  const result=await server.assign({context:32768,epoch:1}, {},owner,{});
  const route=await worker;
  await offered;
  assert.equal(validateFlashAssignment(config,lab,route).session.fingerprint,result.session.fingerprint);
  assert.equal(messages.filter(m=>m.op==='pricePing').length,mode==='priced'?3:0);
  if(mode!=='priced') return assert.equal(route.snapshot.expertPlan,undefined);
  assert.ok(route.options.links.lab.rttMs>=0);
  assert.ok(JSON.stringify(route).length<65536);
  assert.doesNotMatch(JSON.stringify(route),/runId|activationCounts|memoryGBps|profiles/);
  assert.ok(result.session.ranges.some(group=>group.length===2));
  route.snapshot.expertPlan.cards[0].path='private';
  assert.throws(()=>validateFlashAssignment(config,lab,route),/Invalid resident/);
});
