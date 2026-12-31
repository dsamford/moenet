// A route with several split blocks and several helpers. Made-up machines, no card.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {duplexPair} from 'node:stream';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {expertMatrixBytes,flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashAllocations,flashMemory,flashRoute,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';
import {expertRouteRevision,expertSetDigest,parseExpertList,validateExpertPools} from '../runtime/wan/flash-pools.mjs';
import {assembleFlash,sanitizeFlashProbe,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';

const GiB=2**30,sha='a'.repeat(64),one=2*expertMatrixBytes;
const card=(i,backend,arch,free,bus)=>({id:'Vulkan'+i,pci:'0000:0'+bus+':00.0',freeBytes:Math.floor(free*GiB),totalBytes:Math.floor(free*GiB),
  worker:{backend,arch,expertIpc:true,experts:'int8',path:'matrix',expertPoolV1:true}});
// Card 0 has no room for five whole layers.
const probes=(arc=31,first=31.45)=>[{id:'windows',devices:[{...card(0,'cuda','sm_120',31,1),worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]},
  {id:'lab',devices:[0,1,2,3,4,5].map(i=>card(i,'hip','gfx1201',i?40:first,i+1)).concat(card(6,'sycl','intel_gpu_bmg_g31',arc,7),card(7,'cuda','sm_89',23,8))}];
const layers=[['windows/Vulkan0',2],['lab/Vulkan0',5],['lab/Vulkan1',4],['lab/Vulkan2',5],['lab/Vulkan3',5],['lab/Vulkan4',5],['lab/Vulkan5',4],['lab/Vulkan6',3],['lab/Vulkan7',3]];
const pciOf={0:'0000:01:00.0',1:'0000:02:00.0',2:'0000:03:00.0',6:'0000:07:00.0'},kind={0:'hip',1:'hip',2:'hip',6:'sycl'};
const pick=(n,from,step=1)=>Array.from({length:n},(_,i)=>from+i*step);
const entry=(from,to,layer,ids)=>({m:{site:'lab',from:'lab/Vulkan'+from,to:'lab/Vulkan'+to,layer,experts:ids.length,
  set:expertSetDigest(flashRouted[layer-1],kind[to]+'/'+pciOf[to],ids)},line:flashRouted[layer-1]+' '+kind[to]+'/'+pciOf[to]+' '+ids.join(',')});
// Two blocks of one owner. The second one lies on two helpers, one of them an Arc card that
// also serves another owner.
const all=[entry(0,6,3,pick(20,0,3)),entry(0,6,7,pick(30,1,2)),entry(0,2,7,pick(8,100)),entry(1,6,11,pick(16,200))];
const pools=(entries=all,more={})=>({version:1,modelSha256:sha,layers,moves:entries.map(e=>e.m),inexact:true,...more});
const trial=(expertPools=pools(),more={})=>({context:32768,epoch:1,manifestSha256:sha,relay:true,expertPools,...more});
const route=(p,...free)=>{const {snapshot,options}=assembleFlash(trial(p),probes(...free));return {snapshot,options,...flashRoute(snapshot,options)};};
const workers=(change={})=>probes()[1].devices.map((d,i)=>({id:d.id,index:i,slots:String(i),path:'matrix',pci:d.pci,...d.worker,...change[i]}));

test('a route with expert pools counts all memory per physical card and binds every entry',()=>{
  const {plan,session}=route(),d=i=>plan.devices.find(d=>d.id==='lab/Vulkan'+i),few=pools([entry(3,2,20,[1])]),plain=route(few,31,40).plan;
  const was=i=>plain.devices.find(d=>d.id==='lab/Vulkan'+i),ipc=16*2**20;
  assert.throws(()=>route(few),/Vulkan0 lacks/);
  assert.deepEqual(plan.layerCounts,layers.map(l=>l[1]));
  assert.deepEqual(plan.expertMoves,[]);
  assert.equal(d(0).weightBytes,was(0).weightBytes-58*one);
  assert.equal(d(0).estimatedVramBytes,was(0).estimatedVramBytes-58*one+2*ipc);
  assert.equal(d(6).weightBytes,was(6).weightBytes+66*one);
  // Two owners, so two sets of buffers.
  assert.equal(d(6).ipcBytes,2*ipc);
  assert.equal(d(5).ipcBytes,undefined);
  assert.deepEqual(session.expertPools.moves.map(m=>m.bytes),[20,30,8,16].map(n=>n*one));
  const other=all.map((e,i)=>i?e:{m:{...e.m,set:'b'.repeat(64)}});
  assert.notEqual(route(pools(other)).session.fingerprint,session.fingerprint);
  // Another kind of card needs the explicit yes, whoever made it. The same kind doesn't.
  assert.throws(()=>route(pools(all,{inexact:false})),/bit-identical/);
  assert.equal(route(pools([all[2]],{inexact:undefined}),31,40).session.expertPools.inexact,false);
  // The Arc card has room for its own layers, but not for the experts as well.
  assert.throws(()=>route(pools(),(was(6).estimatedVramBytes+600*2**20)/GiB),/Vulkan6 lacks/);
});

test('an incomplete or impossible pool plan is refused',()=>{
  const e=all[0].m,bad=(m,why)=>assert.throws(()=>validateExpertPools(pools([{m:{...e,...m}}]),sha),why);
  bad({to:e.from},/leaves its machine/);
  bad({to:'windows/Vulkan0'},/leaves its machine/);
  bad({site:'windows'},/leaves its machine/);
  bad({layer:8},/does not own/);
  bad({experts:0},/incomplete/);
  bad({experts:512},/incomplete/);
  bad({set:'suffix'},/incomplete/);
  bad({ids:[1]},/incomplete/);
  assert.throws(()=>validateExpertPools(pools([all[0],all[0]]),sha),/twice/);
  assert.throws(()=>validateExpertPools(pools([{m:{...all[1].m,experts:300}},{m:{...all[2].m,experts:212}}]),sha),/keeps no expert/);
  assert.throws(()=>validateExpertPools(pools(),'b'.repeat(64)),/another model/);
  assert.throws(()=>validateExpertPools({...pools(),layers:layers.slice(1)},sha),/one owner/);
  assert.throws(()=>validateExpertPools({...pools(),version:2},sha),/unknown format/);
  const swapped=[layers[0],layers[2],layers[1],...layers.slice(3)];
  assert.throws(()=>route(pools([entry(3,2,20,[1])],{layers:swapped})),/route order/);
});

test('a worker site rebuilds the same pool route and refuses a changed one',()=>{
  const {snapshot,options,session}=route(),config={coordinator:false,site:'lab'};
  const local=sanitizeFlashProbe({...probes()[1],manifestSha256:sha}),sent=JSON.parse(JSON.stringify({snapshot,options,fingerprint:session.fingerprint}));
  assert.equal(validateFlashAssignment(config,local,sent).session.fingerprint,session.fingerprint);
  const changed=structuredClone(sent);
  changed.snapshot.expertPools.moves[0].experts--;
  assert.throws(()=>validateFlashAssignment(config,local,changed),/fingerprint/);
  const extra=structuredClone(sent);
  extra.snapshot.expertPools.path='/x';
  assert.throws(()=>validateFlashAssignment(config,local,extra),/unknown format/);
});

test('the launcher admits exactly the approved pools, per owner, and needs the list',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-pools-')),keep=['MOENET_EXPERT_PLACEMENT','MOENET_EXPERT_OVERLAP'].map(k=>[k,process.env[k]]);
  t.after(async()=>{
    for(const [k,v] of keep) if(v===undefined) delete process.env[k];else process.env[k]=v;
    await rm(dir,{recursive:true,force:true});
  });
  const {plan,session}=route(),cards=plan.devices.filter(d=>d.site==='lab'),mine=workers(),revision=expertRouteRevision(plan,session,'lab',mine);
  const file=join(dir,'a.list'),text=(lines=all.map(e=>e.line),r=revision)=>['model '+sha,'route '+r,...lines].join('\n')+'\n';
  const launch=async(content,i=0,w=mine)=>{
    await writeFile(file,content);
    process.env.MOENET_EXPERT_PLACEMENT=file;
    return flashStageSpec(plan,session,cards[i],w,flashPins,'local');
  };
  delete process.env.MOENET_EXPERT_PLACEMENT;
  assert.throws(()=>flashStageSpec(plan,session,cards[0],mine,flashPins,'local'),/Name them/);
  assert.equal(flashStageSpec(plan,session,cards[3],mine,flashPins,'local').placed,undefined);
  process.env.MOENET_EXPERT_OVERLAP='1';
  const owner=await launch(text());
  assert.equal(owner.env.MNB_HIP_EXPERT_MOVE,undefined);
  assert.equal(owner.env.MOENET_EXPERT_OVERLAP,'1');
  const words=owner.env.MOENET_EXPERT_ADMISSION.split(' ');
  assert.deepEqual(words.slice(0,4),['moenet-expert-admission-v2',sha,revision,'hip/0000:01:00.0']);
  assert.equal(words.length,4+3*4);
  assert.deepEqual((await launch(text(),1)).placed.moves.map(m=>[m.block,m.to,m.experts]),[[flashRouted[10],'lab/Vulkan6',16]]);
  // The Arc card has layers of its own and runs without the switch that only owners know.
  const helper=await launch(text(),6);
  assert.deepEqual([helper.placed,helper.env.MOENET_EXPERT_PLACEMENT,helper.env.MOENET_EXPERT_OVERLAP],[undefined,undefined,undefined]);
  // The order of the lines doesn't matter, everything else does.
  assert.equal((await launch(text(all.map(e=>e.line).reverse()))).placed.moves.length,3);
  const lines=all.map(e=>e.line);
  for(const [content,why,w] of [[text(lines.slice(1)),/block/],[text([...lines,'4 hip/0000:03:00.0 1']),/does not split/],
    [text(lines.map((l,i)=>i?l:l.replace(' 0,3,',' 1,3,'))),/other experts/],[text(lines.map((l,i)=>i?l:l.replace('0,3,','3,'))),/keeps 20 experts/],
    [text(lines.map((l,i)=>i?l:l.replace('0000:07','0000:03').replace('sycl','hip'))),/belongs on/],[text(lines,'c'.repeat(64)),/another route/],
    [text(),/cannot leave experts/,workers({0:{expertPoolV1:undefined}})],[text(),/cannot hold experts/,workers({6:{expertPoolV1:undefined}})]])
    await assert.rejects(()=>launch(content,0,w),why);

  // What the worker reports: a line per entry, one per helper with the sum of its experts.
  const {placed}=owner,line='MOENET_GPU_MEMORY WEIGHTS 500 STATE 400 SCRATCH 100 HOST 10';
  const said=placed.moves.map(m=>'MOENET_EXPERT_PLACED BLOCK '+m.block+' TO '+m.backend+' '+m.pci+' EXPERTS '+m.experts);
  const memory=(where,n,extra=0)=>'MOENET_EXPERT_HELPER_MEMORY '+where+' PAYLOAD '+n*one+' WEIGHTS '+(n*one+extra)+' SCRATCH 300 HOST 400';
  const arc=memory('sycl 0000:07:00.0',50,4096),hip=memory('hip 0000:03:00.0',8);
  const good=flashMemory([...said,arc,hip,line],400n,undefined,placed);
  assert.deepEqual(good.peers.map(p=>[p.device,p.weights]),[['lab/Vulkan6',50*one+4096],['lab/Vulkan2',8*one]]);
  for(const wrong of [[...said,arc,line],[...said,hip,hip,line],[...said.slice(1),said[1],arc,hip,line],[...said,memory('sycl 0000:07:00.0',49),hip,line],[arc,hip,line],[line]])
    assert.throws(()=>flashMemory(wrong,400n,undefined,placed),/other experts/);
  // Both owners' experts count against the one Arc card.
  const second=flashMemory(['MOENET_EXPERT_PLACED BLOCK '+flashRouted[10]+' TO sycl 0000:07:00.0 EXPERTS 16',memory('sycl 0000:07:00.0',16),line],400n,undefined,(await launch(text(),1)).placed);
  const own=flashMemory([line],400n),used=[cards[0],cards[1],cards[6]],stages=[good,second,own].map((m,i)=>({id:used[i].id,memory:m}));
  const budgets=new Map(used.map(d=>[d.id,d.budgetBytes])),sum=flashAllocations(used,stages,budgets)[2];
  assert.equal(sum.allocated,1000+66*one+4096+600);
  budgets.set(used[2].id,sum.allocated+sum.reserve-1);
  assert.throws(()=>flashAllocations(used,stages,budgets),/exceed/);
  assert.equal(parseExpertList(text()).lines.length,4);
});

// Real discovery and worker validation. Only transport, probes and files are stand-ins.
for(const old of [false,true]) test('discovery '+(old?'refuses a site that does not know expert pools':'sends a pool route that the site rebuilds'),{timeout:15000},async t=>{
  const [a,b]=duplexPair(),queues=new Map([[a,[]],[b,[]]]),waiting=new Map(),sent=[];
  t.after(()=>{a.destroy();b.destroy();});
  const get=socket=>{
    const m=queues.get(socket).shift();
    return m?Promise.resolve(m):new Promise(resolve=>waiting.set(socket,resolve));
  };
  const put=async(socket,m)=>{
    const to=socket===a?b:a,data=JSON.parse(JSON.stringify(m)),ready=waiting.get(to);
    if(old&&data.inventory) delete data.expertLists;
    sent.push(data);
    if(ready) {waiting.delete(to);ready(data);} else queues.get(to).push(data);
  };
  const io={put,get,beat:Buffer.alloc(16),log(){}},[windows,lab]=probes().map(p=>({...p,manifestSha256:sha}));
  const server=flashDiscovery({...io,busy:()=>false}),config={site:'lab',coordinator:false,manifestSha256:sha,modelDir:'unused'};
  const worker=receiveFlashAssignment({...io,config,id:'worker',socket:b,read:b,inventory:sanitizeFlashProbe(lab),probe:async()=>({snapshot:lab}),state:tmpdir()});
  worker.catch(()=>{});
  const offered=server.offer(a,a,await get(a));
  offered.catch(()=>{});
  const asked=server.assign({context:32768,epoch:1,expertPools:pools()},{},windows,{});
  if(old) {
    await assert.rejects(asked,/too old for expert pools/);
    assert.equal(sent.some(m=>m.op==='assign'),false);
    return;
  }
  const {session}=await asked,got=await worker;
  await offered;
  assert.equal(validateFlashAssignment(config,sanitizeFlashProbe(lab),got).session.fingerprint,session.fingerprint);
  assert.deepEqual(got.snapshot.expertPools,pools());
});
