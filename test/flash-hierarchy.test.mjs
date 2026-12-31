import test from 'node:test';
import assert from 'node:assert/strict';
import {tmpdir} from 'node:os';
import {duplexPair} from 'node:stream';
import {reader} from '../runtime/wan/transport.mjs';
import {flashDesk} from '../runtime/wan/flash-enrolled.mjs';
import {registrationFrames} from '../runtime/wan/flash-assignment.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {flashRouted,flashMaxOffers,flashMaxRemote} from '../runtime/wan/flash-model.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {planFlash,planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
const manifestSha256='ea'.repeat(32),GiB=2**30;
const hosts=(counts,budget=18)=>[1,...counts].map((n,i)=>({id:'s'+i,manifestSha256,
  devices:Array.from({length:n},(_,j)=>({id:'Vulkan'+j,freeBytes:GiB*(i?budget:26),
    pci:'0000:'+(j+1).toString(16).padStart(2,'0')+':00.0',
    worker:i?{backend:'hip',arch:'gfx1201',expertIpc:true}:{backend:'cuda',arch:'sm_120',expertIpc:false},
    flashLayerMs:{8:i?1.1:0.6}}))}));
const make=(sites,opts={})=>assembleFlash({manifestSha256,epoch:1,rows:8,pipeline:12,context:1048576,
  relay:true,include:sites.slice(1).map(s=>s.id),...opts},sites);

function replay(sites,route) {
  const {session,plan}=flashRoute(route.snapshot,route.options);
  assert.equal(session.context,1048576);
  assert.equal(session.mtpDepth,3);
  assert.deepEqual(plan.devices.flatMap(d=>d.blocks),Array.from({length:47},(_,k)=>k+3));
  assert.ok(plan.devices.every(d=>d.spareBytes>=0&&d.firstLayer<=d.lastLayer));
  assert.deepEqual(session.sites.map(s=>s.id),sites.map(s=>s.id));
  const probe=sites.at(-1);
  const again=validateFlashAssignment({site:probe.id,coordinator:false,maxContext:1048576,manifestSha256},
    probe,JSON.parse(JSON.stringify({...route,fingerprint:session.fingerprint})));
  assert.deepEqual(again.session,session);
  return plan;
}

for(const counts of [[6,6,6],[5,5,4,4],[4,4,4,3,3],Array(10).fill(2)])
test('Flash 1M MTP admission and worker replay with '+(counts.length+1)+' sites',()=>{
  const sites=hosts(counts);
  const links=Object.fromEntries(sites.slice(1).map((s,i)=>[s.id,{rttMs:20+i,upMbps:200,downMbps:500}]));
  const plan=replay(sites,make(sites,{links}));
  assert.ok(plan.devices.length>13);
  assert.equal(plan.expertMoves.length,0);
  assert.ok(plan.networkEstimate.roundMs>0&&plan.networkEstimate.batchMs>0);
  assert.equal(plan.networkEstimate.hops.length,counts.length-1);
});

test('Flash shortlists more than 32 offered GPUs without dropping a required site',()=>{
  const sites=hosts([8,8,8,8,8],11);
  const plan=replay(sites,make(sites));
  assert.equal(plan.layerCounts.length,flashRouted.length);
  assert.equal(plan.omitted.length,40-flashMaxRemote);
  assert.equal(new Set(plan.devices.concat(plan.omitted).map(d=>d.id)).size,41);
  const full=hosts(Array(flashMaxRemote).fill(1),11);
  assert.equal(replay(full,make(full)).devices.length,flashRouted.length);
  assert.throws(()=>make(hosts(Array(flashMaxRemote+1).fill(1))),/worker sites/);
  const offers=hosts([32,32,32,32],11);
  assert.equal(replay(offers,make(offers)).omitted.length,flashMaxOffers-flashMaxRemote);
  assert.throws(()=>make(hosts([32,32,32,33])),/remote GPUs/);
});

test('Flash suffix pricing can choose disjoint endpoints beyond an integer mask',()=>{
  const sites=hosts([35],11);
  const cards=sites.flatMap(s=>s.devices.map(d=>({site:s.id,id:d.id,us:Array(36).fill(1000)})));
  const splits=[{site:'s1',from:'Vulkan32',to:'Vulkan34',layer:34,deltaUs:Array(15).fill(-10)}];
  const expertPlan={model:'flash',modelSha256:manifestSha256,cards,splits};
  const plan=replay(sites,make(sites,{expertPlan}));
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to,m.experts]),[['s1/Vulkan32','s1/Vulkan34',32]]);
});

for(const extended of [false,true]) test('four enrolled Flash workers check a large assignment, extended window '+extended,{timeout:20000},async t=>{
  const sites=hosts([32,32,32,32],11);
  for(const {devices} of sites) for(const d of devices) d.totalBytes=d.vramLimitBytes=d.freeBytes;
  const cards=sites.flatMap(s=>s.devices.map(d=>({site:s.id,id:d.id,us:Array(36).fill(1000000)})));
  const expertPlan={model:'flash',modelSha256:manifestSha256,cards,links:[],splits:[]};
  assert.ok(Buffer.byteLength(JSON.stringify(expertPlan))<48000);
  // Use the real enrollment handlers and frames with in-process streams,
  // synthetic hardware, and a stand-in for credential verification.
  const beat=Buffer.from('HB01............'),verified=new Set();
  const {put,get,flashWorker,flashServer}=registrationFrames(beat),service=flashServer();
  const discovery=flashDiscovery({offerWindow:()=>({v:1,rows:1024}),pipelineLimit:async()=>128,put:service.put,get,beat,log(){},busy:()=>false,pricing:{plan:expertPlan,bindings:cards}});
  const desk=flashDesk({put,get,beat,offer:service.offer(discovery.offer),prove(_,id){verified.add(id);}});
  const offers=[],assignments=[],ready=[];
  for(const inventory of sites.slice(1)) {
    const [a,b]=duplexPair(),link={socket:b,read:reader(b)},id=inventory.id;
    t.after(()=>{a.destroy();b.destroy();});
    const started=Promise.withResolvers();
    const config={site:id,coordinator:false,maxContext:1048576,manifestSha256};
    const task=receiveFlashAssignment({offerWindow:()=>({v:1,rows:id===sites[2].id?384:1024}),config,id,...link,...flashWorker(link),inventory,state:tmpdir(),
      probe:async()=>({snapshot:inventory}),beat,log:()=>started.resolve()});
    assignments.push(task);
    offers.push(desk.worker(a,reader(a)));
    ready.push(started.promise);
  }
  const trial={context:1048576,epoch:1,pipeline:extended?'auto':12,include:sites.slice(1).map(s=>s.id)};
  const run=Promise.all(ready).then(()=>discovery.assign(trial,extended?{decoderBin:'fixture'}:{},sites[0],{}));
  const [{route,session},approved]=await Promise.all([run,Promise.all(assignments),Promise.all(offers)]);
  assert.equal(verified.size,4);
  assert.equal(session.prefill,extended?1:undefined);
  if(extended) assert.equal(session.pipeline*session.rows,384);
  else assert.equal(session.pipeline,12);
  assert.ok(Buffer.byteLength(JSON.stringify(route))>65536);
  assert.ok(approved.every(r=>r.fingerprint===session.fingerprint));
  assert.equal(approved.length,4);
});

test('an idle site with no queue memory stays enrolled without blocking automatic Flash',async t=>{
  const [home,ready,low]=hosts([8,1],48),messages=new Map(),sockets=new Map();
  const discovery=flashDiscovery({beat:Buffer.alloc(16),log(){},busy:()=>false,
    put:async(socket,msg)=>messages.set(socket,msg),
    get:async socket=>{
      const msg=messages.get(socket),inventory=sockets.get(socket);
      if(msg.op==='refresh') return {inventory,prefill:{v:1,rows:inventory===low?0:1024}};
      assert.equal(inventory,ready);
      assert.equal(msg.op,'assign');
      return {accepted:msg.fingerprint};
    }});
  const offers=[ready,low].map(inventory=>{
    const [a,b]=duplexPair();
    t.after(()=>{a.destroy();b.destroy();});
    sockets.set(a,inventory);
    return discovery.offer(a,a,{id:inventory.id,inventory});
  });
  const trial={context:32768,epoch:1,links:{[low.id]:{rttMs:42}}};
  await assert.rejects(discovery.assign({...trial,include:[ready.id,low.id]},{},home,{}),/required Flash site/);
  const {session}=await discovery.assign(trial,{},home,{});
  assert.deepEqual(session.sites.map(s=>s.id),[home.id,ready.id]);
  assert.equal(session.pipeline,16);
  assert.equal(session.prefill,undefined);
  assert.equal(discovery.has(low.id),true);
  discovery.drop(low.id);
  await Promise.all(offers);
});

test('Flash large capacity rescue rechecks actual same-host budgets',()=>{
  const sites=hosts([18]);
  for(const d of sites[1].devices.slice(0,3)) d.vramLimitBytes=13*GiB;
  const {snapshot,options}=make(sites);
  assert.equal(planFlash(snapshot,options).fits,false);
  const p=planFlashDistributed(snapshot,options);
  assert.ok(p.fits&&p.expertMoves.length>=2);
  assert.ok(p.devices.every(d=>d.estimatedVramBytes+(d.ipcBytes?GiB/2:0)<=d.budgetBytes));
  assert.equal(new Set(p.expertMoves.flatMap(m=>[m.from,m.to])).size,2*p.expertMoves.length);
});

test('Flash sizing with more than twelve GPUs returns a valid order-preserving witness',()=>{
  const devices=hosts([16],11).flatMap(s=>s.devices).map((d,i)=>({...d,id:'Vulkan'+i}));
  const p=planFlash({devices,context:1048576});
  assert.equal(p.fits,false);
  const {preservesOrder,deviceIndices,addedIndex,freeBytes}=p.extraCard;
  assert.equal(preservesOrder,true);
  const original=deviceIndices.filter(i=>i!==addedIndex);
  assert.deepEqual(original,original.toSorted((a,b)=>a-b));
  const proof=deviceIndices.map(i=>i===addedIndex?{id:'Vulkan'+addedIndex,freeBytes}:devices[i]);
  assert.equal(planFlash({devices:proof,context:1048576}).fits,true);
});
