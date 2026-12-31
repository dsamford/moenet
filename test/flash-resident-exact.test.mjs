import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {tmpdir} from 'node:os';
import {compileExact} from '../tools/resident-exact.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {flashId,flashGeometry,flashRouted} from '../runtime/wan/flash-model.mjs';
import {planFlash} from '../runtime/wan/flash-placement.mjs';
import {rankGpuSubsets} from '../runtime/wan/elastic-placement.mjs';
import {estimatePipeline} from '../runtime/wan/site-cost.mjs';
import {flashPins,expertMatrixBytes} from '../runtime/wan/flash-expert-pins.mjs';
import {flashAllocations,flashMemory,flashRoute,confineStage,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';
import {flashSession} from '../runtime/wan/flash-chain.mjs';
import {expertRanges,runFlashExperts} from '../runtime/wan/flash-experts.mjs';

const GiB=2**30,ipc=16*2**20,manifestSha256='9'.repeat(64);
const trial={context:32768,epoch:10,manifestSha256,relay:true,pipeline:12,links:{lab:{rttMs:32,upMbps:5000,downMbps:5000}}};
const config={site:'lab',coordinator:false,manifestSha256};
const move=(i,j,layer,ids)=>({site:'lab',from:'Vulkan'+i,to:'Vulkan'+j,layer,ids});
const fixed=[move(0,1,12,[1,5]),move(0,2,12,[2,4]),move(0,1,16,[0,9]),move(1,2,23,[0,6])];
const logical=i=>'lab/Vulkan'+i;

const mixed=[['cuda','sm_89'],['hip','gfx1201'],['sycl','intel_gpu_bmg_g21']];
function setup(assignments=fixed,makers=mixed,index=()=>0) {
  const devices=makers.map(([backend,arch],i)=>({
    id:'Vulkan'+i,pci:'0000:0'+(i+1)+':00.0',freeBytes:128*GiB,
    worker:{backend,arch,expertIpc:true,expertPoolV1:true,path:'matrix',experts:'int8'}
  }));
  const workers=devices.map(({worker,id,pci})=>({...worker,id,pci,index:index(id),slots:String(index(id)),expertAdmissionV2:true}));
  const sites=[{id:'win',manifestSha256,devices:[{id:'Vulkan0',pci:'0000:01:00.0',freeBytes:128*GiB,
    worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]},{id:'lab',manifestSha256,devices}];
  const cards=sites.flatMap(s=>s.devices.map(d=>({site:s.id,id:d.id,us:Array(36).fill(1000)})));
  const layers=[...new Set((assignments.length?assignments:fixed).map(m=>m.layer))];
  const settings={modelSha256:manifestSha256,exact:{maxHelpers:2,layers,fixed:assignments},
    cards:cards.map(({site,id})=>({site,id,memoryGBps:500,computeTops:80})),
    links:[[0,1],[0,2],[1,2]].map(([a,b])=>({site:'lab',from:'Vulkan'+a,to:'Vulkan'+b,
      latencyUs:10,bandwidthGBps:32,split:true}))};
  // Every row selects 0..9. The two helpers hold interleaved selections.
  const bin=()=>Array(512).fill(0),batch={phase:'verify',count:40,rows:4};
  const profile={kind:'moenet-expert-stats-v1',model:flashId,modelSha256:manifestSha256,runId:'a'.repeat(32),
    backend:'hip',device:0,arch:'gfx1201',path:'matrix',overlap:false,complete:true,droppedBatches:0,pairs:false,
    batches:[{...batch,rolledBackRows:0}],blocks:layers.map(layer=>{
      const rowMaxCounts=bin(),batchMaxCounts=bin(),batchMinCounts=bin();
      batchMinCounts[0]=batchMaxCounts[9]=40;
      rowMaxCounts[9]=160;
      return {...batch,block:flashRouted[layer-1],selections:1600,distinctExpertSum:400,
        activationCounts:bin().fill(160,0,10),batchPresence:bin().fill(40,0,10),
        rowMaxCounts,batchMinCounts,batchMaxCounts,helperRows:0,helperSelections:0,helperBatches:0};
    })};
  const exact=compileExact('flash',settings,[profile]);
  const expertPlan={inexact:true,model:'flash',modelSha256:manifestSha256,cards,splits:[],links:[],exact};
  const route=assembleFlash({...trial,expertPlan},sites);
  return {sites,workers,expertPlan,route};
}

test('pipelining separates GPU service demand from the serial and loop times',()=>{
  const chain=[{id:'lab',rttMs:0}],cost=[2,3,4];
  const estimate=depth=>estimatePipeline(chain,cost,{rows:8,tile:5,depth,wireSize:()=>0,cardMs:1,
    expertPrefillMs:[10,15,13],expertServiceMs:[7,14,20]});
  assert.equal(estimate(12).roundMs,12);
  assert.equal(estimate(12).batchMs,20);
  assert.equal(estimate(1).batchMs,41);
});

test('elastic ranking rejects a serial win that saturates the shared helper',()=>{
  const devices=['local','one','two'].map(id=>({id,freeBytes:2*GiB,estimatedVramBytes:GiB,spareBytes:GiB}));
  const choose=service=>rankGpuSubsets({devices,expertPlan:{}},6,({devices})=>devices.length===3?
    {devices,layerCounts:[2,2,2],expertCostMs:[1,2,2],expertPrefillMs:[2,2,2],expertServiceMs:[1,1,service]}:
    {devices,layerCounts:[3,3],expertCostMs:[3,3],expertPrefillMs:[3,3],expertServiceMs:[3,3]});
  assert.deepEqual(choose(3).layerCounts,[2,2,2]);
  assert.deepEqual(choose(4).layerCounts,[3,3]);
});

test('Flash whole-layer cuts balance prefill and exclude handoffs from physical demand',()=>{
  const {sites,expertPlan}=setup([]);
  expertPlan.cards[0].prefillUs=Array(36).fill(2000);
  expertPlan.links=[{site:'lab',from:'Vulkan0',to:'Vulkan1',us:50,prefillUs:250}];
  const plan=planFlash({sites,expertPlan},trial);
  const counts=plan.layerCounts;
  assert.equal(counts.length,4);
  assert.ok(counts[0]<9);
  assert.deepEqual(plan.expertCostMs,counts.map((n,i)=>i===2?n+.05:n));
  assert.deepEqual(plan.expertPrefillMs,counts.map((n,i)=>i===0?2*n:i===2?n+.25:n));
  assert.deepEqual(plan.expertServiceMs,counts.map((n,i)=>i===0?2*n:n));
  assert.equal(plan.networkEstimate.batchMs,Math.max(...plan.expertPrefillMs));
  assert.ok(Math.abs(plan.networkEstimate.roundMs-plan.networkEstimate.linkMs-36.05)<1e-9);
});

test('Flash recuts a feasible fixed roster when two owners saturate the same helper',()=>{
  const ids=Array.from({length:10},(_,i)=>i);
  const {route}=setup([move(0,2,12,ids),move(1,2,23,ids)]);
  const {snapshot,options}=route;
  snapshot.expertPlan.exact.rates[3]=[100,80];
  const {plan}=flashRoute(snapshot,options);
  const helper=3;
  assert.deepEqual(plan.layerCounts,[10,9,9,8]);
  assert.equal(plan.expertPrefillMs[helper],8);
  // Each owner routes ten distinct experts to the 100 GB/s helper.
  const helperUs=Math.round(2*10*(2*expertMatrixBytes)/(100*1000));
  assert.equal(plan.expertServiceMs[helper],(8000+helperUs)/1000);
  assert.equal(plan.networkEstimate.batchMs,plan.expertServiceMs[helper]);
  assert.equal(plan.expertCostMs[helper],8);
  const serial=plan.expertCostMs.reduce((a,b)=>a+b,0);
  assert.ok(Math.abs(plan.networkEstimate.roundMs-plan.networkEstimate.linkMs-serial)<1e-9);
  // When the WAN dominates either cut, keep the original placement.
  // Leave room for both cuts but not for dropping a device.
  for(const [i,d] of snapshot.sites.flatMap(s=>s.devices).entries())
    d.freeBytes=plan.devices[i].estimatedVramBytes+(i===helper?8:2)*GiB;
  const slow={...options,links:{lab:{...trial.links.lab,rttMs:1200}}};
  assert.deepEqual(flashRoute(snapshot,slow).plan.layerCounts,[9,9,9,9]);
});

test('a separate expertPools route never falls through to an unrelated automatic plan',()=>{
  const {sites,route}=setup(),expertPools={version:1,layers:[],moves:[]};
  assert.throws(()=>assembleFlash({...trial,expertPools},sites),/expertPools.*exact.fixed/);
  assert.throws(()=>flashRoute({...route.snapshot,expertPools},route.options),/expertPools.*exact.fixed/);
  assert.throws(()=>flashRoute(route.snapshot,{...route.options,expertPools}),/expertPools.*exact.fixed/);
});

test('Flash fixed ID lists need explicit mixed-kernel permission even when placements fit',()=>{
  const {sites,expertPlan}=setup();
  for(const flag of [false,undefined]) {
    const policy={...expertPlan,inexact:flag};
    const route=assembleFlash({...trial,expertPlan:policy},sites);
    assert.throws(()=>validateFlashAssignment(config,sites[1],route),/inexact:true/);
  }
});

test('Flash exact maps replay interleaved helpers on two layers and account for shared recipients',async()=>{
  const {route,sites}=setup();
  const {plan,session}=flashRoute(route.snapshot,route.options);
  const {plan:again,session:replayed}=validateFlashAssignment(config,sites[1],route);
  assert.deepEqual(again,plan);
  assert.equal(replayed.fingerprint,session.fingerprint);
  const plain=structuredClone(route);
  delete plain.snapshot.expertPlan.exact;
  const {plan:whole}=flashRoute(plain.snapshot,plain.options);
  assert.deepEqual(plan.layerCounts,whole.layerCounts);
  assert.equal(plan.expertMoves.length,4);
  for(const [i,d] of plan.devices.entries()) {
    const delta=[0,-6,2,4][i]*2*expertMatrixBytes;
    assert.equal(d.weightBytes,whole.devices[i].weightBytes+delta);
    assert.equal(d.ipcBytes,i?2*ipc:0);
    assert.equal(d.spareBytes,whole.devices[i].spareBytes-delta-d.ipcBytes);
  }
  const ranges=expertRanges(plan,12);
  assert.equal(new Set(ranges.flatMap(r=>r.ids)).size,512);
  assert.deepEqual(ranges.map(r=>r.experts),[508,2,2]);
  const changed=structuredClone(plan);
  const swap=changed.expertMoves.find(m=>m.layer===12&&m.to===logical(1));
  swap.ids=[3,5];
  assert.notEqual(flashSession(changed,route.options).fingerprint,session.fingerprint);
  swap.ids=[2,5];
  assert.throws(()=>expertRanges(changed,12),/repeated/);
  const {latent,experts}=flashGeometry,seen=new Map();
  const evaluators=new Map(ranges.map(r=>[r.device,async job=>{
    seen.set(job.device,[...job.ids]);
    return Float32Array.from({length:job.ids.length*latent},(_,k)=>job.ids[Math.floor(k/latent)]);
  }]));
  const args={layer:12,latent:new Float32Array(latent),logits:new Float32Array(experts),bias:new Float32Array(experts),evaluators};
  const expected=await runFlashExperts({...args,plan:whole});
  assert.deepEqual(await runFlashExperts({...args,plan}),expected);
  assert.deepEqual(seen.get(logical(1)),[1,5]);
  assert.deepEqual(seen.get(logical(2)),[2,4]);
  assert.deepEqual(seen.get(logical(0)),[0,3,6,7,8,9]);
});

test('a fixed expert list preserves a third required site when the cut changes',()=>{
  const {sites,expertPlan}=setup([move(0,1,20,[0,1,2])]);
  const third=structuredClone(sites[1]);
  third.id='third';
  third.devices=third.devices.slice(0,1);
  sites.push(third);
  expertPlan.cards.push({site:'third',id:'Vulkan0',us:Array(36).fill(20000)});
  expertPlan.exact.rates.push([...expertPlan.exact.rates[1]]);
  const {snapshot,options}=assembleFlash({...trial,links:undefined,include:['third'],expertPlan},sites);
  const {plan,session}=flashRoute(snapshot,options);
  assert.deepEqual(session.sites.map(s=>s.id),['win','lab','third']);
  assert.equal(plan.expertMoves.length,1);
  assert.equal(plan.expertMoves[0].layer,20);
  third.devices[0].freeBytes=GiB;
  const tight=assembleFlash({...trial,links:undefined,include:['third'],expertPlan},sites);
  assert.throws(()=>flashRoute(tight.snapshot,tight.options),/fixed Flash|No Flash route|Insufficient/);
});

test('fixed Flash layouts recut on demand, reject unavailable helpers and cannot weaken a VRAM cap',()=>{
  const {route}=setup([move(0,1,8,[1,5])]);
  const {plan}=flashRoute(route.snapshot,route.options);
  const owner=plan.devices.find(d=>d.id===logical(0));
  assert.ok(owner.firstLayer<=8&&owner.lastLayer>=8);
  const lab=route.snapshot.sites[1];
  lab.devices[1].vramLimitBytes=GiB;
  assert.throws(()=>flashRoute(route.snapshot,route.options),/fixed Flash/);
  delete lab.devices[1].vramLimitBytes;
  lab.devices[1].worker.expertPoolV1=false;
  assert.throws(()=>flashRoute(route.snapshot,route.options),/fixed Flash/);
});

test('automatic Flash capacity relief can require two directed helpers on one layer',()=>{
  const {route}=setup([]);
  const {snapshot,options}=route;
  const {exact}=snapshot.expertPlan;
  exact.blocks=exact.blocks.filter(b=>b.layer===12);
  exact.edges=exact.edges.filter(([a])=>a===1); // CUDA to HIP and CUDA to SYCL only
  const {plan:base}=flashRoute(snapshot,options);
  assert.deepEqual(base.layerCounts,[9,9,9,9]);
  // A whole layer does not fit on either recipient. Giving one of them
  // ten layers yields a smaller deficit, but that card has no outgoing
  // edge. The feasible cut must move IDs from the CUDA owner to both.
  const devices=snapshot.sites.flatMap(s=>s.devices);
  const room=Math.floor(3.2*GiB);
  for(const [i,d] of devices.entries())
    d.freeBytes=base.devices[i].estimatedVramBytes+[0,-4*GiB,room,room][i];
  assert.throws(()=>flashRoute({...snapshot,expertPlan:undefined},options),/No Flash route/);
  const {plan}=flashRoute(snapshot,options);
  assert.deepEqual(plan.layerCounts,[9,9,9,9]);
  assert.deepEqual(plan.expertMoves.map(m=>m.to).sort(),[logical(1),logical(2)]);
  assert.ok(plan.expertMoves.every(m=>m.from===logical(0)&&m.layer===12&&m.ids.every(id=>id>=10)));
  assert.ok(plan.devices.slice(1).every(d=>d.spareBytes>=GiB/2));
  assert.deepEqual(plan.devices.slice(1).map(d=>d.ipcBytes),[2*ipc,ipc,ipc]);
  exact.maxHelpers=1;
  assert.throws(()=>flashRoute(snapshot,options),/No Flash route/);
});

test('exact native launch checks each block and accounts for independent processes on one physical helper',()=>{
  const {route,workers}=setup();
  const {plan,session}=flashRoute(route.snapshot,route.options);
  const local=plan.devices.slice(1);
  const stages=local.map(d=>{
    const spec=flashStageSpec(plan,session,d,workers,flashPins,'local');
    assert.equal(spec.env.MNB_HIP_EXPERT_MOVE,undefined);
    assert.equal(spec.env.MNB_EXPERT_POOL_MOVE,undefined);
    const placed=spec.placed??[],lines=[],helpers=new Map();
    for(const p of placed) {
      lines.push('MOENET_EXPERT_PLACED BLOCK '+p.block+' TO '+p.backend+' '+p.pci+' EXPERTS '+p.experts);
      const key=p.backend+' '+p.pci;
      helpers.set(key,(helpers.get(key)??0)+p.bytes);
    }
    for(const [key,bytes] of helpers)
      lines.push('MOENET_EXPERT_HELPER_MEMORY '+key+' PAYLOAD '+bytes+' WEIGHTS '+(bytes+32)+' SCRATCH 64 HOST 16');
    lines.push('MOENET_GPU_MEMORY WEIGHTS 1024 STATE 256 SCRATCH 128 HOST 64');
    const read=lines=>flashMemory(lines,256n,plan.expertMoves.find(m=>m.from===d.id),spec.placed);
    if(helpers.size) assert.throws(()=>read(lines.slice(1)));
    return {id:d.id,memory:read(lines)};
  });
  const budgets=new Map(local.map(d=>[d.id,128*GiB]));
  const [,,helper]=flashAllocations(local,stages,budgets);
  assert.equal(helper.allocated,1024+256+128+4*2*expertMatrixBytes+2*(32+64));
  budgets.set(helper.id,helper.allocated+helper.reserve);
  assert.equal(flashAllocations(local,stages,budgets)[2].limit,budgets.get(helper.id));
  budgets.set(helper.id,budgets.get(helper.id)-1);
  assert.throws(()=>flashAllocations(local,stages,budgets),/exceed/);
});

test('each worker sees its own HIP card and all its HIP helpers, also helpers with several owners',async()=>{
  const launch=(...args)=>{
    const {route,workers}=setup(...args),{plan,session}=flashRoute(route.snapshot,route.options);
    // Cards without unique ids, and a native list that leaves out none.
    const hip=workers.filter(w=>w.backend==='hip'),id=async()=>undefined;
    const list=async(_bin,_signal,env)=>({backends:[{backend:'hip',error:null,devices:env.HIP_VISIBLE_DEVICES.split(',')
      .map((n,index)=>({index,deviceId:hip.find(w=>w.index===+n)?.pci}))}]});
    return Promise.all(plan.devices.slice(1).map(async d=>{
      const {env,index,placed}=await confineStage(flashStageSpec(plan,session,d,workers,flashPins,'local'),{source:{},platform:'linux',id,list});
      // The worker finds a helper by PCI address, so its list stays as it was.
      for(const p of placed??[]) assert.ok(env.MOENET_EXPERT_ADMISSION.includes(p.backend+'/'+p.pci));
      return [env.HIP_VISIBLE_DEVICES,env.MNB_DEVICE.split(',').at(-1),index];
    }));
  };
  // Vulkan 0, 1, 2 are HIP 5, 3, 4. Card 0 has two helpers, and card 2 helps two owners.
  const hip=['gfx1201','gfx1201','gfx1201'].map(arch=>['hip',arch]),index=id=>[5,3,4][id.slice(6)];
  assert.deepEqual(await launch(fixed,hip,index),[['4,3,5','2',2],['4,3','1',1],['4','0',0]]);
  // Owner CUDA with one HIP and one SYCL helper, owner HIP with a SYCL helper, owner SYCL alone.
  assert.deepEqual(await launch(),[['0','0',0],['0','0',0],[undefined,'0',0]]);
});

// Only the compact price and policy may cross enrollment. Exercise the
// initial capability, the fresh acknowledgement, and an older peer.
for(const mode of ['exact','old-offer','prior-planner','v2-offer','v2-refresh','lost-ack','strict-old','strict-v2','strict-v1-native','mixed-native','v1-native'])
test('Flash expert maps negotiate '+mode,{timeout:15000},async t=>{
  const strict=mode.startsWith('strict-');
  const assignments=mode==='mixed-native'?[move(0,2,12,[1,5])]:mode==='exact'||strict?fixed:[];
  const {sites:[coordinator,inventory],workers,expertPlan}=setup(assignments);
  if(mode==='prior-planner') {
    for(const card of expertPlan.cards) card.prefillUs=card.us.map(n=>n+5);
    for(const link of expertPlan.links) link.prefillUs=link.us+1;
  }
  // The public v1 snapshot is identical with either build. Only the
  // freshly resolved native workers can confirm inline list admission.
  if(mode==='strict-v1-native'||mode==='mixed-native') workers[1].expertAdmissionV2=false;
  if(mode==='v1-native') for(const w of workers) delete w.expertAdmissionV2;
  const [a,b]=duplexPair();
  t.after(()=>{a.destroy();b.destroy();});
  const queues=new Map([[a,[]],[b,[]]]),waiting=new Map();
  const get=socket=>queues.get(socket).length?queues.get(socket).shift():new Promise(resolve=>waiting.set(socket,resolve));
  const put=async(socket,message)=>{
    const to=socket===a?b:a,data=JSON.parse(JSON.stringify(message));
    if(data.offer) assert.equal(data.exact,3);
    if(data.offer&&mode==='prior-planner') data.exact=1;
    if(data.offer&&['v2-offer','strict-v2'].includes(mode)) data.exact=2;
    if(data.op==='refresh'&&mode==='v2-refresh') data.exact=2;
    if(data.op==='refresh'&&mode==='v2-offer'||data.inventory&&data.prices&&mode==='v2-refresh')
      assert.equal(data.exact,undefined);
    if(data.offer&&['strict-old','old-offer'].includes(mode)||data.inventory&&data.prices&&mode==='lost-ack')
      delete data.exact;
    const next=waiting.get(to);
    if(next) {waiting.delete(to);next(data);}
    else queues.get(to).push(data);
  };
  const io={put,get,beat:Buffer.alloc(16),log(){}};
  const server=flashDiscovery({...io,busy:()=>false,pricing:{plan:expertPlan,bindings:expertPlan.cards}});
  const worker=receiveFlashAssignment({...io,config,id:'w',socket:b,read:b,inventory,
    probe:async()=>({snapshot:inventory,workers}),state:tmpdir()});
  const offer=server.offer(a,a,await get(a));
  if(strict) {
    await assert.rejects(server.assign(trial,{},coordinator,{}),mode==='strict-v1-native'?/qualified local pool/:/support fixed/);
    await put(a,{op:'cancel'});
    await assert.rejects(worker,/Expected Flash placement/);
    a.destroy();
  } else {
    const {session}=await server.assign(trial,{},coordinator,{});
    const accepted=await worker;
    assert.equal(accepted.fingerprint,session.fingerprint);
    assert.equal(Boolean(accepted.snapshot.expertPlan.exact),!['old-offer','prior-planner','v2-offer','v2-refresh','lost-ack'].includes(mode));
    if(mode==='prior-planner') assert.doesNotMatch(JSON.stringify(accepted.snapshot.expertPlan),/prefillUs/);
    assert.doesNotMatch(JSON.stringify(accepted),/"index"|"slots"|"activationCounts"|"batchPresence"|"expertAdmissionV2"/);
    if(mode==='mixed-native'||mode==='v1-native') {
      const cards=accepted.snapshot.sites[1].devices;
      assert.deepEqual(cards.map(c=>Boolean(c.worker.expertPoolV1)),
        mode==='mixed-native'?[true,false,true]:[false,false,false]);
      const {plan}=flashRoute(accepted.snapshot,accepted.options);
      assert.deepEqual(plan.expertMoves.map(m=>m.to),mode==='mixed-native'?[logical(2)]:[]);
      assert.equal(inventory.devices[1].worker.expertPoolV1,true);
    }
  }
  await offer;
});
