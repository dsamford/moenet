import test from 'node:test';
import assert from 'node:assert/strict';
import {tmpdir} from 'node:os';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {expertRouteRevision} from '../runtime/wan/flash-pools.mjs';
import {duplexPair} from 'node:stream';
import {flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {assembleFlash,sanitizeFlashProbe,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {checkFlashBudget,flashInventory,flashMemory,flashStageSpec,flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {expertRanges,flashMoveEnv} from '../runtime/wan/flash-experts.mjs';

const GiB=2**30,manifestSha256='a'.repeat(64),trial={manifestSha256,epoch:1,context:32768,relay:true};
const config={site:'lab',coordinator:false,manifestSha256};
const types={
  hip:{arch:'gfx1201',name:'AMD Radeon AI PRO R9700',pciId:'1002:7550'},
  sycl:{arch:'intel_gpu_bmg_g21',name:'Intel Graphics',pciId:'8086:e212'},
  cuda:{arch:'sm_89',name:'NVIDIA GeForce RTX 4090',pciId:'10de:2684'}
};

function lab(kinds,sizes=kinds.map(()=>100)) {
  const backends=Object.keys(types).map(backend=>({backend,devices:[]}));
  const gpus=kinds.map((backend,i)=>{
    const {arch,name,pciId}=types[backend],deviceId='0000:0'+(i+1)+':00.0';
    const list=backends.find(b=>b.backend===backend).devices;
    const totalBytes=sizes[i]*GiB,freeBytes=totalBytes;
    list.push({arch,deviceId,freeBytes,totalBytes,index:list.length,paths:['matrix'],expertPoolV1:true});
    return {id:'Vulkan'+i,type:'GPU',deviceId,name,pciId,totalBytes,freeBytes};
  });
  const {snapshot,workers}=flashInventory({site:'lab'},false,gpus,{backends},'linux');
  const owner={id:'coordinator',manifestSha256,devices:[{id:'Vulkan0',freeBytes:80*GiB,
    pci:'0000:01:00.0',worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]};
  const sites=[owner,{...snapshot,manifestSha256}];
  const cards=sites.flatMap(s=>s.devices.map(d=>({site:s.id,id:d.id,us:Array(36).fill(1000)})));
  const expertPlan={inexact:true,model:'flash',modelSha256:manifestSha256,cards,links:[],splits:[]};
  return {sites,expertPlan,workers,gpus,inventory:{backends}};
}
const edge=(i,j,layer,us=-100)=>({site:'lab',from:'Vulkan'+i,to:'Vulkan'+j,layer,
  deltaUs:Array.from({length:15},(_,k)=>k===3?us:200)});

function mixed(kinds=['cuda','sycl']) {
  const {sites,expertPlan,workers}=lab(kinds);
  const whole=planFlashDistributed({sites,expertPlan});
  assert.equal(whole.devices.length,1+kinds.length);
  const layer=whole.devices[1].lastLayer;
  expertPlan.splits.push(edge(0,1,layer));
  const route=assembleFlash({...trial,expertPlan},sites);
  return {sites,expertPlan,workers,whole,layer,route,...flashRoute(route.snapshot,route.options)};
}

test('Flash binds all nine HIP/CUDA/SYCL pair directions to local device indices and paths',()=>{
  for(const a of Object.keys(types)) for(const b of Object.keys(types)) {
    const {sites,workers,whole,layer,plan,route,session}=mixed([a,b]);
    assert.deepEqual(plan.layerCounts,whole.layerCounts);
    assert.equal(plan.expertMoves.length,1);
    const [move]=plan.expertMoves;
    assert.equal(move.experts,128);
    assert.equal(move.pool,1);
    const {plan:replay,session:again}=validateFlashAssignment(config,sites[1],route);
    assert.deepEqual(replay,plan);
    assert.equal(again.fingerprint,session.fingerprint);
    const [,own,helper]=plan.devices;
    assert.equal(own.weightBytes,whole.devices[1].weightBytes-move.bytes);
    assert.equal(helper.weightBytes,whole.devices[2].weightBytes+move.bytes);
    assert.equal(own.ipcBytes,16*2**20);
    assert.equal(helper.ipcBytes,16*2**20);
    const index=a===b?1:0,block=flashRouted[layer-1];
    const vars=flashMoveEnv(plan,own.id,workers);
    assert.deepEqual(vars,{MNB_EXPERT_POOL_MOVE:
      [block,384,index,workers[1].pci,b,'matrix',workers[0].pci].join(',')});
    assert.ok(session.sites[1].cards.every(c=>c.expertPoolV1&&c.path==='matrix'));
    assert.deepEqual(flashMoveEnv(plan,helper.id,workers),{});
    assert.deepEqual(expertRanges(plan,layer).map(r=>r.experts),[384,128]);
    assert.equal(plan.expertCostMs[1],whole.expertCostMs[1]-.1);
  }
});

test('Flash prices alone cannot enable mixed arithmetic and matching workers still split',()=>{
  for(const kinds of [['cuda','sycl'],['cuda','cuda'],['hip','hip']]) {
    const {sites,expertPlan,plan,workers}=mixed(kinds);
    delete expertPlan.inexact;
    const current=planFlashDistributed({sites,expertPlan});
    if(kinds[0]===kinds[1]) {
      assert.equal(current.expertMoves.length,1);
      assert.equal(current.expertMoves[0].inexact,undefined);
    } else {
      assert.deepEqual(current.expertMoves,[]);
      const [m]=plan.expertMoves;
      assert.equal(m.inexact,true);
      delete m.inexact;
      assert.throws(()=>flashMoveEnv(plan,m.from,workers),/Invalid same-host/);
    }
  }
});

test('a priced homogeneous HIP pool still accepts the original local ID override',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-local-ids-'));
  const before=process.env.MOENET_EXPERT_PLACEMENT;
  t.after(async()=>{
    if(before===undefined) delete process.env.MOENET_EXPERT_PLACEMENT;
    else process.env.MOENET_EXPERT_PLACEMENT=before;
    await rm(root,{recursive:true,force:true});
  });
  const file=join(root,'ids.list');
  process.env.MOENET_EXPERT_PLACEMENT=file;
  for(const helper of ['hip','sycl']) {
    const {plan,workers,session,layer}=mixed(['hip',helper]),[move]=plan.expertMoves;
    const revision=expertRouteRevision(plan,session,'lab',workers);
    const ids=Array.from({length:move.experts},(_,i)=>i*2);
    await writeFile(file,['model '+manifestSha256,'route '+revision,
      [flashRouted[layer-1],helper+'/'+workers[1].pci,ids.join(',')].join(' ')].join('\n'));
    const run=()=>flashStageSpec(plan,session,plan.devices[1],workers,flashPins,'local');
    if(helper!=='hip') {
      assert.throws(run,/exact.fixed/);
      continue;
    }
    const {env}=run();
    assert.equal(env.MNB_EXPERT_POOL_MOVE,undefined);
    assert.equal(env.MOENET_EXPERT_PLACEMENT,file);
    assert.match(env.MOENET_EXPERT_ADMISSION,/^moenet-expert-admission-v1 /);
  }
});

test('Flash keeps the older HIP kernel for a locally verified equal-path pair without two pools',()=>{
  const {sites,expertPlan,workers,layer}=mixed(['hip','hip']);
  delete sites[1].devices[1].worker.expertPoolV1;
  const plan=planFlashDistributed({sites,expertPlan});
  assert.equal(plan.expertMoves.length,1);
  assert.equal(plan.expertMoves[0].pool,undefined);
  assert.deepEqual(flashMoveEnv(plan,plan.devices[1].id,workers),
    {MNB_HIP_EXPERT_MOVE:[flashRouted[layer-1],384,1,workers[1].pci].join(',')});
});

test('enrolled Flash probes preserve the all-legacy HIP control and skip unconfirmed path matches',()=>{
  for(const legacy of [[0,1],[0],[1]]) {
    const {sites,expertPlan,workers,layer}=mixed(['hip','hip']);
    for(const index of legacy) {
      const {backend,arch,expertIpc}=sites[1].devices[index].worker;
      // This is the full wire shape of an older HIP worker. It does
      // not advertise the kernel path or the expert input format.
      sites[1].devices[index].worker={backend,arch,expertIpc};
    }
    const route=assembleFlash({...trial,expertPlan},sites);
    const {plan}=validateFlashAssignment(config,sites[1],route);
    if(legacy.length===1) {
      assert.deepEqual(plan.expertMoves,[]);
      continue;
    }
    assert.equal(plan.expertMoves.length,1);
    assert.deepEqual(flashMoveEnv(plan,plan.devices[1].id,workers),
      {MNB_HIP_EXPERT_MOVE:[flashRouted[layer-1],384,1,workers[1].pci].join(',')});
    workers[1].path='baseline';
    assert.throws(()=>flashMoveEnv(plan,plan.devices[1].id,workers),/paths differ/);
  }
});

test('Flash keeps mixed or same-backend pool jobs behind an explicit price and both capabilities',()=>{
  const {sites,expertPlan,layer,plan,workers,route}=mixed();
  const owner=plan.expertMoves[0].from;
  const {gpus,inventory}=lab(['cuda','sycl']);
  const budget=()=>checkFlashBudget(plan.devices.slice(1),workers,gpus,inventory);
  assert.equal(budget().size,2);
  inventory.backends.find(b=>b.backend==='sycl').devices[0].expertPoolV1=false;
  assert.throws(budget,/capability/);
  assert.deepEqual(planFlashDistributed({sites}).expertMoves,[]);
  for(const i of [0,1]) {
    const roster=structuredClone(sites);
    delete roster[1].devices[i].worker.expertPoolV1;
    assert.deepEqual(planFlashDistributed({sites:roster,expertPlan}).expertMoves,[]);
    for(const change of [w=>w.expertPoolV1=false,w=>w.backend='hip',w=>w.path='baseline',
      w=>w.experts='nvfp4',w=>w.index=-1,w=>w.pci='0000:ff:00.0']) {
      const local=structuredClone(workers);
      change(local[i]);
      assert.throws(()=>flashMoveEnv(plan,owner,local),/expert/);
    }
  }
  const bad=structuredClone(plan);
  delete bad.expertMoves[0].pool;
  assert.throws(()=>expertRanges(bad,layer),/move/);
  const changed=structuredClone(route);
  changed.snapshot.sites[1].devices[0].worker.path='baseline';
  assert.throws(()=>validateFlashAssignment(config,sites[1],changed),/differs/);
  for(const change of [w=>w.index=0,w=>w.path='unsupported',w=>w.experts='nvfp4',w=>w.expertPoolV1=1]) {
    const probe=structuredClone(sites[1]);
    change(probe.devices[0].worker);
    assert.throws(()=>sanitizeFlashProbe(probe),/probe|capability/);
  }
});

test('Flash reassigns competing helpers across vendors without sharing a card or duplicating weights',()=>{
  const {sites,expertPlan}=lab(['hip','sycl','cuda','hip'],[55,55,55,55]);
  const whole=planFlashDistributed({sites,expertPlan});
  const first=whole.devices[1].lastLayer,second=whole.devices[2].lastLayer;
  expertPlan.splits=[edge(0,2,first,-600),edge(0,1,first,-800),edge(1,3,second,-400)];
  const plan=planFlashDistributed({sites,expertPlan});
  assert.deepEqual(plan.expertMoves.map(m=>[m.from,m.to,m.pool]),[
    ['lab/Vulkan0','lab/Vulkan2',1],['lab/Vulkan1','lab/Vulkan3',1]
  ]);
  assert.equal(plan.devices.reduce((n,d)=>n+d.weightBytes,0),whole.weightBytes);
  assert.ok(plan.devices.slice(1).every(d=>d.ipcBytes===16*2**20&&d.spareBytes>=GiB/2));
});

test('Flash uses separate host-wide overlap and helper queues, and checks IPC evidence',t=>{
  const {plan,session,workers}=mixed(['sycl','cuda']);
  const prev=process.env.MOENET_EXPERT_OVERLAP;
  t.after(()=>{if(prev===undefined) delete process.env.MOENET_EXPERT_OVERLAP;else process.env.MOENET_EXPERT_OVERLAP=prev;});
  process.env.MOENET_EXPERT_OVERLAP='1';
  const [owner,helper]=plan.devices.slice(1).map(d=>flashStageSpec(plan,session,d,workers,flashPins,'local').env);
  assert.ok(owner.MNB_EXPERT_POOL_MOVE);
  assert.equal(owner.MOENET_EXPERT_OVERLAP,undefined);
  assert.equal(helper.MNB_EXPERT_POOL_MOVE,undefined);
  assert.equal(helper.MOENET_EXPERT_OVERLAP,'1');
  const [move]=plan.expertMoves;
  const claim=work=>flashMemory([
    'MOENET_GPU_EXPERT_MOVE BLOCK '+flashRouted[move.layer-1]+' FIRST 384 WEIGHTS '+move.bytes+' SCRATCH '+work+' HOST 64',
    'MOENET_GPU_MEMORY WEIGHTS 300 STATE 400 SCRATCH 200 HOST 64'
  ],400n,move);
  assert.equal(claim(16*2**20).peer.weights,move.bytes);
  for(const n of [0,16*2**20+1]) assert.throws(()=>claim(n),/allocation/);
});

test('unpriced Flash keeps the legacy HIP capacity control even with two pool-capable workers',()=>{
  const {sites,workers}=lab(['hip','hip'],[101,106]);
  sites[0].devices[0].freeBytes=23*GiB;
  sites.push({id:'extra',devices:[{id:'Vulkan0',freeBytes:26*GiB}]});
  const plan=planFlashDistributed({sites,context:1048576});
  assert.equal(plan.fits,true);
  assert.equal(plan.expertMoves.length,1);
  const [move]=plan.expertMoves;
  assert.equal(move.pool,undefined);
  const env=flashMoveEnv(plan,move.from,workers);
  assert.ok(env.MNB_HIP_EXPERT_MOVE);
  assert.equal(env.MNB_EXPERT_POOL_MOVE,undefined);
});

test('Flash mandatory capacity relief respects the authorized direction and helper budget',()=>{
  const {sites,expertPlan}=lab(['cuda','sycl'],[101,106]);
  sites[0].devices[0].freeBytes=23*GiB;
  sites.push({id:'extra',devices:[{id:'Vulkan0',freeBytes:26*GiB}]});
  expertPlan.cards.push({site:'extra',id:'Vulkan0',us:Array(36).fill(1000)});
  const input={sites,expertPlan,context:1048576};
  assert.equal(planFlashDistributed(input).fits,false);
  expertPlan.splits=[edge(1,0,17)];
  assert.equal(planFlashDistributed(input).fits,false);
  expertPlan.splits=[edge(0,1,17)];
  const p=planFlashDistributed(input);
  assert.equal(p.fits,true);
  assert.equal(p.expertMoves[0].pool,1);
  assert.deepEqual(p.layerCounts,[1,16,16,3]);
  const cap=p.devices[2].estimatedVramBytes+GiB/2;
  sites[1].devices[1].vramLimitBytes=cap;
  assert.ok(planFlashDistributed(input).fits);
  sites[1].devices[1].vramLimitBytes--;
  assert.equal(planFlashDistributed(input).fits,false);
});

for(const mode of ['both','legacy-offer','legacy-coordinator','dropped-ack'])
  test('Flash pool discovery negotiates a compatible assignment, '+mode,{timeout:15000},async t=>{
    const {sites,expertPlan}=mixed();
    const [coordinator,inventory]=sites;
    const [a,b]=duplexPair();
    t.after(()=>{a.destroy();b.destroy();});
    const queues=new Map([[a,[]],[b,[]]]),waiters=new Map(),messages=[];
    const get=async socket=>queues.get(socket).length?queues.get(socket).shift():new Promise(resolve=>waiters.set(socket,resolve));
    const put=async (socket,message)=>{
      const to=socket===a?b:a,data=JSON.parse(JSON.stringify(message));
      if(mode==='legacy-offer'&&data.offer) delete data.pools;
      if(mode==='legacy-coordinator'&&socket===a) delete data.pools;
      if(mode==='dropped-ack'&&data.prices&&socket===b) delete data.pools;
      messages.push(data);
      const resume=waiters.get(to);
      if(resume) {waiters.delete(to);resume(data);}
      else queues.get(to).push(data);
    };
    const io={put,get,beat:Buffer.alloc(16),log(){}};
    const pricing={plan:expertPlan,bindings:expertPlan.cards};
    const server=flashDiscovery({...io,busy:()=>false,pricing});
    const worker=receiveFlashAssignment({...io,config,id:'w',socket:b,read:b,inventory,
      probe:async()=>({snapshot:inventory}),state:tmpdir()});
    const offered=server.offer(a,a,await get(a));
    const {session}=await server.assign(trial,{},coordinator,{});
    const route=await worker;
    await offered;
    assert.equal(messages[0].inventory.devices[0].worker.expertPoolV1,undefined);
    const active=mode==='both';
    const moved=session.ranges.some(group=>group.length>1);
    assert.equal(moved,active);
    assert.equal(route.fingerprint,session.fingerprint);
    assert.equal(route.snapshot.sites[1].devices.some(d=>d.worker.expertPoolV1),active);
    assert.doesNotMatch(JSON.stringify(route),/"index"|"slots"|"driver"/);
  });
