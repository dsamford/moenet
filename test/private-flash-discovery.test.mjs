import test from 'node:test';
import assert from 'node:assert/strict';
import {duplexPair} from 'node:stream';
import {exactPlanner,flashDiscovery,receiveFlashAssignment} from '../tools/flash-discovery.mjs';
import {assembleFlash} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';

const manifestSha256='a'.repeat(64);
const gpu=(i,free=90)=>({id:'Vulkan'+i,pci:'0000:0'+(i+1)+':00.0',freeBytes:free*2**30,flashLayerMs:{8:1},
  worker:{backend:'hip',arch:'gfx1201',expertIpc:true,expertPoolV1:true,path:'matrix',experts:'int8'}});
const home={id:'home',manifestSha256,devices:[{...gpu(0,31),worker:{backend:'cuda',arch:'sm_120',expertIpc:false}}]};
const inventory=id=>({id,manifestSha256,devices:[gpu(0)]});
const io={beat:Buffer.alloc(16),log:()=>{},busy:()=>false};
const links=Object.fromEntries(['a','b','tail'].map(id=>[id,{class:'internet',rttMs:50}]));

async function discover(t,options={},cache=false,log=io.log) {
  const last=new Map(),pending=[];
  const server=flashDiscovery({...io,log,pricer:()=>undefined,
    put:async(socket,msg)=>last.set(socket,msg),
    get:async socket=>{
      const m=last.get(socket);
      if(m.op==='refresh') return {inventory:socket.inventory,prices:1,pools:1,exact:m.exact};
      assert.equal(m.op,'assign');
      assert.equal(m.privatePlacement,1);
      assert.equal(JSON.stringify(m.route).includes('peerCosts'),false);
      return {accepted:m.fingerprint};
    }});
  for(const id of Object.keys(links)) {
    const [a,b]=duplexPair();
    t.after(()=>{a.destroy();b.destroy();});
    a.inventory=inventory(id);
    const intermediate=cache&&id!=='tail';
    if(intermediate) a.inventory.devices[0].fetchBudget={groups:0,cached:Array.from({length:13},(_,i)=>(id==='a'?2:15)+i)};
    pending.push(server.offer(a,a,{id,intermediate,inventory:a.inventory,pools:1,exact:exactPlanner,privateExperts:1}));
  }
  const peerCosts=[{ids:['a','tail'],directed:true,rttMs:1,link:'internet',mbps:5000}];
  const {session}=await server.assign({context:32768,epoch:1,links,peerCosts,privatePlacement:{},...options},{},home,{});
  await Promise.all(pending);
  return session.sites.map(s=>s.id);
}

test('automatic private Flash selects a measured peer path but keeps the tail and explicit order',async t=>{
  assert.deepEqual(await discover(t),['home','b','a','tail']);
  // b has only later layers cached. The faster order is infeasible.
  assert.deepEqual(await discover(t,{},true),['home','a','b','tail']);
  assert.deepEqual(await discover(t,{include:['a','b','tail']}),['home','a','b','tail']);
  await assert.rejects(discover(t,{include:['a','b','tail'],peerCosts:[{ids:['a','stale'],link:'internet',rttMs:1}]}),/Invalid Flash peer cost/);
});

test('automatic private Flash prices internet links as float32 unless the policy names a format',async t=>{
  const slow=Object.fromEntries(Object.entries(links).map(([id,l])=>[id,{...l,upMbps:35,downMbps:100}]));
  const estimate=async extra=>{
    const lines=[];
    await discover(t,{links:slow,peerCosts:undefined,...extra},false,l=>lines.push(l));
    return Number(lines.map(l=>/placement estimate ([\d.]+) ms per prompt/.exec(l)?.[1]).find(Boolean));
  };
  const usual=await estimate();
  assert.ok(usual>0);
  assert.equal(usual,await estimate({formats:{wan:'float32'}}));
  assert.equal(usual,await estimate({format:'float32'}));
  assert.ok(await estimate({formats:{wan:'int8'}})<usual);
});

test('only validated automatic Flash assignments may save price answers',async t=>{
  const lab={...inventory('lab'),devices:[gpu(0),gpu(1),gpu(2)]};
  const privateExperts={version:1,modelSha256:manifestSha256,
    layers:[['home/Vulkan0',1],['lab/Vulkan0',12],['lab/Vulkan1',12],['lab/Vulkan2',11]],
    moves:[{site:'lab',from:'Vulkan0',to:'Vulkan1',layer:2,experts:64,set:'b'.repeat(64)}]};
  const route=assembleFlash({manifestSha256,epoch:1,context:32768,privateExperts,relay:true},[home,lab]);
  const {session:{fingerprint}}=flashRoute(route.snapshot,route.options);
  const workers=lab.devices.map(d=>({id:d.id,pci:d.pci,...d.worker,expertAdmissionV2:true}));
  let saves=0;
  const start=async(config={},override={})=>{
    const [socket,b]=duplexPair();
    t.after(()=>{socket.destroy();b.destroy();});
    const queue=[{offered:true},{op:'refresh',prices:1,pools:1,exact:exactPlanner},
      {op:'assign',privatePlacement:1,route,fingerprint,pools:1,exact:exactPlanner,...override}];
    return receiveFlashAssignment({...io,config:{site:'lab',coordinator:false,manifestSha256,...config},id:'worker',
      inventory:lab,probe:async()=>({snapshot:lab,workers}),state:import.meta.filename+'.unused',socket,read:socket,
      pricer:()=>({keep:()=>{saves++;throw Error('reached local save');}}),
      put:async()=>{},get:async()=>queue.shift()});
  };
  await assert.rejects(start({},{fingerprint:'c'.repeat(64)}),/fingerprint mismatch/);
  await assert.rejects(start({approvedFingerprint:'d'.repeat(64)}),/fingerprint mismatch/);
  await assert.rejects(start({maxContext:8192}),/context limit/);
  await assert.rejects(start({devices:['Vulkan0']}),/disabled GPU/);
  await assert.rejects(start({},{route:{...route,extra:true}}),/relay assignment/);
  await assert.rejects(start({},{privatePlacement:undefined}),/no list|private list/);
  assert.equal(saves,0);
  await assert.rejects(start(),/reached local save/);
  assert.equal(saves,1);
});
