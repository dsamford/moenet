import test from 'node:test';
import assert from 'node:assert/strict';
import {inventory,validateInventory,selectInventory} from '../runtime/wan/elastic-pool.mjs';
import {bindPoolCards,checkInventory} from '../tools/gpu-sites.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';
import {watchElastic} from '../tools/gpu-registration.mjs';

const profile='mxfp4',gib=2**30,hash='a'.repeat(64);
const ids=['Vulkan2','Vulkan6'];
const devices=ids.map((id,i)=>({id,pci:'0000:0'+(i+1)+':00.0',layerMs:1,freeBytes:16*gib,totalBytes:32*gib}));
const workers=ids.map(id=>({id,backend:'hip',experts:'int8',arch:'gfx1201',driver:'7',path:'matrix',sha256:{worker:hash,library:hash}}));
test('no duplicate hardware, oversize budgets, foreign or reordered assignments',()=>{
  const cards=validateInventory(devices,workers,profile);
  for(const patch of [{id:ids[1]},{pci:devices[1].pci},{layerMs:0},{vramLimitBytes:-2},{freeBytes:33*gib}])
    assert.throws(()=>validateInventory([{...devices[0],...patch},devices[1]],workers,profile));
  for(const choice of [[],ids.toReversed(),[ids[1],ids[1]],['Vulkan1']])
    assert.throws(()=>selectInventory(cards,choice));
  const {pci}=selectInventory(cards,ids);
  const natives=Object.fromEntries(devices.map(d=>[d.id,{pci:d.pci}]));
  const gpu=devices.map(d=>({id:d.id,deviceId:d.pci}));
  bindPoolCards({natives},gpu,ids,pci);
  assert.throws(()=>bindPoolCards({natives},gpu,ids,pci.toReversed()),/PCI/);
  natives[ids[0]].pci=pci[1];
  assert.throws(()=>bindPoolCards({natives},gpu,ids,pci),/PCI/);
});
test('cached timing survives scarce memory and failed or late new card timing does not stall the route',async()=>{
  const found={devices,workers:workers.map((w,i)=>({...w,pci:devices[i].pci}))};
  const saved={},log=()=>{},discover=async()=>found;
  const input={profile,rows:16,discover,saved,log,resident:true,test:async w=>[{...w,tested:'known'}],time:async(w,{timeout})=>{
    assert.ok(timeout<=15000&&timeout>0);
    if(w.id===ids[1])throw Error('busy');
    return {ms8:1,ms16:2};
  }};
  const first=await inventory(input);
  assert.deepEqual(first.map(d=>d.id),[ids[0]]);
  let tick=0,calls=0;
  const again=await inventory({...input,now:()=>tick++*100000,time:async()=>{calls++;}});
  assert.equal(calls,0);
  assert.equal(again[0].layerMs,2);
});
test('a card joins the pool only after its self-test, and a failed one does not cost time again',async()=>{
  const found={devices,workers:workers.map((w,i)=>({...w,pci:devices[i].pci,name:'New GPU '+i}))};
  const refused=new Map(),lines=[],timed=[],asked=[];
  const input={profile,rows:16,discover:async()=>found,saved:{},refused,log:s=>lines.push(s),resident:false,connected:false,
    test:async(w,mayTest)=>{
      asked.push([w.id,mayTest]);
      if(w.id===ids[0]) throw Error(mayTest?'Self-test failed on '+w.id+'. FAIL experts':w.id+' has not passed the self-test');
      return [{...w,tested:'here'}];
    },
    time:async w=>{timed.push(w.id);return {ms8:1,ms16:2};}};
  const connected={...input,connected:true,resident:true};
  const first=await inventory(input);
  assert.deepEqual(first.map(d=>[d.id,d.worker.tested]),[[ids[1],'here']]);
  assert.deepEqual(timed,[ids[1]],'a refused card is never timed');
  assert.ok(lines.some(l=>/Leaving out Vulkan2\. .*FAIL experts/.test(l)));
  assert.equal((await inventory(connected)).length,1);
  assert.deepEqual(asked,[[ids[0],true],[ids[1],true],[ids[1],false]],'only the passing card is asked again');
  assert.match(lines.at(-1),/FAIL experts/);
  // During a connection there is no time for the test. A new card is left out with
  // the reason, but nothing is held against it.
  refused.clear();
  asked.length=0;
  assert.equal((await inventory(connected)).length,1);
  assert.deepEqual(asked,[[ids[0],false],[ids[1],false]]);
  assert.match(lines.at(-1),/Leaving out Vulkan2\. Vulkan2 has not passed the self-test/);
  assert.equal(refused.size,0);
  // Another driver is another combination.
  await inventory(input);
  assert.equal(refused.size,1);
  found.workers[0]={...found.workers[0],driver:'8'};
  asked.length=0;
  await inventory(input);
  assert.deepEqual(asked.map(([id])=>id),ids);
  // Too little time or memory says nothing about the card.
  refused.clear();
  let tick=0;
  await assert.rejects(inventory({...connected,saved:{},test:async w=>[w],now:()=>tick++*100000}),/No eligible workers/);
  assert.equal(refused.size,0);
});
test('automatic reconnect backs off, stops on release, and never retries a trust error',async()=>{
  const opts={'auto-gpus':true},wait=[],log=()=>{};
  let n=0;
  await watchElastic(opts,{log,sleep:async ms=>wait.push(ms),join:async()=>{
    if(n++<6)throw Object.assign(Error('reset'),{code:'ECONNRESET'});
  }});
  assert.deepEqual(wait,[1000,2000,4000,8000,15000,15000]);
  await assert.rejects(watchElastic(opts,{log,join:async()=>{throw Error('pin mismatch');},sleep:async()=>assert.fail()}),/pin/);
});
test('preflight retains exactly the draft scratch allocation on a native 5090',t=>{
  const old={...process.env};
  t.after(()=>{for(const key of ['MOENET_COORDINATOR','MOENET_CUDA_DRAFT']) {
    if(old[key]===undefined) delete process.env[key];else process.env[key]=old[key];
  }});
  process.env.MOENET_COORDINATOR='cuda';
  process.env.MOENET_CUDA_DRAFT='native-q8';
  const plan=gpuPlan(16384,2,profile,[7,10,11],4096,16,'adaptive',true,[true,false,false],undefined,{localCards:1});
  const {estimatedVramBytes,draftScratchBytes}=plan.sites.windows.gpus[0];
  assert.equal(draftScratchBytes,96*2**20);
  const config={profile,site:'windows',windowsDevice:'Vulkan0',backend:'native',linuxDevices:ids};
  const check=freeBytes=>checkInventory({kind:'moenet-vulkan-info-v1',devices:[
    {id:'Vulkan0',name:'NVIDIA GeForce RTX 5090',type:'GPU',freeBytes,totalBytes:32*gib}
  ]},config,plan,'win32');
  assert.equal(check(estimatedVramBytes)[0].slackBytes,0);
  assert.throws(()=>check(estimatedVramBytes-1),/short by 1 byte/);
});
