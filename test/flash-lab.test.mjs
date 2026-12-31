import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {flashMaxRemote} from '../runtime/wan/flash-model.mjs';
import {flashInventory,flashRoute,checkFlashBudget,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {maxCards} from '../runtime/wan/layer-files.mjs';

const fixture=()=>JSON.parse(readFileSync(new URL('../examples/flash-lab.json',import.meta.url)));
const settings={epoch:1,manifestSha256:'a'.repeat(64)};
function discovery() {
  const snapshot=fixture();
  const devices=snapshot.sites[1].devices;
  const gpus=devices.map(({id,freeBytes,totalBytes},i)=>({
    id,freeBytes,totalBytes,type:'GPU',deviceId:'0000:'+String(10+i)+':00.0',
    name:i<2||i===3?'Intel Graphics':i===2?'NVIDIA GeForce RTX 4090':'AMD Radeon AI PRO R9700',
    pciId:['8086:e212','8086:e223','10de:2684','8086:e211'][i]
  }));
  const backends=['hip','sycl','cuda'].map(backend=>({backend,devices:[]}));
  for(const [i,d] of devices.entries()) {
    const list=backends.find(b=>b.backend===d.worker.backend).devices;
    list.push({deviceId:gpus[i].deviceId,arch:d.worker.arch,paths:['matrix'],index:0,
      freeBytes:d.worker.backend==='sycl'?0:d.freeBytes,totalBytes:d.totalBytes});
  }
  // Deliberately reverse native ordinals within every backend.
  for(const b of backends) b.devices.reverse().forEach((d,i)=>d.index=i);
  return {gpus,backends,probe:(options={})=>flashInventory({site:'lab',...options},false,gpus,{backends},'linux')};
}

test('Flash places the ten GPU lab behind one WAN hop and matches physical devices, including B60',()=>{
  const info=discovery().probe(),input=fixture();
  input.sites[1]=info.snapshot;
  const {session,plan}=flashRoute(input,settings);
  assert.equal(maxCards,8); // Nano registration is unchanged.
  assert.deepEqual(session.sites.map(s=>s.cards.length),[1,10]);
  assert.equal(session.context,1048576);
  assert.equal(session.mtpDepth,3);
  assert.deepEqual(plan.expertMoves,[]);
  assert.equal(plan.availableBytes,328967692288);
  assert.equal(plan.devices.reduce((a,d)=>a+d.estimatedVramBytes,0),280649604384);
  assert.ok(plan.devices.every(d=>d.spareBytes>2*2**30));
  assert.equal(plan.layerCounts.reduce((a,b)=>a+b),36);
  const local=plan.devices.slice(1);
  const budgets=checkFlashBudget(local,info.workers,info.gpus,info.inventory,info.caps);
  assert.equal(budgets.size,10);
  const b60=local.find(d=>d.deviceId==='Vulkan3');
  assert.equal(b60.worker.backend,'sycl');
  assert.equal(b60.budgetBytes,23*2**30);
  assert.equal(b60.worker.expertIpc,false);
  for(const card of local) {
    const {env,w}=flashStageSpec(plan,session,card,info.workers,flashPins,'local');
    const ordinal=Number(card.deviceId.slice(6));
    // On Linux a HIP worker sees only its own card, as number 0.
    const own=w.backend==='hip'&&process.platform==='linux';
    assert.equal(env.MNB_DEVICE.split(',')[ordinal],String(own?0:w.index));
    assert.equal(env.HIP_VISIBLE_DEVICES,own?String(w.index):undefined);
    assert.equal(w.pci,card.pci);
    assert.equal(w.index,[2,1,0,0,5,4,3,2,1,0][ordinal]);
    assert.equal(env.MNB_HIP_EXPERT_MOVE,undefined);
  }
});

test('excluded loan cards need neither free memory nor a matching native device',()=>{
  const {probe,gpus,backends}=discovery();
  gpus[3].freeBytes=0;
  backends.find(b=>b.backend==='cuda').devices=[];
  const excludeDevices=['Vulkan2','Vulkan3'];
  const result=probe({excludeDevices});
  assert.deepEqual(result.snapshot.devices.map(d=>d.id),gpus.map(d=>d.id).filter(id=>!excludeDevices.includes(id)));
  assert.throws(()=>probe({devices:['Vulkan2'],excludeDevices}),/Conflicting/);
});

test('a missing B60 can be replaced by two local HIP moves on a fresh route',()=>{
  const input=fixture();
  input.sites[1].devices.splice(3,1);
  const {session,plan}=flashRoute(input,settings);
  assert.deepEqual(session.sites.map(s=>s.cards.length),[1,9]);
  assert.deepEqual(plan.expertMoves.map(m=>m.experts),[192,160]);
  assert.ok(plan.devices.every(d=>d.spareBytes>=512*2**20));
  input.sites[1].devices.pop();
  assert.equal(planFlashDistributed(input).fits,false);
});

test('B60 needs E211 and a matching G21 SYCL device at the same PCI address',()=>{
  const forced={devices:['Vulkan3']};
  for(const change of [
    ({gpus})=>gpus[3].type='IGPU',
    ({gpus})=>{gpus[3].name='Intel Arc Pro B60';gpus[3].pciId='8086:e222';},
    ({backends})=>backends[1].devices[0].arch='intel_gpu_bmg_g31',
    ({backends})=>backends[1].devices[0].deviceId='0000:99:00.0',
    ({backends})=>backends[1].devices[1].deviceId=backends[1].devices[0].deviceId
  ]) {
    const data=discovery();
    change(data);
    assert.throws(()=>data.probe(forced),/Unsupported|native device|native backend/);
  }
  assert.throws(()=>discovery().probe({devices:Array.from({length:flashMaxRemote+1},(_,i)=>'Vulkan'+i)}),/list/);
  const input=fixture();
  input.sites.push({id:'excess',devices:input.sites[1].devices.slice(0,3)});
  assert.throws(()=>planFlashDistributed(input),/remote GPUs/);
});
