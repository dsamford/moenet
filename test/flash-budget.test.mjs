import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {enrolledFlashConfig,savedFlashLimits} from '../runtime/wan/flash-budget.mjs';
import {checkFlashBudget,flashInventory,flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {parseVramLimit} from '../runtime/wan/gpu-memory.mjs';
import {joinFlash} from '../tools/gpu-registration.mjs';

const GiB=2**30,bus='0000:0a:00.0';
const snapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
snapshot.sites[0].devices[0].pci=bus;
const options={manifestSha256:'1'.repeat(64),epoch:1};
const {plan,session}=flashRoute(snapshot,options);

test('an enrolled coordinator enforces the lower cap, including a native PCI match under a different Vulkan ordinal',()=>{
  const cfg={site:'coordinator',vramLimit:'auto'};
  assert.equal(enrolledFlashConfig(cfg,plan),cfg);
  const saved={Vulkan0:26*GiB,Vulkan3:24*GiB},bindings=[{id:'Vulkan3',pci:'00000000:0A:00.0'}];
  const active=enrolledFlashConfig(cfg,plan,saved,bindings);
  assert.deepEqual(parseVramLimit(active.vramLimit),{Vulkan0:24*GiB});
  assert.equal(cfg.vramLimit,'auto');
  const tighter=enrolledFlashConfig({...cfg,vramLimit:'Vulkan0=23.25GiB'},plan,saved,bindings);
  assert.deepEqual(parseVramLimit(tighter.vramLimit),{Vulkan0:23.25*GiB});
  assert.throws(()=>enrolledFlashConfig(cfg,plan,{Vulkan0:20*GiB}),/Replan Flash.*coordinator\/Vulkan0/);
  const gpu={id:'Vulkan0',deviceId:bus,type:'GPU',name:'NVIDIA GeForce RTX 5090',freeBytes:28*GiB,totalBytes:32*GiB};
  const inventory={backends:[{backend:'cuda',devices:[{...gpu,index:0,arch:'sm_120',paths:['matrix']}]}]};
  const probe=flashInventory(active,true,[gpu],inventory,'win32');
  const [card]=plan.devices;
  assert.equal(checkFlashBudget([card],probe.workers,[gpu],inventory,probe.caps).get(card.id),24*GiB);
});

test('a worker retains all local caps even when the coordinator has the same Vulkan IDs',()=>{
  const cfg={site:'lab',vramLimit:'Vulkan1=31GiB,Vulkan2=23GiB'};
  const active=enrolledFlashConfig(cfg,plan,{Vulkan0:16*GiB,Vulkan2:24*GiB,Vulkan15:1});
  assert.deepEqual(parseVramLimit(active.vramLimit),{Vulkan0:16*GiB,Vulkan1:31*GiB,Vulkan2:23*GiB});
  for(const bad of [null,[],{Vulkan0:0},{Vulkan1:1.2},{Vulkan2:'23GB'},{Vulkan01:1},{other:123}])
    assert.throws(()=>enrolledFlashConfig(cfg,plan,bad),/operator VRAM limits/);
});

test('an enrolled Flash worker reads its saved budget before dialing or loading',async t=>{
  const state=await mkdtemp(join(tmpdir(),'moenet-flash-cap-'));
  t.after(()=>rm(state,{recursive:true,force:true}));
  assert.deepEqual(await savedFlashLimits(state),{});
  const file=join(state,'vram.local.json');
  await writeFile(file,'{');
  await assert.rejects(savedFlashLimits(state),SyntaxError);
  await writeFile(file,JSON.stringify({Vulkan0:1}));
  await writeFile(join(state,'enrollment.json'),'{}');
  const config={site:'lab',coordinator:false,approvedFingerprint:session.fingerprint,vramLimit:'auto'};
  await assert.rejects(joinFlash({state,config,snapshot,options}),/Replan Flash.*lab\/Vulkan0/);
  assert.deepEqual(await savedFlashLimits(state),{Vulkan0:1});
});
