import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {addCudaCards,gpuInventory,listGpus} from '../runtime/wan/gpu-list.mjs';
import {deviceMemory} from '../runtime/wan/gpu-memory.mjs';
import {resolveWorkers} from '../runtime/wan/gpu-native.mjs';
import {checkInventory} from '../tools/gpu-sites.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';

const gib=2**30,kind='moenet-vulkan-info-v1';
const rtx={id:'Vulkan0',name:'NVIDIA GeForce RTX 5090',type:'GPU',deviceId:'0000:01:00.0',freeBytes:30*gib,totalBytes:32*gib};
const igpu={id:'Vulkan1',name:'AMD Radeon Graphics',type:'IGPU',deviceId:'0000:0a:00.0',freeBytes:8*gib,totalBytes:8*gib};
const p40=(index,bus)=>({index,library:'cuda_legacy',name:'Tesla P40',arch:'sm_61',driver:'CUDA 13.0',paths:['dot','baseline'],deviceId:'0000:'+bus+':00.0',freeBytes:23*gib,totalBytes:24*gib});
const native=(...devices)=>async()=>({kind:'moenet-native-info-v1',backends:[{backend:'hip',error:'missing',devices:[]},{backend:'cuda',error:null,devices}]});
const line=(bus,chip='0x1B3810DE')=>'00000000:'+bus+':00.0, 22000, '+chip+', 582.70';
const smi=(...lines)=>async()=>lines.join('\r\n')+'\r\n';
const files=async()=>({worker:'a'.repeat(64),library:'b'.repeat(64)});

test('cards that only CUDA sees get the next free names in PCI order',async()=>{
  const table={kind,devices:[rtx,igpu]};
  const {devices}=await addCudaCards(table,{},{smi:smi(line('05'),line('01','0x2B8510DE'),line('03')),native:native(p40(1,'05'),p40(2,'03'))});
  assert.deepEqual(devices.map(d=>[d.id,d.deviceId,Boolean(d.noVulkan)]),[['Vulkan0','0000:01:00.0',false],['Vulkan1','0000:0a:00.0',false],['Vulkan2','0000:03:00.0',true],['Vulkan3','0000:05:00.0',true]]);
  // The driver's counters and the PCI ID come from nvidia-smi, and the worker needs no Vulkan number of the card.
  const seen=(await deviceMemory({kind,devices},{smi:smi(line('03'),line('05')),platform:'win32'})).devices;
  assert.deepEqual([seen[2].pciId,seen[2].freeBytes,seen[2].memorySource],['10de:1b38',22000*2**20,'cuda+nvidia-smi']);
  const site={site:'linux',profile:'mxfp4',linuxDevices:['Vulkan3'],backend:'native'};
  const [worker]=await resolveWorkers(site,async()=>seen,{inventory:native(p40(1,'05'),p40(2,'03')),files});
  assert.deepEqual([worker.library,worker.index,worker.path,worker.slots],['cuda_legacy',1,'dot','65535,65535,65535,1']);
});

test('a PC whose NVIDIA cards all have Vulkan starts no native program, and a failure changes nothing',async()=>{
  const table={kind,devices:[rtx]},never=async()=>assert.fail('started');
  assert.equal(await addCudaCards(table,{},{smi:smi(line('01','0x2B8510DE')),native:never}),table);
  assert.equal(await addCudaCards(table,{},{smi:async()=>{throw Error('no nvidia-smi');},native:never}),table);
  assert.equal(await addCudaCards(table,{},{smi:smi(line('03')),native:async()=>{throw Error('no worker');}}),table);
  assert.deepEqual((await addCudaCards(table,{},{smi:smi(line('03')),native:native()})).devices,[rtx]);
  assert.deepEqual((await addCudaCards(table,{},{smi:smi(line('03')),native:native(p40(0,'03'),p40(1,'03'))})).devices,[rtx]); // ambiguous
  const stopped=AbortSignal.abort(Error('stop'));
  await assert.rejects(addCudaCards(table,{signal:stopped},{smi:smi(line('03')),native:async()=>{throw Error('aborted');}}),/stop/);
});

test('the list works without any Vulkan card on Windows, and stays as it was elsewhere',{skip:process.platform==='win32'},async t=>{
  const bin=await mkdtemp(join(tmpdir(),'moenet-cuda-list-'));
  t.after(()=>rm(bin,{recursive:true,maxRetries:3}));
  for(const name of ['moenet-vulkan-info','moenet-vulkan-info.exe'])
    await writeFile(join(bin,name),'#!/bin/sh\necho \'{"kind":"'+kind+'","devices":[]}\'\nexit 2\n',{mode:0o755});
  const tools={smi:smi(line('03')),native:native(p40(0,'03'))};
  assert.deepEqual((await listGpus({bin,platform:'win32'},tools)).devices.map(d=>[d.id,d.name]),[['Vulkan0','Tesla P40']]);
  assert.deepEqual((await gpuInventory({bin,platform:'win32'},tools)).devices.length,1);
  await assert.rejects(listGpus({bin,platform:'win32'},{...tools,native:native()}),e=>e.code===2);
  await assert.rejects(listGpus({bin,platform:'linux'},tools),e=>e.code===2);
  assert.deepEqual((await listGpus({bin,platform:'linux',integrated:true},tools)).devices,[]);
});

test('such a card is a native worker only',()=>{
  const card={...rtx,name:'Tesla P40',pciId:'10de:1b38',noVulkan:true};
  const plan=gpuPlan(16384,1,'mxfp4',[14,14],4096,16,'adaptive',true,[true,true]);
  const check=config=>checkInventory({kind,devices:[card]},{profile:'mxfp4',windowsDevice:'Vulkan0',linuxDevices:['Vulkan0'],...config},plan);
  assert.equal(check({site:'linux',backend:'native'})[0].card,'Tesla P40');
  assert.throws(()=>check({site:'linux'}),/visible to CUDA but not to Vulkan.*--backend native/);
  assert.throws(()=>check({site:'windows',backend:'native'}),/cannot be the coordinator/);
});
