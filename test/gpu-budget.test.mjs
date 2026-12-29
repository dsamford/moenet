import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rmdir,unlink,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {checkInventory,describeSite} from '../tools/gpu-sites.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {deviceMemory} from '../runtime/wan/gpu-memory.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {gpuHello} from '../runtime/wan/chain-protocol.mjs';
import {startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {routed} from '../runtime/wan/network.mjs';

const example=async site=>({...JSON.parse(await readFile(
  new URL('../examples/gpu-'+site+'-2gpu.json',import.meta.url),'utf8')),profile:'mxfp4'});
const windows=await example('windows'),linux=await example('linux');
const plan=gpuPlan(16384,2,'mxfp4');
const inventory=(site,...free)=>({kind:'moenet-vulkan-info-v1',devices:free.map((freeBytes,i)=>({
  type:'GPU',name:plan.sites[site].gpu,id:'Vulkan'+i,deviceId:'card-'+i,freeBytes,totalBytes:32*2**30
}))});

test('PCI-matched driver counters can only lower the available VRAM on their own card',async()=>{
  const info=inventory('windows',31*2**30);
  info.devices[0].deviceId='0000:01:00.0';
  const sample=await deviceMemory(info,{smi:async()=>'00000000:02:00.0, 1000\n00000000:01:00.0, 24000\n'});
  const [card]=checkInventory(sample,windows,plan);
  assert.equal(card.vulkanFreeBytes,31*2**30);
  assert.equal(card.memorySource,'vulkan+nvidia-smi');
  assert.equal(card.budgetBytes,24000*2**20);
  assert.equal(checkInventory(sample,{...windows,vramLimitBytes:{Vulkan0:23000000000}},plan)[0].budgetBytes,23000000000);
  for(const smi of [async()=>{throw Error('unavailable');},async()=>'0000:01:00.0, N/A',
    async()=>'0000:01:00.0, 1\n0000:01:00.0, 3',async()=>'0000:01:00.0, 33000']) {
    assert.equal((await deviceMemory(info,{smi})).devices[0].freeBytes,31*2**30);
  }
  const remote=inventory('linux',29*2**30,30*2**30);
  remote.devices[0].deviceId='0000:0A:00.0';
  remote.devices[1].deviceId='0000:0B:00.0';
  const read=async(bus,key)=>key==='total'?String(32*2**30):String((bus==='0000:0a:00.0'?9:1)*2**30);
  const amd=await deviceMemory(remote,{platform:'linux',read});
  assert.deepEqual(amd.devices.map(d=>d.freeBytes),[23*2**30,30*2**30]);
  assert.deepEqual(amd.devices.map(d=>d.memorySource),['vulkan+amdgpu','vulkan+amdgpu']);
});

test('a malformed plan cannot pass a VRAM check with an unknown estimate',()=>{
  const broken=structuredClone(plan);
  delete broken.sites.windows.gpus[0].estimatedVramBytes;
  assert.throws(()=>checkInventory(inventory('windows',32*2**30),windows,broken),/Invalid VRAM estimate/);
});

test('limits only accept local Vulkan keys and positive integer byte counts',()=>{
  for(const vramLimitBytes of [null,[],123,'auto',{Vulkan1:1024},{CPU:1024},{Vulkan00:1024},
    ...[null,'23',false,-1,0,1.5,NaN,Infinity,2**53].map(Vulkan0=>({Vulkan0}))]) {
    const config={...windows,vramLimitBytes};
    assert.throws(()=>siteConfig(config),/vramLimitBytes/);
    assert.throws(()=>checkInventory(inventory('windows',32*2**30),config,plan),/vramLimitBytes/);
  }
  assert.throws(()=>siteConfig({...linux,windowsDevice:'Vulkan2',vramLimitBytes:{Vulkan2:123}}),/vramLimitBytes/);
});

test('offline limits are local even with overlapping ordinals and do not change the shared route',()=>{
  const config={...windows,vramLimitBytes:{Vulkan0:23000000000}};
  const remote={...linux,vramLimitBytes:{Vulkan0:16000000000}};
  assert.deepEqual(siteConfig(config).owners,siteConfig(remote).owners);
  const short=describeSite(config,16384).roles,long=describeSite(config,1000000).roles;
  assert.equal(short[0].vramLimitBytes,23000000000);
  assert.ok(short[0].remainingUnderLimitBytes>0);
  assert.ok(long[0].remainingUnderLimitBytes<0);
  assert.equal(short[1].vramLimitBytes,undefined);
  assert.deepEqual(describeSite(remote,16384).roles.map(r=>r.vramLimitBytes),[undefined,16000000000,undefined]);
});

test('the Windows limit covers one copy each of the coordinator, head, shard, caches and score scratch',()=>{
  const [[spine],[bank]]=gpuModel('mxfp4').files;
  const expected=spine+mtp.bytes+bank+3*1280*plan.context+12*2910720+2*plan.context*16*16*4;
  assert.equal(plan.sites.windows.gpus[0].estimatedVramBytes,expected);
  const check=(free,limit)=>checkInventory(inventory('windows',free),limit===undefined?windows:
    {...windows,vramLimitBytes:{Vulkan0:limit}},plan)[0];
  for(const [free,limit,budget] of [[expected+7,undefined,expected+7],[expected+9,expected,expected],
    [expected+5,expected+10,expected+5],[expected+9,expected+4,expected+4]]) {
    const result=check(free,limit);
    assert.equal(result.freeBytes,free);
    assert.equal(result.vramLimitBytes,limit??null);
    assert.equal(result.budgetBytes,budget);
    assert.equal(result.estimatedVramBytes,expected);
    assert.equal(result.slackBytes,budget-expected);
    assert.equal(result.remainingAfterEstimate,result.slackBytes);
  }
  assert.throws(()=>check(expected+1024,expected-1),/Insufficient.*Vulkan0.*short by 1 byte/);
  assert.throws(()=>check(expected-1,expected+1024),/Insufficient.*Vulkan0.*short by 1 byte/);
});

test('Linux budgets follow the local card ID, independent of inventory order and spare memory elsewhere',()=>{
  const [a,b]=plan.sites.linux.gpus.map(g=>g.estimatedVramBytes);
  const info=inventory('linux',32*2**30,32*2**30);
  const config={...linux,linuxDevices:['Vulkan1','Vulkan0']};
  const check=Vulkan0=>checkInventory(info,{...config,vramLimitBytes:{Vulkan0}},plan);
  assert.deepEqual(check(b).map(g=>[g.id,g.estimatedVramBytes,g.budgetBytes,g.slackBytes]),
    [['Vulkan1',a,32*2**30,32*2**30-a],['Vulkan0',b,b,0]]);
  assert.throws(()=>check(b-1),/Insufficient.*Vulkan0/);
});

test('reported capacity is flagged as ambiguous and invalid memory evidence is refused',()=>{
  const info=inventory('windows',32*2**30);
  const check=()=>checkInventory(info,windows,plan)[0];
  assert.match(check().memoryWarning,/free VRAM equals total VRAM/);
  info.devices[0].freeBytes--;
  assert.equal(check().memoryWarning,undefined);
  const valid={...info.devices[0]};
  for(const patch of [{freeBytes:NaN},{freeBytes:Infinity},{totalBytes:2**53},{freeBytes:valid.totalBytes+1}]) {
    info.devices[0]={...valid,...patch};
    assert.throws(check,/Invalid reported GPU memory/);
  }
});

test('a drop in available memory during handshake stops the entire site before loading a worker',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-budget-')),files=[];
  t.after(async()=>{for(const path of files) await unlink(path);await rmdir(dir);});
  const hash=data=>createHash('sha256').update(data).digest('hex');
  const model=gpuModel('mxfp4');
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:hash('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:hash(String(i)),tensors:i===1?225:240});
    if(i) {await writeFile(join(dir,file),String(i));files.push(join(dir,file));}
  }
  const site=siteConfig(linux,16384),info=inventory('linux',32*2**30,32*2**30);
  checkInventory(info,linux,plan);
  site.beforeLaunch=async()=>checkInventory(info,linux,plan);
  const channel={socket:{destroy(){}},read:async()=>{
    info.devices[1].freeBytes=plan.sites.linux.gpus[1].estimatedVramBytes-1;
    return gpuHello(manifest,site.owners);
  }};
  const listener=await startGpuListener(manifest,site,dir,()=>assert.fail('worker started'),channel);
  await assert.rejects(listener.done,/Insufficient.*Vulkan1/);
});

test('head return moves two recurrent states, reserves the final GGUF and reduces downlink only',()=>{
  const run=mode=>gpuPlan(16384,2,'mxfp4',[9,9,10],4096,16,'adaptive',mode);
  const full=run(false),head=run(true);
  const last=p=>p.sites.linux.gpus.at(-1);
  assert.equal(last(head).weightFileBytes-last(full).weightFileBytes,311211040);
  assert.equal(last(head).targetStateBytes-last(full).targetStateBytes,5821440);
  assert.equal(full.sites.windows.targetStateBytes-head.sites.windows.targetStateBytes,5821440);
  assert.equal(full.sites.linux.gpus[0].estimatedVramBytes,head.sites.linux.gpus[0].estimatedVramBytes);
  assert.throws(()=>checkInventory(inventory('linux',30*2**30,last(full).estimatedVramBytes),linux,head),/Insufficient/);
  for(const k of ['prefill','decodeAllAccepted','decodeAllRejected']){
    const a=full.wan[k],b=head.wan[k];
    assert.equal(a.windowsToLinuxBytes,b.windowsToLinuxBytes);
    assert.equal(b.linuxToWindowsBytes,b.rows*12288+16*b.sweeps);
    assert.equal(a.totalBytes-b.totalBytes,b.rows*24576);
  }
  assert.throws(()=>gpuPlan(16384,2,'iq2',undefined,4096,16,'adaptive',true),/MXFP4/);
});
