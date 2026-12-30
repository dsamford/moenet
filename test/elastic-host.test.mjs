// Exercise real enrollment, mutual TLS, the local control socket and the
// resident reload handshake. All card inventories and GPU work are synthetic.
import test from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import fs,{mkdtemp,readFile,rm} from 'node:fs/promises';
import {syncBuiltinESMExports} from 'node:module';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {discoverLinuxGpus} from '../runtime/wan/gpu-discovery.mjs';
import {heldLayers} from '../runtime/wan/gpu-transfer.mjs';
import {layerIndex} from '../runtime/wan/layer-files.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {control,joinServer,startServer} from '../tools/gpu-registration.mjs';

const host='127.0.0.1',profile='mxfp4',gib=2**30,deadline=30000;
const sha256={worker:'a'.repeat(64),library:'b'.repeat(64)};
const types={
  hip:['AMD Radeon AI PRO R9700','1002:7551','gfx1201',32],
  sycl:['Intel Arc Pro B50','8086:e212','intel_gpu_bmg_g21',16],
  cuda:['NVIDIA GeForce RTX 4090','10de:2684','sm_89',24]
};
const cards=['hip','hip','hip','hip','sycl','sycl','cuda'];
const epochs=[[0,1],[0,1,2,3,4,5,6],[1,4,6]];
const names=i=>epochs[i].map(k=>'Vulkan'+k);
async function inventory(epoch,options) {
  const devices=cards.map((backend,i)=>{
    const [name,pciId,,total]=types[backend];
    // In the middle request the Windows budget fits at most seven layers
    // and each Linux budget fits three. Six Linux cards cannot fit the tail.
    const free=epochs[epoch].includes(i)?[29,7,14][epoch]:1;
    return {id:'Vulkan'+i,type:'GPU',name,pciId,deviceId:'0000:0'+(i+1)+':00.0',
      freeBytes:free*gib,totalBytes:total*gib};
  });
  const backends=Object.keys(types).map(backend=>({backend,devices:devices.filter((_,i)=>cards[i]===backend)
    .map(({deviceId,totalBytes,freeBytes},index)=>({index,deviceId,totalBytes,freeBytes,
      driver:'7',arch:types[backend][2],paths:['matrix','baseline']}))}));
  const found=await discoverLinuxGpus(options,{
    vulkan:async()=>({kind:'moenet-vulkan-info-v1',devices:devices.filter((_,i)=>epochs[epoch].includes(i)).toReversed()}),
    inventory:async()=>({kind:'moenet-native-info-v1',pciGuard:1,backends}),
    memory:async table=>table,files:async()=>sha256
  });
  assert.deepEqual(found.linuxDevices,names(epoch));
  return found;
}

async function freePort() {
  const socket=createServer();
  socket.listen(0,host);
  await once(socket,'listening');
  const {port}=socket.address();
  await new Promise(resolve=>socket.close(resolve));
  return port;
}

test('one enrolled host changes from two to seven to three native cards over the same cached TLS session',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-elastic-')),state=join(root,'server'),client=join(root,'worker');
  // Mock only the expected GGUF paths so heldLayers still checks names,
  // sizes and completeness without allocating two 51 GB caches on NTFS.
  const source=join(root,'source'),dest=join(root,'cache');
  const {layers}=layerIndex(profile),{lstat}=fs,sizes=new Map();
  for(const dir of [source,dest]) for(const {file,bytes} of layers) sizes.set(join(dir,file),bytes);
  const lookup=t.mock.method(fs,'lstat',async(path,...args)=>sizes.has(path)?
    {isFile:()=>true,size:sizes.get(path)}:lstat(path,...args));
  syncBuiltinESMExports();
  let server,epoch=0,transfers=0,disconnected;
  t.after(async()=>{
    lookup.mock.restore();
    syncBuiltinESMExports();
    await server?.close();
    await rm(root,{recursive:true,maxRetries:4,retryDelay:100});
  });
  const port=await freePort(),log=()=>{},checks=[],measured=new Set(),scans=[];
  const seen={windows:[],linux:[]},links={windows:new Set(),linux:new Set()};
  const prepareLayers=async(cfg,tail=false)=>{
    assert.equal(tail,cfg.site==='linux');
    assert.equal(cfg.dir,cfg.site==='linux'?dest:source);
    return {held:await heldLayers(cfg.dir,cfg.profile),verifyMs:1,
      async recheck(){checks.push(cfg.site);}};
  };
  const deny=async()=>assert.fail('Unexpected legacy segment cache or transfer');
  const transfer=async()=>{
    transfers++;
    return {transferredBytes:0,reusedBytes:0};
  };
  function capture(site,c) {
    assert.equal(c.socket.authorized,true);
    links[site].add(c.socket);
    assert.equal(c.layerFiles,true);
    assert.deepEqual(c.windowsWorkers,[]);
    assert.equal(c.returnMode,'head');
    assert.equal(c.pipeline,12);
    const chosen=c.choice.linuxDevices;
    assert.deepEqual(c.linuxDevices,chosen);
    if(site==='linux') assert.deepEqual(c.localPci,chosen.map(id=>'0000:0'+(Number(id.slice(6))+1)+':00.0'));
    const workers=site==='linux'?c.workers:c.peerWorkers;
    assert.deepEqual(workers.map(w=>w.id),chosen);
    assert.deepEqual(workers.map(w=>w.backend),chosen.map(id=>cards[Number(id.slice(6))]));
    assert.equal(c.layerCounts.length,chosen.length+1);
    assert.ok(c.layerCounts.every(n=>Number.isSafeInteger(n)&&n>0));
    assert.equal(c.layerCounts.reduce((a,b)=>a+b,0),28);
    seen[site].push({ids:[...chosen],counts:[...c.layerCounts]});
  }
  // Each card is tested once, before its first timing.
  const testLocal=async workers=>workers.map(w=>({...w,tested:'here'}));
  server=await startServer({state,bind:host,port,profile,backend:'native','model-dir':source},{
    log,testLocal,time:async()=>({ms8:0.8,ms16:1}),prepareLayers,sendLayer:transfer,prepare:deny,sendFiles:deny,
    resolveLocal:async()=>[{id:'Vulkan0',backend:'cuda',arch:'sm_120',driver:'7',path:'matrix',experts:'int8',sha256}],
    probe:async()=>[{id:'Vulkan0',freeBytes:19*gib,totalBytes:32*gib}],
    async run(args,c) {
      capture('windows',c);
      assert.equal(c.completed,epoch);
      assert.ok(c.placement.devices.every(d=>d.spareBytes>=0));
      // Its own time, not the median of the worker cards.
      assert.equal(c.placement.devices[0].layerMs,1);
      await send(c.socket,Buffer.from('go'));
      assert.equal(String(await c.read(2)),'ok');
      const next=await c.nextRequest(args.out);
      if(!next) return;
      await send(c.socket,Buffer.from('re'));
      assert.equal(await c.rebalance(),true);
      return {reload:true,next};
    }
  });
  const hooks={log,testLocal,prepareLayers,receiveLayer:transfer,prepare:deny,receiveFiles:deny,
    async discover(options){scans.push(epoch);return inventory(epoch,options);},
    async resolveLocal(){throw Error('Auto mode must bypass the fixed enrollment');},
    async probe(){throw Error('Auto mode must use the current inventory');},
    async time(worker){
      measured.add(worker.id);
      return {ms8:1,ms16:worker.backend==='hip'?1.1:1.2};
    },
    async run(args,c) {
      capture('linux',c);
      assert.equal(String(await c.read(2)),'go');
      await send(c.socket,Buffer.from('ok'));
      const signal=await c.read(2,true);
      if(!signal) return;
      assert.equal(String(signal),'re');
      assert.equal(await c.rebalance(),true);
      return {reload:true};
    }
  };
  async function wait(label,select) {
    const end=Date.now()+deadline;
    let last;
    while(Date.now()<end) {
      if(disconnected) throw disconnected;
      const list=await control(state,{command:'list'});
      const value=select(list);
      if(value) return value;
      last=list.workers[0]?.last;
      await pause(20);
    }
    assert.fail('No '+label+' received. Last worker status '+last);
  }
  const signup=joinServer({state:client,join:host,port,pin:server.pin,hostname:'elastic-lab',profile,
    'linux-devices':'Vulkan0,Vulkan1','sync-only':true,'model-dir':dest,layers:'1-28'},hooks);
  signup.catch(error=>{disconnected=error;});
  const {id}=await wait('approval',list=>list.pending[0]);
  await control(state,{command:'approve',id});
  await limit(signup,deadline);
  const member=async(status,requests)=>wait(status,list=>{
    assert.equal(list.pending.length,0);
    assert.equal(list.workers.length,1);
    const w=list.workers[0];
    assert.equal(w.id,id);
    assert.equal(w.hostname,'elastic-lab');
    if(status==='resident'&&w.status==='offline') assert.fail('Resident worker disconnected. '+w.last);
    return w.status===status&&(requests===undefined||w.requests===requests)?w:null;
  });
  await member('offline');
  const enrollment=join(client,'enrollment.json'),original=await readFile(enrollment,'utf8');
  assert.deepEqual(JSON.parse(original).request.linuxDevices,names(0));
  assert.equal(transfers,2);
  const options={state:client,profile,backend:'native',resident:true,tail:true,'model-dir':dest,
    'auto-gpus':true,'cache-only':true,'allow-inference':true};
  const missing=join(dest,layers[0].file);
  sizes.delete(missing);
  await assert.rejects(joinServer(options,hooks),/all 28 cached/);
  assert.equal(scans.length,0);
  sizes.set(missing,layers[0].bytes);
  const session=joinServer(options,hooks);
  session.catch(error=>{disconnected=error;});
  const ready=await member('ready');
  assert.equal(ready.transfer.layerFiles,true);
  // Its GPUs can change per request, so it never joins a session of three.
  assert.equal(ready.moreMachines,undefined);
  assert.equal(ready.transfer.mode,'cache-only');
  assert.equal(ready.transfer.coordinatorLayers,'1-28');
  assert.equal(ready.transfer.workerLayers,'1-28');
  assert.equal(ready.transfer.transferredBytes,0);
  for(epoch=0;epoch<epochs.length;epoch++) {
    await control(state,{command:'run',id,tokens:16384,outputTokens:4096,rows:16,pipeline:12,
      returnMode:'head',policy:'fixed-4',out:join(root,'out'+epoch+'.json')});
    const live=await member('resident',epoch+1);
    assert.equal(live.elastic,true);
    assert.ok(live.gpuWorkers.every(w=>w.tested==='here'));
    assert.deepEqual(live.available,names(epoch));
    assert.deepEqual(live.gpuWorkers.map(w=>w.id),live.activeDevices);
    assert.deepEqual(live.activeDevices,names(epoch));
    assert.deepEqual(seen.windows[epoch],{ids:live.activeDevices,counts:live.layerCounts});
    assert.deepEqual(seen.linux[epoch],seen.windows[epoch]);
    if(epoch) assert.equal(live.rebalance.reload,true);
    assert.equal(transfers,2);
  }
  await control(state,{command:'release',id});
  await limit(session,deadline);
  await member('offline');
  assert.equal(await readFile(enrollment,'utf8'),original);
  assert.equal(links.windows.size,1);
  assert.equal(links.linux.size,1);
  assert.deepEqual([...new Set(scans)],[0,1,2]);
  // Re-read available memory after unloading, before committing a new layout.
  for(const i of [1,2]) assert.ok(scans.filter(s=>s===i).length>=2);
  assert.deepEqual([...measured].sort(),names(1));
  for(const site of ['windows','linux']) assert.ok(checks.filter(s=>s===site).length>=2);
  assert.equal(transfers,2);
});
