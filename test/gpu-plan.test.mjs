import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gpuPlan,siteConfig} from '../tools/gpu-plan.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';

const example=async site=>JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const windows=await example('windows'),linux=await example('linux');

test('the full-window plan splits all routed weights and budgets each cache once',()=>{
  const plan=gpuPlan();
  const {windows:w,linux:l}=plan.sites;
  assert.equal(plan.context,1048576);
  assert.equal(plan.promptTokens,1048560);
  assert.equal(plan.reservedPositions,plan.context);
  assert.equal(plan.outputCap,16);
  assert.equal(plan.checkpoints,16384);
  assert.equal(plan.prefillRows,8);
  assert.equal(plan.prefillBatches,131070);
  assert.deepEqual([...w.routedBlocks,...l.routedBlocks],routed);
  assert.deepEqual(w.workers,[0,1]);
  assert.deepEqual(l.workers,[2,3]);
  assert.equal(w.weightFileBytes,1395221152+6458591168+6871085728+3530462432);
  assert.equal(l.weightFileBytes,6458591360+5653284992);
  assert.equal(w.targetStateBytes+l.targetStateBytes,10*2**30+32*2343168);
  assert.equal(w.headStateBytes,1.25*2**30);
  assert.equal(l.headStateBytes,0);
  for(const site of [w,l]) {
    assert.equal(site.estimatedWeightAndStateBytes,site.weightFileBytes+site.targetStateBytes+site.headStateBytes);
    assert.equal(site.remainingBeforeScratchBytes,32*2**30-site.estimatedWeightAndStateBytes);
  }
  assert.equal(w.oneScoreMatrixPerGraphBytes,3*2**29);
  assert.equal(l.oneScoreMatrixPerGraphBytes,2*2**29);
});

test('raw WAN estimates count the crossing frames and distinct telemetry tails, not loopback links',()=>{
  const p=gpuPlan(1000000);
  assert.equal(p.context,1048576);
  assert.equal(p.checkpoints,15625);
  assert.equal(p.prefillBatches,125000);
  assert.equal(p.wan.helloBytes,3*helloBytes);
  const {prefill,decodeAllAccepted,decodeAllRejected}=p.wan;
  const raw=segmentRowBytes*1000000;
  assert.equal(prefill.windowsToLinuxBytes,raw+125000*(16+2*16));
  assert.equal(prefill.linuxToWindowsBytes,raw+125000*(16+4*16));
  assert.equal(prefill.totalBytes,2*raw+125000*128);
  assert.deepEqual([decodeAllAccepted.rows,decodeAllAccepted.sweeps],[15,4]);
  assert.deepEqual([decodeAllRejected.rows,decodeAllRejected.sweeps],[54,15]);
  assert.equal(gpuPlan(4096).context,8192);
  assert.equal(gpuPlan(16384).context,32768);
  for(const n of [0,4097,'8192',1048561,1048576]) assert.throws(()=>gpuPlan(n),/prompt length/);
});

test('both examples bind the same site-local device indices, route, TLS identities and window',()=>{
  const win=siteConfig(windows),lin=siteConfig(linux);
  const workers=[...win.workers,...lin.workers];
  assert.deepEqual(win.devices,lin.devices);
  assert.deepEqual(win.devices,['Vulkan0','Vulkan0','Vulkan0','Vulkan0']);
  assert.equal(win.context,lin.context);
  assert.equal(win.context,1048576);
  assert.deepEqual(workers.map(w=>w.host),['127.0.0.1','127.0.0.1',linux.linuxHost,'127.0.0.1']);
  for(const [i,w] of workers.entries()) {
    const tls=i<2?windows.tls:linux.tls;
    assert.equal(w.index,i);
    assert.equal(w.port,18440+i);
    assert.equal(w.context,win.context);
    assert.equal(w.threads,2);
    assert.equal(w.codec,'raw');
    assert.equal(w.timeoutMs,600000);
    assert.equal(w.strictGpu,true);
    assert.equal(w.device,win.devices[i]);
    assert.equal(w.ca,join(tls,'ca.crt'));
    assert.equal(w.cert,join(tls,'w'+i+'.crt'));
    assert.equal(w.key,join(tls,'w'+i+'.key'));
    assert.equal(w.clientName,(i?'w'+(i-1):'coordinator')+'.moenet.test');
    const incoming=i?workers[i-1].next:win.peers[0];
    assert.equal(incoming.host,w.host);
    assert.equal(incoming.port,w.port);
    assert.equal(incoming.servername,'w'+i+'.moenet.test');
  }
  assert.equal(workers[3].returnHost,linux.linuxHost);
  assert.equal(workers[3].returnPort,18444);
  assert.equal(workers[3].returnClientName,'coordinator.moenet.test');
  assert.equal(win.peers[3].returnPort,workers[3].returnPort);
  assert.equal(win.peers[3].host,workers[3].returnHost);
  assert.equal(win.peers[3].servername,'w3.moenet.test');
  for(const i of [0,3]) {
    assert.equal(win.peers[i].key,join(windows.tls,'coordinator.key'));
    assert.equal(win.peers[i].cert,join(windows.tls,'coordinator.crt'));
  }
  const custom=siteConfig({...linux,linuxDevice:'Vulkan2',windowsDevice:'Vulkan1'},4096);
  assert.deepEqual(custom.devices,['Vulkan1','Vulkan1','Vulkan2','Vulkan2']);
  assert.equal(custom.context,8192);
  assert.ok(custom.workers.every(w=>w.device==='Vulkan2'&&w.context===8192));
});

test('invalid site configurations cannot substitute a CPU, public endpoint or plaintext path',()=>{
  for(const linuxHost of ['127.0.0.1','::1','::','fc::2','0.0.0.0','linux.example','203.0.113.9','172.32.1.2','100.128.1.1'])
    assert.throws(()=>siteConfig({...windows,linuxHost}),/private/);
  for(const linuxHost of ['172.17.5.10','192.168.1.4','100.72.0.2','fd10::2'])
    assert.equal(siteConfig({...linux,linuxHost}).workers[0].host,linuxHost);
  for(const linuxDevice of ['CPU','auto','Vulkan01','Vulkan4294967295',null])
    assert.throws(()=>siteConfig({...windows,linuxDevice}),/Vulkan/);
  for(const patch of [{site:'android'},{dir:null},{tls:''},{head:' '},{plaintextLoopback:true},{strictGpu:false}])
    assert.throws(()=>siteConfig({...windows,...patch}));
  assert.throws(()=>siteConfig({...linux,head:windows.head}));
});
