import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gpuPlan,gpuDraftMode,gpuDraftSelection,siteConfig} from '../tools/gpu-plan.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import * as models from '../runtime/wan/gpu-model.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';

const example=async site=>JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
const windows=await example('windows'),linux=await example('linux');
const windows2=await example('windows-2gpu'),linux2=await example('linux-2gpu');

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
  assert.deepEqual(w.workers,[0]);
  assert.deepEqual(l.workers,[1]);
  assert.equal(w.weightFileBytes,1395221152+6458591168+6871085728+3530462432);
  assert.equal(l.weightFileBytes,6458591360+5653284992);
  assert.equal(w.targetStateBytes+l.targetStateBytes,10*2**30+32*2910720);
  assert.equal(w.headStateBytes,1.25*2**30);
  assert.equal(l.headStateBytes,0);
  for(const site of [w,l]) {
    assert.equal(site.gpus.length,1);
    assert.equal(site.estimatedWeightAndStateBytes,site.weightFileBytes+site.targetStateBytes+site.headStateBytes);
    assert.equal(site.remainingBeforeScratchBytes,32*2**30-site.estimatedWeightAndStateBytes);
    assert.equal(site.gpus[0].estimatedWeightAndStateBytes,site.estimatedWeightAndStateBytes);
  }
  assert.equal(w.oneScoreMatrixPerGraphBytes,3*2**29);
  assert.equal(l.oneScoreMatrixPerGraphBytes,2*2**29);
});

test('the second Linux GPU splits the two shard budgets without duplicating state',()=>{
  const base=gpuPlan().sites,dual=gpuPlan(1048560,2).sites;
  assert.deepEqual(dual.windows,base.windows);
  assert.deepEqual(dual.linux.workers,[1,2]);
  assert.equal(dual.linux.nominalVramBytes,64*2**30);
  assert.deepEqual(dual.linux.files,base.linux.files);
  for(const key of ['targetStateBytes','headStateBytes','weightFileBytes','oneScoreMatrixPerGraphBytes'])
    assert.equal(dual.linux[key],base.linux[key]);
  assert.deepEqual(dual.linux.gpus.map(g=>g.weightFileBytes),[6458591360,5653284992]);
  for(const g of dual.linux.gpus) {
    assert.deepEqual(g.segments,[g.index+1]);
    assert.equal(g.oneScoreMatrixPerGraphBytes,2**29);
    assert.equal(g.remainingBeforeScratchBytes,32*2**30-g.weightFileBytes-2.5*2**30-7*2910720);
  }
  for(const n of [0,3,1.5,'2']) assert.throws(()=>gpuPlan(4096,n),/one or two/);
});

test('one duplex WAN link carries one raw frame per direction independent of local GPU count',()=>{
  const p=gpuPlan(1000000);
  assert.equal(p.context,1048576);
  assert.equal(p.checkpoints,15625);
  assert.equal(p.prefillBatches,125000);
  assert.deepEqual(p.wan,gpuPlan(1000000,2).wan);
  assert.equal(p.wan.helloBytes,2*helloBytes);
  assert.equal(p.wan.crossingsPerSweep,2);
  assert.deepEqual(p.wan.links,['Windows -> Linux','Linux -> Windows']);
  const {prefill,decodeAllAccepted,decodeAllRejected}=p.wan;
  assert.equal(segmentRowBytes,36864);
  assert.deepEqual([prefill.rows,prefill.sweeps],[1000000,125000]);
  assert.deepEqual([decodeAllAccepted.rows,decodeAllAccepted.sweeps],[15,3]);
  assert.deepEqual([decodeAllRejected.rows,decodeAllRejected.sweeps],[65,15]);
  for(const frame of [prefill,decodeAllAccepted,decodeAllRejected]) {
    const bytes=frame.rows*segmentRowBytes+frame.sweeps*16;
    assert.equal(frame.windowsToLinuxBytes,bytes);
    assert.equal(frame.linuxToWindowsBytes,bytes);
    assert.equal(frame.totalBytes,2*bytes);
  }
  assert.equal(gpuPlan(4096).context,8192);
  assert.equal(gpuPlan(16384).context,32768);
  for(const n of [0,4097,'8192',1048561,1048576]) assert.throws(()=>gpuPlan(n),/prompt length/);
});

test('default GPU policy follows session capacity without overriding explicit requests',()=>{
  const four={draftMode:'adaptive',policy:'fixed-4',proposalLimit:4};
  const three={draftMode:'fixed',policy:undefined,proposalLimit:3};
  assert.deepEqual(gpuDraftSelection(),four);
  assert.deepEqual(gpuDraftSelection('fixed-4'),four);
  assert.deepEqual(gpuDraftSelection(undefined,{resident:'adaptive'}),four);
  assert.deepEqual(gpuDraftSelection(undefined,{resident:'fixed'}),three);
  assert.deepEqual(gpuDraftSelection(undefined,{supported:false}),three);
  assert.deepEqual(gpuDraftSelection('fixed'),three);
  assert.deepEqual(gpuDraftSelection('adaptive'),{draftMode:'adaptive',policy:undefined,proposalLimit:7});
  for(const policy of ['cost','history','marginal','prefix-replay','fixed-3','fixed-5','fixed-6','fixed-7'])
    assert.equal(gpuDraftSelection('adaptive',{policy}).policy,policy);
  assert.throws(()=>gpuDraftSelection('fixed-4',{supported:false}),/upgraded worker/);
  assert.throws(()=>gpuDraftSelection('fixed-4',{policy:'marginal'}),/one draft/);
});

test('GPU mode selection budgets the negotiated rollback depth on every recurrent layer',()=>{
  assert.equal(gpuDraftMode(), 'adaptive');
  assert.equal(gpuDraftMode(undefined,false),'fixed');
  assert.equal(gpuDraftMode('fixed',false),'fixed');
  assert.throws(()=>gpuDraftMode('adaptive',false),/upgraded worker/);
  for(const mode of ['auto','',null,3,true]) assert.throws(()=>gpuDraftMode(mode),/--draft/);
  const current=gpuPlan(16384,2,'mxfp4',[9,9,10],4096);
  const adaptive=gpuPlan(16384,2,'mxfp4',[9,9,10],4096,16,'adaptive');
  const fixed=gpuPlan(16384,2,'mxfp4',[9,9,10],4096,16,'fixed');
  assert.deepEqual(current,gpuPlan(16384,2,'mxfp4',[9,9,10],4096,16,'fixed-4'));
  assert.deepEqual(current.sites,adaptive.sites);
  assert.deepEqual([current.draftPolicy,current.proposalLimit,current.maxDraft,current.prefillRows,current.wan.decodeAllAccepted.sweeps],
    ['fixed-4',4,7,16,819]);
  assert.deepEqual([adaptive.draftMode,adaptive.maxDraft,adaptive.wan.decodeAllAccepted.sweeps],['adaptive',7,512]);
  assert.deepEqual([fixed.draftMode,fixed.maxDraft,fixed.prefillRows,fixed.wan.decodeAllAccepted.sweeps],
    ['fixed',3,16,1024]);
  const state=p=>p.sites.windows.targetStateBytes+p.sites.linux.targetStateBytes;
  assert.equal(state(current)-state(fixed),32*141888*4);
  assert.deepEqual(current.wan.prefill,fixed.wan.prefill);
  assert.throws(()=>siteConfig(windows2,16384,4096,{draftMode:'wrong'}),/--draft/);
  assert.throws(()=>gpuPlan(16384,2,'mxfp4',undefined,4096,16,'wrong'),/--draft/);
});

test('each site has one TLS endpoint and its local workers have no networking or credentials',()=>{
  for(const [wConfig,lConfig] of [[windows,linux],[windows2,linux2]]) {
    const win=siteConfig(wConfig),lin=siteConfig(lConfig);
    const workers=[...win.workers,...lin.workers];
    const count=lConfig.linuxDevices.length;
    const plan=gpuPlan(1048560,count);
    assert.deepEqual(wConfig.network,lConfig.network);
    assert.equal(win.workers.length,1);
    assert.equal(lin.workers.length,count);
    assert.deepEqual(win.owners,lin.owners);
    assert.deepEqual(workers,win.owners);
    assert.deepEqual(win.devices,['Vulkan0',...lConfig.linuxDevices]);
    assert.deepEqual(win.owners.map(o=>o.segments),count===1?[[0,1],[2,3]]:[[0,1],[2],[3]]);
    assert.deepEqual(win.owners.flatMap(o=>o.blocks),routed);
    const cards=[...plan.sites.windows.gpus,...plan.sites.linux.gpus];
    for(const [i,w] of workers.entries()) {
      assert.deepEqual(w,{index:i,segments:cards[i].segments,blocks:cards[i].routedBlocks,
        device:win.devices[i],chain:true,compact:true,segment:true,strictGpu:true,context:1048576,promptTokens:1048560,maxDraft:7});
    }
    const credentials=(tls,role)=>({ca:join(tls,'ca.crt'),key:join(tls,role+'.key'),cert:join(tls,role+'.crt')});
    assert.deepEqual(lin.endpoint,{...lConfig.network.linux.bind,...credentials(lConfig.tls,'linux'),
      timeoutMs:600000,clientName:'coordinator.moenet.test'});
    assert.deepEqual(win.endpoint,{...wConfig.network.linux.advertise,...credentials(wConfig.tls,'coordinator'),
      timeoutMs:600000,servername:'linux.moenet.test',...(count===2?{localAddress:'0.0.0.0',localPort:0}:{})});
  }
});

test('Windows source, Linux bind, advertised dial address and TLS identity are independent',()=>{
  const network={
    windows:{bind:{host:'2001:db8::1',port:2501}},
    linux:{bind:{host:'::',port:2502},advertise:{host:'offsite.example.org',port:3502}}
  };
  const opts={network,windowsDevice:'Vulkan2',linuxDevices:['Vulkan1','Vulkan3']};
  const win=siteConfig({...windows2,...opts},4096),lin=siteConfig({...linux2,...opts},4096);
  assert.deepEqual(win.devices,['Vulkan2','Vulkan1','Vulkan3']);
  assert.deepEqual([...win.workers,...lin.workers].map(w=>w.device),win.devices);
  assert.ok(win.owners.every(o=>o.promptTokens===4096&&o.context===8192));
  assert.equal(lin.endpoint.host,'::');
  assert.equal(lin.endpoint.port,2502);
  assert.equal(win.endpoint.host,'offsite.example.org');
  assert.equal(win.endpoint.port,3502);
  assert.equal(win.endpoint.localAddress,'2001:db8::1');
  assert.equal(win.endpoint.localPort,2501);
  assert.equal(win.endpoint.servername,'linux.moenet.test');
  delete network.windows;
  for(const host of ['2001:db8::2','203.0.113.2','gpu-lab','gpu.example.org.']) {
    network.linux.advertise.host=host;
    assert.equal(siteConfig({...windows2,network}).endpoint.host,host);
  }
  assert.equal(siteConfig({...windows2,network}).endpoint.localPort,undefined);
});

test('invalid GPU site options and extra listeners fail before startup',()=>{
  for(const linuxDevices of ['Vulkan1',[],['CPU'],['auto'],['Vulkan01'],['Vulkan4294967295'],[null],
    ['Vulkan1','Vulkan1'],['Vulkan1','Vulkan2','Vulkan3']])
    assert.throws(()=>siteConfig({...windows,linuxDevices}));
  for(const patch of [{site:'android'},{dir:null},{tls:''},{head:' '},{plaintextLoopback:true},{strictGpu:false},
    {windowsDevice:'CPU'},{linuxHost:'10.0.0.1'},{linuxDevice:'Vulkan1'},{network:null},{network:{}}])
    assert.throws(()=>siteConfig({...windows,...patch}));
  assert.throws(()=>siteConfig({...linux,head:windows.head}));
  const invalid=patch=>assert.throws(()=>siteConfig({...windows,network:{...windows.network,...patch}}));
  invalid({return:windows.network.linux});
  invalid({linuxNext:windows.network.linux});
  invalid({windows:windows.network.linux});
  invalid({windows:{bind:{host:'localhost',port:0}}});
  for(const port of [-1,65536,0.5,'0',null,undefined]) invalid({windows:{bind:{host:'0.0.0.0',port}}});
  const invalidLinux=patch=>invalid({linux:{...windows.network.linux,...patch}});
  for(const host of ['::','0:0:0:0:0:0:0:0','0.0.0.0','::ffff:0.0.0.0','*','fe80::1%eth0',
    'host/path','https://linux.example','host:9000','[::1]','linux@home','bad..name','-bad','bad-.org',
    'a'.repeat(64),'999.10.10.10','0x0','host name',null])
    invalidLinux({advertise:{host,port:9000}});
  invalidLinux({bind:{host:'localhost',port:9000}});
  invalidLinux({extra:true});
  for(const key of ['bind','advertise']) for(const port of [0,65536,0.5,'9000',null,undefined])
    invalidLinux({[key]:{host:'127.0.0.1',port}});
});

test('every live split gives each GPU and each site consecutive routed layers',()=>{
  // Alpha.11 predates the exported profile list.
  for(const profile of models.gpuProfiles??['iq2','mxfp4']) for(const count of [1,2]) {
    let splits=0;
    const fixed=count===1||profile==='iq2';
    for(let w=1;w<28;w++) for(let n=1;n<=(count===1?1:27-w);n++) {
      const counts=count===1?[w,28-w]:[w,n,28-w-n];
      const layout=()=>models.gpuLayout(count,profile,counts);
      if(fixed?w!==14:w>14) {
        assert.throws(layout,/cached Windows and Linux shard assignments/);
        continue;
      }
      // A worker touching both the first and last seven-layer shards needs four files.
      if(w<7&&(w+n<7||w+n>21)) {
        assert.throws(layout,/more than three GGUF files/);
        continue;
      }
      const parts=layout();
      assert.deepEqual(parts.map(g=>g.blocks.length),counts);
      assert.deepEqual(parts.flatMap(g=>g.blocks),routed);
      splits++;
    }
    assert.equal(splits,count===1?1:fixed?13:222,profile+' with '+count+' Linux GPUs');
  }
});
