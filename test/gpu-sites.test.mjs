import {vulkanBinding} from '../runtime/wan/gpu-selftest.mjs';
import test from 'node:test';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {checkPrefill} from '../runtime/wan/decoder.mjs';
import {gpuPipeline} from '../runtime/wan/lanes.mjs';
import {maxContext} from '../runtime/wan/network.mjs';

test('GPU trials default to automatic pipeline depth and honor serial and bounded overrides',()=>{
  assert.equal(gpuPipeline(),gpuPipeline('auto'));
  for(const n of [1,2,5,8,16]) {
    assert.equal(gpuPipeline(n),n);
    assert.equal(gpuPipeline(String(n)),n);
  }
  for(const invalid of [null,'',0,1.5,'17','false',true]) assert.throws(()=>gpuPipeline(invalid),/depth/);
  // The peer's limit wins, whether the depth is explicit or automatic.
  assert.equal(gpuPipeline('auto'),16);
  for(const n of ['auto',16,'12']) assert.equal(gpuPipeline(n,8),8);
  assert.equal(gpuPipeline(undefined,8),8);
  assert.equal(gpuPipeline(undefined,128,16),128);
});
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gpuPlan,gpuRows,siteConfig} from '../tools/gpu-plan.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {describeSite,checkInventory,checkLayout,evidence,referenceFor,placementDevices} from '../tools/gpu-sites.mjs';
import {stageFixture} from '../tools/native-long.mjs';
import {chainHello,verifyHello,gpuHello,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {launch} from '../runtime/wan/transport.mjs';

const data=async name=>JSON.parse(await readFile(new URL('../results/'+name+'.json',import.meta.url)));
const example=async name=>JSON.parse(await readFile(new URL('../examples/gpu-'+name+'.json',import.meta.url)));
const single=await example('windows'),dual=await example('linux-2gpu');
const {layout}=await data('paired-direct');
const owners=layout.banks.map((b,i)=>({blocks:b.blocks,chain:true,compact:true,segment:true,context:1048576,
  strictGpu:true,device:i<2?'Vulkan0':'Vulkan1'}));

test('one million prompt tokens and the full window have distinct verified inputs',async()=>{
  for(const [n,sha] of [[1000000,'b33c7d4f3927993e7710979027bf2245af3ee1dd2181b40067f189e7d3c9e13c'],
    [1048560,'38fb54e1a3f2956faa43dbaeaa310688cfbcee56455f4a58f1a5f5cd9ce1ca10']]) {
    const f=await stageFixture(n);
    assert.equal(createHash('sha256').update(f.inputs.check).digest('hex'),sha);
    assert.equal(f.context,1048576);
    assert.equal(f.promptTokens+f.cap,gpuPlan(n).reservedPositions);
  }
});

test('strict chain does not accept an old worker, CPU, different adapter, or an interop process',()=>{
  const rates=Array(5).fill(1000);
  const hello=chainHello(layout,owners,rates);
  for(const [i,o] of owners.entries()) {
    verifyHello(hello,layout,i,o);
    assert.throws(()=>verifyHello(hello,layout,i,{...o,strictGpu:false}));
    assert.throws(()=>verifyHello(hello,layout,i,{...o,device:'Vulkan2'}));
    assert.throws(()=>launch(o,'',2,{interop:true}));
  }
  for(const patch of [{device:'CPU'},{strictGpu:false}])
    assert.throws(()=>chainHello(layout,[{...owners[0],...patch},...owners.slice(1)],rates));
  const frame=Buffer.alloc(24);
  frame.write('RDY2');
  frame.writeUInt32LE(7,4);
  frame.writeUInt32LE(1048576,8);
  frame.writeBigUInt64LE(2700000000n,16);
  assert.throws(()=>segmentReady(frame,owners[0]));
  frame.write('RDG3');
  assert.equal(segmentReady(frame,owners[0]).cpuProfile,'vulkan-strict-v1');
  assert.throws(()=>segmentReady(frame,{...owners[0],device:'CPU'}));
  assert.throws(()=>segmentReady(frame,{...owners[0],strictGpu:false}));
});

test('preflight rejects device substitutions and insufficient available memory',()=>{
  const plan=gpuPlan();
  for(const site of ['windows','linux']) {
    const cfg={site,windowsDevice:'Vulkan0',linuxDevices:['Vulkan0']};
    const entry={id:'Vulkan0',name:plan.sites[site].gpu,type:'GPU',freeBytes:30*2**30,totalBytes:32*2**30};
    const check=(patch,workers)=>checkInventory({kind:'moenet-vulkan-info-v1',devices:[{...entry,...patch}]},cfg,plan,workers);
    assert.equal(check({})[0].id,'Vulkan0');
    const privateGpu={deviceId:'0000:05:00.0',pciId:'10de:2c02',driverVersion:'611.00'};
    const native=[{id:entry.id,pci:privateGpu.deviceId,pciId:privateGpu.pciId,driverVersion:privateGpu.driverVersion}];
    assert.equal(check(privateGpu,native)[0].id,'Vulkan0');
    for(const change of [{deviceId:'0000:06:00.0'},{pciId:'10de:9999'},{driverVersion:'611.01'}])
      assert.throws(()=>check({...privateGpu,...change},native),/binding changed/);
    const tested={...privateGpu,vulkanDriver:'radv 26.1'};
    const vulkan=[{id:entry.id,expectedVulkan:vulkanBinding({...entry,...tested})}];
    assert.equal(check(tested,vulkan)[0].id,'Vulkan0');
    for(const change of [{deviceId:'0000:06:00.0'},{pciId:'10de:9999'},{name:'Other GPU'},
      {driverVersion:'611.01'},{vulkanDriver:'radv 26.2'}])
      assert.throws(()=>check({...tested,...change},vulkan),/Vulkan GPU binding changed/);
    for(const patch of [{type:'CPU'},{type:'IGPU'},{freeBytes:1024},{id:'Vulkan3'}])
      assert.throws(()=>check(patch));
  }
});

test('fixed roster budget probes check the local binding without disclosing it',async()=>{
  const plan=gpuPlan();
  for(const site of ['windows','linux']) {
    const config={site,windowsDevice:'Vulkan0',linuxDevices:['Vulkan0']};
    const gpu={id:'Vulkan0',name:plan.sites[site].gpu,type:'GPU',freeBytes:30*2**30,totalBytes:32*2**30,deviceId:'0000:05:00.0'};
    const read=async()=>({kind:'moenet-vulkan-info-v1',devices:[gpu]});
    for(const binding of [{pci:gpu.deviceId},{expectedVulkan:vulkanBinding(gpu)}]) {
      const probe=()=>placementDevices(config,[{id:gpu.id,...binding}],read);
      assert.doesNotMatch(JSON.stringify(await probe()),/0000:|deviceId|pci/);
      gpu.deviceId='0000:06:00.0';
      await assert.rejects(probe(),/binding changed/);
      gpu.deviceId='0000:05:00.0';
    }
  }
});

test('two Linux GPUs need separate physical IDs and enough memory on each device',()=>{
  const plan=gpuPlan(1048560,2);
  const devices=plan.sites.linux.gpus.map((budget,i)=>({
    id:'Vulkan'+i,name:'AMD Radeon AI PRO R9700',deviceId:'0000:0'+(i+1)+':00.0',type:'GPU',
    freeBytes:budget.estimatedWeightAndStateBytes+budget.oneScoreMatrixPerGraphBytes,totalBytes:32*2**30
  }));
  const check=entries=>checkInventory({kind:'moenet-vulkan-info-v1',devices:entries},dual,plan);
  assert.deepEqual(check(devices.toReversed()).map(g=>g.worker),[1,2]);
  assert.throws(()=>check(devices.slice(0,1)));
  for(const patch of [{deviceId:devices[0].deviceId},{deviceId:null},{freeBytes:devices[1].freeBytes-1},
    {type:'CPU'},{id:'Vulkan0'}]) assert.throws(()=>check([devices[0],{...devices[1],...patch}]));
});

test('grouped handshake verifies the stage, all device roles and all 28 ordered blocks',()=>{
  const one=siteConfig(single,1000000).owners,two=siteConfig(dual,1000000).owners;
  const full=siteConfig(single,1048560).owners;
  const hello=gpuHello(layout,one);
  assert.equal(hello.toString('ascii',0,4),'MNG1');
  verifyGpuHello(hello,layout,one);
  for(const group of [full,two,one.map(o=>({...o,context:32768})),
    one.with(1,{...one[1],device:'Vulkan2'})])
    assert.throws(()=>verifyGpuHello(hello,layout,group));
  for(const patch of [{device:'CPU'},{strictGpu:false},{index:1},{blocks:one[0].blocks.toReversed()},
    {segments:[1,0]},{codec:'adaptive'},{promptTokens:16384}])
    assert.throws(()=>gpuHello(layout,one.with(0,{...one[0],...patch})));
  assert.throws(()=>gpuHello(layout,two.with(2,{...two[2],device:two[1].device})));
  assert.throws(()=>verifyGpuHello(hello,{...layout,modelSha256:'0'.repeat(64)},one));
  assert.throws(()=>verifyHello(hello,layout,0,owners[0]));
  for(const i of [0,4,5,6,7,24,56,111]) {
    const bad=Buffer.from(hello);
    bad[i]^=1;
    assert.throws(()=>verifyGpuHello(bad,layout,one));
  }
  assert.throws(()=>launch(one[0],'a.gguf',2));
  assert.throws(()=>launch(one[0],'a.gguf',2,{secondModel:'a.gguf'}));
  assert.throws(()=>launch(two[1],'a.gguf',2,{secondModel:'b.gguf'}));
  const ready=Buffer.alloc(24);
  ready.write('RDG3');
  ready.writeUInt32LE(14,4);
  ready.writeUInt32LE(1048576,8);
  ready[14]=7;
  ready.writeBigUInt64LE(5400000000n,16);
  assert.equal(segmentReady(ready,one[0]).cacheBytes,5400000000);
  assert.throws(()=>segmentReady(ready,two[1]));
});

test('16 rows and deeper pipelines are agreed, bound in the handshake and never assumed',()=>{
  assert.equal(gpuRows(undefined,32768),16);
  assert.equal(gpuRows(undefined,maxContext),8);
  assert.equal(gpuRows('16',32768),16);
  assert.equal(gpuRows('auto',maxContext/2),16);
  assert.equal(gpuRows('auto',maxContext),8);
  for(const n of [undefined,'auto','16']) assert.equal(gpuRows(n,32768,8),8);
  for(const bad of ['12','0','two','']) assert.throws(()=>gpuRows(bad,32768),/8 or 16/);
  assert.throws(()=>gpuRows('16',maxContext),/allows 8/);

  const site=limits=>siteConfig(single,16384,16,{draftMode:'fixed',...limits}).owners;
  const old=site({rows:8}),wide=site({rows:16,depth:5}),deep=site({rows:8,depth:16}),both=site({rows:16,depth:16});
  assert.deepEqual(site(),wide);
  // Up to 8 and 8 the bytes are those of alpha.8, which checks all of them.
  const hello=gpuHello(layout,old);
  // Bytes 8 to 23 are the random session.
  assert.deepEqual(gpuHello(layout,site({rows:8,depth:8})).subarray(24),hello.subarray(24));
  assert.ok(hello.subarray(88).every(b=>b===0));
  assert.deepEqual([...gpuHello(layout,both).subarray(88,90)],[16,16]);
  const all=[old,wide,deep,both];
  for(const a of all) for(const b of all)
    if(a===b) verifyGpuHello(gpuHello(layout,a),layout,b);
    else assert.throws(()=>verifyGpuHello(gpuHello(layout,a),layout,b),/same --rows and --pipeline/);
  assert.throws(()=>gpuHello(layout,old.with(1,{...old[1],rows:16})));
  assert.throws(()=>siteConfig(single,1000000,16,{rows:16}),/allows 8/);

  // A native worker that ignored the row limit reports none.
  const ready=Buffer.alloc(24);
  ready.write('RDG3');
  ready.writeUInt32LE(14,4);
  ready.writeUInt32LE(32768,8);
  ready.writeBigUInt64LE(1024n,16);
  segmentReady(ready,old[1]);
  assert.throws(()=>segmentReady(ready,wide[1]),/Rebuild/);
  ready.writeUInt32LE(16<<8,12);
  segmentReady(ready,wide[1]);
  assert.throws(()=>segmentReady(ready,old[1]),/Rebuild/);

  // Attention scores double. Rows on the wire, weights and state do not change.
  const a=gpuPlan(16384,2,'iq2',undefined,16,8),b=gpuPlan(16384,2);
  assert.deepEqual([b.prefillRows,b.prefillBatches],[16,1024]);
  assert.equal(b.sites.windows.oneScoreMatrixPerGraphBytes,2*a.sites.windows.oneScoreMatrixPerGraphBytes);
  assert.equal(b.sites.windows.estimatedWeightAndStateBytes,a.sites.windows.estimatedWeightAndStateBytes);
});

test('the CLI validates and describes the requested batch shape before GPU admission',()=>{
  const cwd=fileURLToPath(new URL('../',import.meta.url));
  const describe=(tokens,rows,depth,draft)=>JSON.parse(execFileSync(process.execPath,[
    'tools/gpu-cli.mjs','describe','--config','examples/gpu-windows.json','--tokens',String(tokens),
    ...(rows?['--rows',rows]:[]),...(depth?['--pipeline',depth]:[]),...(draft?['--draft',draft]:[])],{cwd,encoding:'utf8'}));
  const defaults=describe(16384);
  assert.deepEqual([defaults.prefillRows,defaults.prefillBatches,defaults.pipeline,defaults.draftMode,defaults.maxDraft,
    defaults.draftPolicy,defaults.rollbackWindow],[16,1024,16,'fixed',4,'fixed-4',7]);
  assert.deepEqual(describe(16384,'16','16','fixed-4'),defaults);
  const adaptive=describe(16384,'16','5','adaptive');
  assert.deepEqual([adaptive.draftMode,adaptive.draftPolicy,adaptive.maxDraft,adaptive.rollbackWindow],['adaptive','wan-v1',7,7]);
  const legacy=describe(16384,'8','5','fixed');
  assert.deepEqual([legacy.prefillRows,legacy.draftMode,legacy.maxDraft],[8,'fixed',3]);
  const plan=describe(16384,'16','12');
  assert.deepEqual([plan.prefillRows,plan.prefillBatches,plan.pipeline],[16,1024,12]);
  const full=describe(1000000,'auto','auto');
  assert.deepEqual([full.prefillRows,full.prefillBatches,full.pipeline],[8,125000,16]);
  assert.throws(()=>siteConfig(single,16384,16,{depth:0}),/depth/);
  checkPrefill({},1,false,8); // An alpha.8 decoder omits batchRows.
  assert.throws(()=>checkPrefill({batchRows:16},1,false,8),/8 prompt rows/);
});

test('offline site descriptions show effective settings without exposing credential paths',()=>{
  for(const config of [single,dual]) {
    const summary=describeSite(config,16384);
    assert.deepEqual(summary.network,config.network);
    assert.equal(summary.roles.length,1+config.linuxDevices.length);
    assert.deepEqual(summary.roles.flatMap(r=>r.segments),[0,1,2,3]);
    assert.equal(JSON.stringify(summary).includes(config.tls),false);
    assert.equal(summary.context,32768);
  }
});

test('MXFP4 uses its own pinned split and requires a same-model CPU reference',async()=>{
  const model=gpuModel('mxfp4');
  const m=structuredClone(layout);
  delete m.devices;
  Object.assign(m,{modelBytes:model.bytes,modelSha256:model.sha256,
    spineBytes:model.files[0][0],spineSha256:model.files[0][1]});
  for(const [i,b] of m.banks.entries()){
    delete b.codec;
    delete b.chain;
    [b.bytes,b.sha256]=model.files[i+1];
  }
  checkLayout(m,undefined,'mxfp4');
  const mxOwners=siteConfig({...dual,profile:'mxfp4'},16384).owners;
  verifyGpuHello(gpuHello(m,mxOwners),m,mxOwners);
  assert.throws(()=>gpuHello(m,siteConfig(dual,16384).owners));
  assert.throws(()=>gpuHello(layout,mxOwners));
  assert.throws(()=>checkLayout(m));
  assert.throws(()=>checkLayout({...m,modelBytes:26760020512},undefined,'mxfp4'));
  m.banks[2].sha256=m.banks[3].sha256;
  assert.throws(()=>checkLayout(m,undefined,'mxfp4'));
  const fixture=await stageFixture(16384);
  const cpu=await data('native-stage-16384');
  assert.throws(()=>referenceFor(cpu,fixture,'mxfp4'),/incompatible/);
  const plan=gpuPlan(16384,2,'mxfp4');
  assert.equal(plan.modelSha256,model.sha256);
  assert.deepEqual(plan.wan,gpuPlan(16384,2).wan);
  assert.equal(plan.sites.windows.weightFileBytes,2380282368+12786216512+3530462432);
  assert.equal(plan.sites.linux.weightFileBytes,12720437568+12786216704*2);
  assert.deepEqual(describeSite({...dual,profile:'mxfp4'},16384).roles.map(w=>w.segments),[[0],[1],[2,3]]);
  assert.deepEqual(describeSite({...single,profile:'mxfp4'},16384).roles.map(w=>w.segments),[[0,1],[2,3]]);
  assert.throws(()=>gpuPlan(16384,2,'unknown'));
  const inventory={kind:'moenet-vulkan-info-v1',devices:[{type:'GPU',name:plan.sites.windows.gpu,
    id:single.windowsDevice,totalBytes:32*2**30,freeBytes:24*2**30}]};
  assert.equal(checkInventory(inventory,{...single,linuxDevices:dual.linuxDevices},plan).length,1);
  assert.throws(()=>checkInventory(inventory,single,gpuPlan(16384,1,'mxfp4')),/Insufficient/);
});

for(const config of [single,dual]) test('offline audit separates parity from coverage with '+config.linuxDevices.length+' Linux GPUs',async()=>{
  const {owners}=siteConfig(config,16384,16,{rows:8,draftMode:'fixed'});
  const record=await data('native-stage-16384'),fixture=await stageFixture(16384);
  const plan=gpuPlan(16384,config.linuxDevices.length,'iq2',undefined,16,8,'fixed');
  const ref=referenceFor(record,fixture);
  assert.throws(()=>referenceFor(record,{...fixture,promptTokens:1000000}));
  const m=structuredClone(layout);
  delete m.devices;
  for(const b of m.banks){delete b.codec;delete b.chain;}
  checkLayout(m);
  m.banks[2].sha256='0'.repeat(64);
  assert.throws(()=>checkLayout(m));
  const row=structuredClone(record.mixed);
  const batches=Array.from({length:2048},(_,i)=>[i*8,8]).concat(row.batches.slice(256));
  for(const step of row.steps) step.replay=0;
  row.network={groupPositions:batches.map(b=>b[0]),groupRows:batches.map(b=>b[1]),
    workers:owners.map(o=>({...o,calls:batches.length}))};
  const check=control=>evidence(row,fixture,plan,owners,control);
  const report=check();
  assert.equal(report.localParity,null);
  assert.deepEqual(report.coverage.flatMap(w=>w.segments),[0,1,2,3]);
  assert.equal(report.coverage.filter(w=>w.site==='windows').length,1);
  const last=row.network.workers.pop();
  assert.throws(()=>check(ref));
  row.network.workers.push(last);
  assert.equal(check(ref).localParity,true);
  // Rounded link values change hashes, so a float32 reference is no failure.
  const rounded=evidence(row,fixture,plan,owners,ref,undefined,'int8');
  assert.deepEqual([rounded.localParity,rounded.linkFormat,rounded.comparison.hashesComparable,rounded.comparison.tokensMatch],[null,'int8',false,true]);
  assert.match(rounded.comparison.reason,/different link format/);
  // Replays preserve the precision and return path independently of a
  // shared timing report. Both are needed when comparing target hashes.
  for(const returnHead of [false,true]) {
    const replayPlan=gpuPlan(16384,config.linuxDevices.length,'mxfp4',undefined,16,8,'adaptive',returnHead);
    const replaySite=siteConfig({...config,profile:'mxfp4'},16384,16,{rows:8,draftMode:'adaptive',returnHead});
    const replay={...row,k:'prefix-replay',diagnostic:{},network:{...row.network,
      workers:replaySite.owners.map(o=>({...o,calls:batches.length}))}};
    for(const format of [undefined,'bf16','int8']) {
      const forced=evidence(replay,fixture,replayPlan,replaySite.owners,null,'prefix-replay',format);
      assert.equal(forced.kind,'moenet-prefix-replay-v1');
      assert.deepEqual([forced.linkFormat,forced.returnMode],[format??'float32',returnHead?'head':'full']);
    }
  }
  row.prefixes[190][2]='b'.repeat(64);
  assert.equal(check(ref).localParity,false);
  // 16-row hashes are expected to differ, so tokens alone are compared.
  const wide=structuredClone(row),plan16=gpuPlan(16384,config.linuxDevices.length,'iq2',undefined,16,16,'fixed');
  const large=Array.from({length:1024},(_,i)=>[i*16,16]).concat(batches.slice(2048));
  Object.assign(wide.network,{groupPositions:large.map(b=>b[0]),groupRows:large.map(b=>b[1])});
  for(const w of wide.network.workers) w.calls=large.length;
  const owners16=siteConfig(config,16384,16,{rows:16,draftMode:'fixed'}).owners;
  assert.throws(()=>evidence(wide,fixture,plan16,owners,ref),/batch size/);
  const compare=()=>evidence(wide,fixture,plan16,owners16,ref);
  const compared=compare();
  assert.equal(compared.localParity,null);
  assert.equal(compared.comparison.equal,null);
  assert.equal(compared.comparison.firstPrefixTokenDifference,null);
  assert.equal(compared.comparison.tokensMatch,true); // hash drift only
  wide.prefixes[0][1]^=1;
  assert.equal(compare().comparison.firstPrefixTokenDifference,64);
  assert.equal(compare().comparison.tokensMatch,false);
  wide.prefixes[0][1]^=1;
  wide.tokens[0]^=1;
  wide.prefixes.at(-1)[1]=wide.tokens[0];
  const mismatch=compare();
  assert.equal(mismatch.localParity,null);
  assert.equal(mismatch.comparison.firstTokenDifference,0);
  assert.equal(mismatch.comparison.tokensMatch,false);
  assert.throws(()=>evidence(wide,fixture,plan,owners,ref));
  row.network.groupPositions[2048]--;
  assert.throws(()=>check(ref));
});
