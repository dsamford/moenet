import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {gpuHello} from '../runtime/wan/chain-protocol.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashRoute,flashStageSpec} from '../runtime/wan/flash-runtime.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {launch} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';

const snapshot=async name=>JSON.parse(await readFile(new URL('../examples/'+name+'.json',import.meta.url)));
const windowEnv=env=>[env.MOENET_PREFILL_WINDOW_ROWS,env.MOENET_PREFILL_SPARE_BYTES];
const sha=x=>createHash('sha256').update(x).digest('hex');

test('Nano negotiates the wire depth and binds the guarded local spare by device and worker at launch',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-window-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const profile='mxfp4',model=gpuModel(profile);
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),
    banks:[0,1,2,3].map(i=>({file:'segment-'+i+'.gguf',blocks:routed.slice(i*7,i*7+7),
      bytes:1,sha256:sha(String(i)),tensors:i===1?225:240}))};
  for(const [i,b] of manifest.banks.entries()) await writeFile(join(dir,b.file),String(i));
  const config=await snapshot('gpu-linux-2gpu');
  const launched=[];
  t.mock.method(childProcess,'spawn',(_exe,_args,{env})=>{
    launched.push(windowEnv(env));
    throw Error('launch captured');
  });
  function open(owner,file,threads,options) {
    assert.throws(()=>launch(owner,file,threads,options),/launch captured/);
    return {ready(){},close(){}};
  }
  async function run(pipeline,prefill) {
    const site=siteConfig({...config,profile,layerCounts:[7,10,11]},16384,16,{rows:8,draftMode:'fixed',depth:pipeline});
    const [a,b]=site.workers;
    site.natives=Object.fromEntries(site.workers.map(({device:id})=>[id,{id,backend:'cuda',path:'matrix',slots:'0'}]));
    site.beforeLaunch=async()=>[
      {id:b.device,worker:a.index,slackBytes:222}, // stale ordinal
      {id:a.device,worker:a.index,slackBytes:123456}
    ];
    const hello=gpuHello(manifest,site.owners);
    const channel={pipeline,prefill,slackBytes:999999,read:async n=>n===hello.length?hello:null,
      socket:{write:(b,done)=>{assert.deepEqual(b,hello);done();},destroy(){}}};
    const listener=await startGpuListener(manifest,site,dir,open,channel);
    try {await listener.done;}
    finally {await listener.close();}
    return launched.splice(0);
  }
  assert.deepEqual(await run(5,undefined),[[undefined,undefined],[undefined,undefined]]);
  assert.deepEqual(await run(5,1),[['40','123456'],['40','0']]);
  assert.deepEqual(await run(128,1),[['1024','123456'],['1024','0']]);
});

test('Flash retains the local launch cap and the split reserve before permitting extra native scratch',async()=>{
  const {plan,session}=flashRoute(await snapshot('flash-workers'),{epoch:8,manifestSha256:'f'.repeat(64)});
  const lab=plan.devices.filter(d=>d.site==='lab');
  const workers=lab.map((d,i)=>({id:d.deviceId,index:i,backend:d.worker.backend,arch:d.worker.arch,
    path:'matrix',slots:String(i),pci:'0000:0'+i+':00.0'}));
  const env=(d,available,s={...session,prefill:1,pipeline:128})=>
    windowEnv(flashStageSpec(plan,s,d,workers,flashPins,'local',2,available).env);
  for(const d of [lab.find(d=>d.ipcBytes),lab.find(d=>!d.ipcBytes)]) {
    const reserve=d.estimatedVramBytes+(d.ipcBytes?512*2**20:0);
    const spare=d.budgetBytes-reserve;
    assert.ok(spare>=0);
    assert.deepEqual(env(d,d.budgetBytes,session),[undefined,undefined]);
    assert.deepEqual(env(d,undefined),['1024','0']);
    assert.deepEqual(env(d,reserve),['1024','0']);
    assert.deepEqual(env(d,reserve+Math.floor(spare/2)),['1024',String(Math.floor(spare/2))]);
    assert.deepEqual(env(d,d.budgetBytes+1000),['1024',String(spare)]);
  }
});
