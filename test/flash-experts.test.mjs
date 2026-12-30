import test from 'node:test';
import assert from 'node:assert/strict';
import {fork} from 'node:child_process';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {flashRouted,flashFiles,flashRevision,flashLicense,flashId,flashLayerBytes} from '../runtime/wan/flash-model.mjs';
import {expertMatrixBytes,flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {planFlashDistributed} from '../runtime/wan/flash-placement.mjs';
import {referenceFlashExpert,referenceFlashEvaluator} from '../runtime/wan/flash-expert-reference.mjs';
import {checkFlashManifest,expertIpc,expertRanges,flashRoutes,flashMoveEnv,openFlashExperts,
  readFlashExpert,runFlashExperts} from '../runtime/wan/flash-experts.mjs';

const snapshot=JSON.parse(readFileSync(new URL('../examples/flash-workers.json',import.meta.url)));
const plan=planFlashDistributed(snapshot);
const {layer,firstExpert,from,to}=plan.expertMoves[0];
const D=1536;

function fixture() {
  const sha256='a'.repeat(64);
  const entry=({headerBytes,headerSha256,upOffset,downOffset,...e})=>({...e,sha256});
  return {kind:'moenet-flash-layout-v1',profile:flashId,revision:flashRevision,sources:flashFiles,
    license:{...flashLicense,file:'MISTRAL-LICENSE.md'},mtp:flashPins.mtp,
    spine:entry(flashPins.spine),tail:entry(flashPins.tail),layers:flashPins.layers.map(entry),
    outputBytes:243491802050};
}

test('the validated Flash directory pins all 36 layer offsets including cross-shard block 24',async t=>{
  assert.equal(expertMatrixBytes,5849088);
  for(const [i,p] of flashPins.layers.entries()) {
    assert.equal(p.layer,i+1);
    assert.equal(p.routed,flashRouted[i]);
    assert.equal(p.payload,flashLayerBytes[i]);
    assert.equal(p.bytes,p.headerBytes+p.payload);
    assert.equal(p.upOffset,p.headerBytes);
    assert.equal(p.downOffset,p.upOffset+512*expertMatrixBytes);
    assert.ok(p.downOffset+512*expertMatrixBytes<=p.bytes);
  }
  const m=fixture();
  assert.equal(checkFlashManifest(m),m);
  for(const change of [m=>m.layers[0].file='../layer',m=>m.layers[0].blocks[0]++,
    m=>m.layers[0].sha256='bad',m=>m.layers[0].upOffset=0,m=>m.mtp.sha256='b'.repeat(64),
    m=>m.license.file='other',m=>m.sources[0].bytes++,m=>m.layers.pop(),m=>m.outputBytes++]) {
    const bad=structuredClone(m);
    change(bad);
    assert.throws(()=>checkFlashManifest(bad));
  }
  const dir=await mkdtemp(join(tmpdir(),'moenet-flash-bank-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  await writeFile(join(dir,m.layers[layer-1].file),'truncated fixture');
  await assert.rejects(openFlashExperts({dir,manifest:m,plan,layer,device:to}),/layer size/);
  await assert.rejects(openFlashExperts({dir,manifest:m,plan,layer,device:'not-enrolled'}),/assigned/);
});

test('absolute GGUF slice reads handle short reads above 4 GiB without aliasing adjacent experts',async()=>{
  const p=flashPins.layers[16],positions=[];
  assert.equal(p.routed,24);
  const fd={async read(buffer,offset,count,position) {
    positions.push(position);
    const bytesRead=Math.min(count,4000000);
    buffer.fill(position>=p.downOffset?2:1,offset,offset+bytesRead);
    return {bytesRead};
  }};
  const {up,down}=await readFlashExpert(fd,17,511);
  const a=p.upOffset+511*expertMatrixBytes,b=p.downOffset+511*expertMatrixBytes;
  assert.ok(b>2**32);
  assert.deepEqual(positions,[a,a+4000000,b,b+4000000]);
  assert.equal(up.length,expertMatrixBytes);
  assert.equal(down.length,expertMatrixBytes);
  assert.equal(up.at(-1),1);
  assert.equal(down.at(-1),2);
  await assert.rejects(readFlashExpert({read:async()=>({bytesRead:0})},17,511),/Truncated/);
  await assert.rejects(readFlashExpert(fd,17,512),/expert ID/);
  await assert.rejects(readFlashExpert(fd,0,0),/layer/);
});

test('estimated 1M+MTP moves partition each GGUF pair once, only within the assigned host',()=>{
  assert.ok(plan.fits&&plan.mtp&&!plan.executionEnabled);
  const ranges=expertRanges(plan,layer);
  assert.equal(ranges[0].device,from);
  assert.equal(ranges[1].device,to);
  assert.equal(ranges[1].firstExpert,firstExpert);
  assert.equal(ranges[0].upOffset+ranges[0].matrixBytes,ranges[1].upOffset);
  assert.equal(ranges[0].downOffset+ranges[0].matrixBytes,ranges[1].downOffset);
  assert.equal(ranges[1].upOffset+ranges[1].matrixBytes,ranges[0].downOffset);
  for(const p of flashPins.layers)
    assert.equal(expertRanges(plan,p.layer).reduce((n,r)=>n+r.experts,0),512);
  for(const change of [m=>m.to='worker-a/Vulkan0',m=>m.firstExpert++,m=>m.to=from,
    m=>m.bytes--,m=>m.experts--,m=>m.layer=0,m=>m.site='invalid']) {
    const p=structuredClone(plan);
    change(p.expertMoves[0]);
    assert.throws(()=>expertRanges(p,layer),/move/);
  }
  assert.throws(()=>expertRanges({...plan,expertMoves:[...plan.expertMoves,...plan.expertMoves]},layer),/move/);
  for(const change of [d=>d.expertIpc=false,d=>d.worker.backend='cuda',d=>d.worker.arch='unknown']) {
    const p=structuredClone(plan);
    change(p.devices.find(d=>d.id===to));
    assert.throws(()=>expertRanges(p,layer),/move/);
  }
  assert.throws(()=>expertRanges({...plan,fits:false},layer),/feasible/);
});

test('HIP launch resolves qualified IDs through local PCI mappings, never Vulkan ordinals',()=>{
  const workers=[{id:'Vulkan3',backend:'hip',path:'matrix',arch:'gfx1201',index:1,pci:'0000:01:00.0'},
    {id:'Vulkan6',backend:'hip',path:'matrix',arch:'gfx1201',index:0,pci:'00000000:ab:00.0'},
    {id:'Vulkan2',backend:'cuda',index:0,pci:'0000:fe:00.0'}];
  assert.deepEqual(flashMoveEnv(plan,from,workers),{MNB_HIP_EXPERT_MOVE:'9,384,0,0000:ab:00.0'});
  assert.deepEqual(flashMoveEnv(plan,to,workers),{});
  assert.deepEqual(flashMoveEnv(plan,'worker-a/Vulkan0',[]),{});
  assert.throws(()=>flashMoveEnv(plan,'Vulkan3',workers),/Unknown/);
  for(const change of [w=>w[1].pci=w[0].pci,w=>w[1].pci='invalid',w=>w[1].backend='cuda',
    w=>w[0].site='elsewhere',w=>w[0].index=w[1].index,w=>w[0].index=65535,w=>w[0].index=-1,
    w=>w[1].arch='gfx1200',w=>w[1].path='dot',w=>w[0].expertIpc=false,
    w=>w[0].experts='nvfp4',w=>w.push({...w[1]}),w=>w.shift()]) {
    const changed=structuredClone(workers);
    change(changed);
    assert.throws(()=>flashMoveEnv(plan,from,changed),/HIP/);
  }
  const changed=structuredClone(plan);
  changed.devices.find(d=>d.id===to).pci='0000:ff:00.0';
  assert.throws(()=>flashMoveEnv(changed,from,workers),/HIP/);
});

test('Flash ranks biased logits, then normalizes only the unbiased sigmoid scores',()=>{
  const logits=new Float32Array(512).fill(-40),bias=new Float32Array(512);
  logits.fill(10,0,9);
  logits[9]=3;
  logits[10]=1;
  bias[10]=0.9;
  assert.deepEqual([...flashRoutes(logits,bias).ids],[0,1,2,3,4,5,6,7,8,9]);
  bias[10]=3;
  const {ids,weights}=flashRoutes(logits,bias);
  assert.deepEqual([...ids],[0,1,2,3,4,5,6,7,8,10]);
  const p=1/(1+Math.exp(-1));
  assert.ok(Math.abs(weights[9]-3.16*p/(9/(1+Math.exp(-10))+p))<1e-6);
  assert.ok(Math.abs(weights.reduce((a,b)=>a+b)-3.16)<1e-6);
  assert.ok(flashRoutes(logits.fill(-1e6),bias).weights.every(x=>x===0));
  assert.throws(()=>flashRoutes(new Float32Array(512*17),bias),/rows/);
  assert.throws(()=>flashRoutes(logits,bias.fill(NaN)),/bias/);
});

test('CPU reference evaluates full Flash MXFP4 shapes, low and high nibble, clamp and square',async()=>{
  const up=Buffer.alloc(expertMatrixBytes),down=Buffer.alloc(expertMatrixBytes),latent=new Float32Array(D);
  latent[0]=latent[16]=1;
  up[0]=down[0]=127;
  up[1]=0x42; // row 0 selects 1*x[0] + 2*x[16]
  down[1]=2;
  const x=referenceFlashExpert({up,down},latent);
  assert.ok(Math.abs(x[0]-(16*Math.tanh(3/16))**2)<1e-5);
  assert.ok(x.subarray(1).every(v=>v===0));
  let reads=0;
  const run=referenceFlashEvaluator({ranges:expertRanges(plan,layer),read:async()=>{reads++;return {up,down};}});
  const pair=await run({device:from,layer,ids:[1,1],row:[0,1],latent:Float32Array.from([...latent,...latent])});
  assert.equal(reads,1);
  assert.deepEqual(pair.slice(D),x);
  assert.throws(()=>referenceFlashExpert({up:up.subarray(1),down},latent),/matrix size/);
});

function inputs(rows=16) {
  const logits=new Float32Array(rows*512).fill(-100);
  const latent=new Float32Array(rows*D);
  for(let t=0;t<rows;t++) {
    latent[t*D]=t+1;
    // Both sides see full rows, mixed rows and skipped rows.
    for(let k=0;k<10;k++) {
      const remote=t%3===1||(t%3===2&&k%2);
      logits[t*512+(remote?firstExpert:0)+k]=5-k;
    }
  }
  return {layer,plan,latent,logits,bias:new Float32Array(512)};
}

function evaluate({ids,row,latent}) {
  const out=new Float32Array(ids.length*1536);
  for(let i=0;i<ids.length;i++) out.fill((ids[i]+1)*latent[row[i]*1536],i*1536,(i+1)*1536);
  return out;
}

async function peer(t,body='evaluate') {
  const dir=await mkdtemp(join(tmpdir(),'moenet-flash-ipc-'));
  const file=join(dir,'child.mjs');
  const url=new URL('../runtime/wan/flash-experts.mjs',import.meta.url).href;
  await writeFile(file,`import {serveExpertIpc} from ${JSON.stringify(url)};
    ${evaluate}
    serveExpertIpc({plan:${JSON.stringify(plan)},device:${JSON.stringify(to)},evaluate:${body}});`);
  const child=fork(file,[],{serialization:'advanced',execArgv:[],windowsHide:true,stdio:['ignore','ignore','inherit','ipc']});
  const ipc=expertIpc(child,{device:to});
  const done=new Promise(resolve=>child.once('exit',resolve));
  t.after(async()=>{
    ipc.close();
    await done;
    await rm(dir,{recursive:true,force:true});
  });
  return ipc;
}

test('16-row split over an actual local fork pipe matches unsplit in top-k order',async t=>{
  const ipc=await peer(t);
  const evaluators=new Map([[from,evaluate],[to,ipc]]);
  for(const rows of [16,5,1]) {
    const batch=inputs(rows);
    const expected=await runFlashExperts({...batch,plan:{...plan,expertMoves:[]},evaluators});
    const actual=await runFlashExperts({...batch,evaluators});
    assert.deepEqual(actual,expected);
    const {ids,weights}=flashRoutes(batch.logits,batch.bias);
    for(let r=0;r<rows;r++) {
      let value=0;
      for(let i=r*10;i<r*10+10;i++) value=Math.fround(value+Math.fround((ids[i]+1)*(r+1)*weights[i]));
      assert.equal(actual[r*D],value);
    }
  }
  // Even a well-shaped job cannot execute a different card's expert.
  await assert.rejects(ipc({device:to,layer,ids:Uint16Array.of(0),row:Uint8Array.of(0),latent:new Float32Array(D)}),/IPC/);
});

test('a failed evaluator or canceled request discards the batch and stops the other endpoint',async t=>{
  const ipc=await peer(t,'()=>new Float32Array(1)');
  let stopped=false;
  const wait=(_, {signal})=>new Promise(resolve=>signal.addEventListener('abort',()=>{stopped=true;resolve();}));
  const evaluators=new Map([[from,wait],[to,ipc]]);
  await assert.rejects(runFlashExperts({...inputs(),evaluators}),/IPC/);
  assert.ok(stopped);
  evaluators.delete(to);
  await assert.rejects(runFlashExperts({...inputs(),evaluators}),/Missing/);
  const cancel=new AbortController();
  evaluators.set(to,wait);
  const pending=runFlashExperts({...inputs(),evaluators,signal:cancel.signal});
  cancel.abort();
  await assert.rejects(pending,/abort/i);
});
