import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rmdir,unlink,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PassThrough} from 'node:stream';
import {gpuHello,verifyGpuHello,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {reader,workerArguments} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';

process.env.MOENET_GPU_TIMING='0';

const sample=async name=>JSON.parse(await readFile(new URL('../examples/gpu-'+name+'-2gpu.json',import.meta.url)));
const windows=await sample('windows'),linux=await sample('linux');
const profile='mxfp4',model=gpuModel(profile);
const site=(config,layerCounts)=>siteConfig({...config,profile,layerCounts},16384);
const sha=x=>createHash('sha256').update(x).digest('hex');
const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
  spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),
  banks:[0,1,2,3].map(i=>({file:'segment-'+i+'.gguf',blocks:routed.slice(i*7,i*7+7),
    bytes:1,sha256:sha(String(i)),tensors:i===1?225:240}))};

async function artifacts(t) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-slices-')),files=[];
  t.after(async()=>{for(const file of files) await unlink(file);await rmdir(dir);});
  for(const [i,bank] of manifest.banks.entries()) {
    const file=join(dir,bank.file);
    await writeFile(file,String(i));files.push(file);
  }
  return dir;
}

test('GPU hello binds the layer boundary even when both workers touch the same shards',()=>{
  const owners=site(windows,[7,10,11]).owners;
  assert.equal(owners[2].blocks[0],24);
  const hello=gpuHello(manifest,owners);
  verifyGpuHello(hello,manifest,site(linux,[7,10,11]).owners);
  const moved=site(linux,[7,11,10]).owners;
  assert.deepEqual(owners.map(o=>o.segments),moved.map(o=>o.segments));
  assert.throws(()=>verifyGpuHello(hello,manifest,moved),/mismatch/);
  verifyGpuHello(gpuHello(manifest,site(windows).owners),manifest,site(linux,[7,7,14]).owners);
  assert.throws(()=>validateGroups(owners.map(({layerCounts,...o})=>o),profile));
  for(const change of [{blocks:owners[1].blocks.toReversed()},{segments:[1]},{layerCounts:[7,11,10]},
    {layerCounts:undefined},{chain:false},{strictGpu:false},{device:'CPU'}])
    assert.throws(()=>validateGroups(owners.with(1,{...owners[1],...change}),profile));
});

test('worker arguments and readiness describe the exact routed slice, independent of the number of GGUFs',()=>{
  const owner=site(linux,[7,5,16]).workers[1];
  const files=owner.segments.map(i=>manifest.banks[i].file);
  const [model,secondModel,thirdModel]=files;
  assert.equal(files.length,3);
  assert.deepEqual(workerArguments(owner,model,2,{secondModel,thirdModel}),
    [model,owner.device,'2',routed.slice(12).join(','),secondModel,thirdModel]);
  for(const options of [{},{secondModel},{thirdModel},{secondModel,thirdModel:model},{secondModel,thirdModel,interop:true}])
    assert.throws(()=>workerArguments(owner,model,2,options));
  for(const change of [{layerCounts:undefined},{blocks:owner.blocks.slice(1)},{segments:[1,3,2]},
    {blocks:owner.blocks.toReversed()},{strictGpu:false},{device:'CPU'}])
    assert.throws(()=>workerArguments({...owner,...change},model,2,{secondModel,thirdModel}));
  const ready=Buffer.alloc(24);
  ready.write('RDG3');ready.writeUInt32LE(owner.context,8);ready.writeBigUInt64LE(1024n,16);
  ready.writeUInt32LE(16,4);
  assert.equal(segmentReady(ready,owner).cacheBytes,1024);
  ready.writeUInt32LE(21,4);
  assert.throws(()=>segmentReady(ready,owner));
});

// Simulate the already authenticated registration stream in memory.
function channel(input,output) {
  return {read:reader(input,true),socket:{write:(b,done)=>output.write(b,done),destroy:()=>output.end()}};
}

for(const counts of [[7,10,11],[7,5,16],[7,16,5]]) test('ordered GPU route '+counts.join('/')+
    ' verifies a shared GGUF once and visits all layers through a rollback',async t=>{
  const dir=await artifacts(t),win=site(windows,counts),lin=site(linux,counts);
  const verified=[],launched=[],visits=new Map();
  lin.verifyShard=async(part,path,bank)=>{
    verified.push(part);
    return sha(await readFile(path))===bank.sha256;
  };
  const open=(owner,file,threads,options)=>{
    const paths=owner.segments.map(part=>join(dir,manifest.banks[part].file));
    assert.deepEqual(workerArguments(owner,file,threads,options),
      [paths[0],owner.device,'2',owner.blocks.join(','),...paths.slice(1)]);
    launched.push(owner.index);
    return {async ready(){},async close(){},async compute(frame){
      const seq=frame.readUInt32LE(4);
      assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
      visits.set(seq,[...(visits.get(seq)??[]),...owner.blocks]);
      frame.writeFloatLE(frame.readFloatLE(16)+owner.blocks.length,16);
      return frame;
    }};
  };
  const up=new PassThrough(),down=new PassThrough();
  const listener=await startGpuListener(manifest,lin,dir,open,channel(up,down));
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,win,dir,open,channel(down,up),3);
  t.after(()=>route.close());
  const send=async(seq,pos,rows)=>{
    const frame=Buffer.alloc(16+rows*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(routed[0],8);
    frame.writeUInt32LE(pos*65536+rows,12);
    const reply=await route.compute(frame);
    assert.deepEqual(reply.subarray(0,16),frame.subarray(0,16));
    assert.equal(reply.readFloatLE(16),28);
    assert.deepEqual(visits.get(seq),routed);
  };
  // Startup frames keep the connection sequence. The new recorder starts
  // at the next prefill with no startup rows, calls or WAN bytes.
  route.begin(profiles.loopback);
  await send(1,0,8);
  for(let i=0;i<4;i++) await send(2+i,8+i,4-i);
  const ledger=route.begin(profiles.loopback);
  await Promise.all([send(6,0,8),send(7,8,8),send(8,16,8)]);
  await send(9,24,4);await send(10,26,2);
  const report=ledger.finish({promptTokens:24,generatedTokens:5,steps:[
    {draft:3,committed:2,replay:0},{draft:1,committed:2,replay:0}]});
  assert.equal(report.expertCalls,5*28);
  assert.deepEqual(report.groupPositions,[0,8,16,24,26]);
  assert.equal(report.upBytes,5*16+30*segmentRowBytes);
  assert.deepEqual(report.workers.map(w=>w.blocks.length),counts);
  assert.deepEqual(launched.sort(),[0,1,2]);
  assert.deepEqual(verified,[1,2,3]);
  await route.close();
  await listener.done;
});

test('a corrupt common shard or a failed local verifier stops launch',async t=>{
  const dir=await artifacts(t),lin=site(linux,[7,10,11]);
  const launch=()=>startGpuListener(manifest,lin,dir,()=>assert.fail('unexpected launch'),{});
  await writeFile(join(dir,manifest.banks[2].file),'!');
  await assert.rejects(launch(),/Wrong GPU shard 2/);
  lin.verifyShard=async part=>part!==2;
  await assert.rejects(launch(),/Wrong GPU shard 2/);
  lin.verifyShard=async()=>{};
  await assert.rejects(launch(),/Wrong GPU shard 1/);
  lin.verifyShard=async()=>{throw Error('local attestation changed');};
  await assert.rejects(launch(),/local attestation changed/);
});
