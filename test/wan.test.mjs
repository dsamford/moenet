import test from 'node:test';
import assert from 'node:assert/strict';
import {Readable} from 'node:stream';
import {chooseWorkers,config} from '../runtime/wan.mjs';
import {assign,cost,header,ledger,profiles,routed,shape} from '../runtime/wan/network.mjs';
import {reader,validateReply} from '../runtime/wan/transport.mjs';
import {verify} from '../runtime/wan/audit.mjs';

const gpus=[{id:'Vulkan0',vendor:'nvidia'},{id:'Vulkan1',vendor:'amd'}];

function makeFrame(seq=1,block=3,rows=1) {
  const out=Buffer.alloc(16);
  out.write('MOE1');
  [seq,block,rows].forEach((v,i)=>out.writeUInt32LE(v,4*(i+1)));
  return out;
}

test('all 28 GGUF MoE sites have exactly one owner, auto prefers AMD and NVIDIA',()=>{
  assert.equal(routed.length,28);
  const pair=chooseWorkers('auto',gpus);
  assert.deepEqual(pair,['Vulkan1','Vulkan0']);
  const split=assign(pair);
  assert.deepEqual(split.map(w=>w.blocks.length),[14,14]);
  assert.equal(new Set(split.flatMap(w=>w.blocks)).size,28);
  assert.deepEqual(chooseWorkers('auto',gpus.slice(0,1)),['CPU','CPU']);
  assert.throws(()=>chooseWorkers('mixed',gpus.slice(0,1)),/AMD/);
  assert.throws(()=>chooseWorkers('Vulkan2',gpus),/Unavailable/);
  assert.throws(()=>chooseWorkers('Vulkan0,Vulkan0',gpus),/duplicate/);
  assert.throws(()=>assign(['CPU'],[0]));
  assert.throws(()=>assign(['CPU','CPU'],[3,3]));
});

test('wire sizes include both headers, FP32 latents, top-10 IDs and weights',()=>{
  const f=header(makeFrame(),1);
  assert.deepEqual(f,{block:3,rows:1,upBytes:3168,downBytes:3088});
  const batch=header(makeFrame(6,37,64),6);
  assert.equal(batch.upBytes,201744);
  assert.equal(batch.downBytes,196624);
  const c=cost(profiles.cable,f);
  assert.equal(c.upMs,15+3168*8/25000);
  assert.equal(c.downMs,15+3088*8/300000);
  assert.equal(cost(profiles.latency,f).serialMs,0);
  assert.equal(cost(profiles.loopback,f).upMs,0);
  assert.throws(()=>header(makeFrame(2),1));
  assert.throws(()=>header(makeFrame(1,3,65),1));
  assert.throws(()=>header(makeFrame(1,6,1),1));
  assert.throws(()=>cost({rttMs:10,upMbps:0,downMbps:1},f));
});

test('a completed sweep accounts for split prefill batches and N-1 decode rounds',()=>{
  const m=ledger(assign(['CPU','CPU']),profiles.cable);
  for(const rows of [24,4,1,1,1]) {
    for(const block of routed) {
      const f=header(makeFrame(1,block,rows),1);
      const b=m.admit(f);
      m.record(b.upMs+b.downMs,.75);
    }
  }
  const r=m.finish({promptTokens:28,generatedTokens:4});
  assert.equal(r.calls,140);
  assert.equal(r.prefillCalls,56);
  assert.equal(r.decodeCalls,84);
  assert.equal(r.siteRows,868);
  assert.equal(r.propagationMs,4200);
  assert.equal(r.upBytes,2738176);
  assert.equal(r.downBytes,2668736);
  assert.deepEqual(r.workers.map(w=>w.calls),[70,70]);
  assert.ok(Math.abs(r.shapedMs-4200-r.serializationMs)<1e-7);
});

test('no incomplete, duplicated, unshaped or stale expert reply qualifies',()=>{
  const make=()=>ledger(assign(['CPU'],[3,4]),profiles.fiber);
  const m=make();
  const first=header(makeFrame(),1);
  assert.throws(()=>m.finish({promptTokens:1,generatedTokens:1}));
  m.admit(first);
  assert.throws(()=>m.admit(first));
  assert.throws(()=>m.record(0,1));
  m.record(13,1);
  assert.throws(()=>m.admit(first));
  assert.throws(()=>m.finish({promptTokens:1,generatedTokens:1}));
  const h=makeFrame();
  const reply=Buffer.concat([h,Buffer.alloc(3072)]);
  assert.doesNotThrow(()=>validateReply(h,reply,3088));
  assert.throws(()=>validateReply(makeFrame(2),reply,3088));
  reply.writeFloatLE(NaN,16);
  assert.throws(()=>validateReply(h,reply,3088));
});

test('framing survives arbitrary packet boundaries and refuses truncated output',async()=>{
  const h=makeFrame();
  const read=reader(Readable.from([h.subarray(0,3),h.subarray(3),Buffer.from([1,2])]));
  assert.deepEqual(await read(16),h);
  assert.deepEqual(await read(1),Buffer.from([1]));
  await assert.rejects(read(2),/EOF/);
  assert.equal(await shape(0),0);
  assert.ok(await shape(.2)>=.2);
});

test('custom network limits and balanced profile order are validated',()=>{
  const defaults=['--model','fixture','--out','result.json'];
  const c=config([...defaults,'--profiles','loopback,fiber','--repeat','2','--link','30,25,300'],()=>gpus);
  assert.deepEqual(c.links.custom,profiles.cable);
  assert.deepEqual(c.order,['loopback','loopback','fiber','custom','fiber','custom','loopback']);
  assert.throws(()=>config([...defaults,'--link','-1,0,0'],()=>gpus));
  assert.throws(()=>config([...defaults,'--profiles','fiber'],()=>gpus));
});

test('shadow comparisons must cover the consumed blocks and preserve numerical failures',()=>{
  const owners=assign(['CPU','Vulkan0'],[3,4]);
  const verified=[{block:3,rows:4,bad:0,maxAbs:0},{block:4,rows:4,bad:0,maxAbs:1e-6}];
  const row={network:{calls:2,groupRows:[4]},placement:{verified}};
  assert.equal(verify(row,owners).vectors,8);
  assert.equal(verify(row,owners).passed,true);
  verified[1].bad=1;
  assert.equal(verify(row,owners).passed,false);
  verified[1].block=3;
  assert.throws(()=>verify(row,owners),/Mismatched/);
  verified.pop();
  assert.throws(()=>verify(row,owners),/Missing/);
});
