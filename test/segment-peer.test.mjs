import test from 'node:test';
import assert from 'node:assert/strict';
import {startPeer,connectPeer} from '../runtime/wan/peer.mjs';
import {validateLayout} from '../runtime/wan/layout.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {segmentGraph} from '../runtime/wan/segment-graph.mjs';

const owner={device:'CPU',blocks:routed.slice(0,7),segment:true};
const lab={owner,model:'fake.gguf',threads:1,modelSha256:'68'.repeat(32),
  host:'127.0.0.1',port:0,timeoutMs:3000,plaintextLoopback:true};
const frame=(n,position=0,rows=1)=>{
  const payload=Buffer.alloc(16+rows*segmentRowBytes);
  payload.write('MSG1');
  payload.writeUInt32LE(n,4);
  payload.writeUInt32LE(3,8);
  payload.writeUInt32LE(position*65536+rows,12);
  payload.writeFloatLE(-.125,payload.length-4);
  return payload;
};
async function connect(t,as=owner) {
  const calls=[];
  const server=await startPeer(lab,peer=>{
    assert.deepEqual(peer,owner);
    return {ready:async()=>{},close:async()=>{},compute:async data=>{
      calls.push(data.readUInt32LE(4));return data;
    }};
  });
  const client=connectPeer(as,{...lab,port:server.port});
  t.after(async()=>{await client.close();await server.close();});
  return {client,calls};
}

test('MSG1 carries full 64-row residual buffers without truncation and rejects stale requests',async t=>{
  const {client,calls}=await connect(t);
  await client.ready();
  for(const input of [frame(1,0,64),frame(5,64,4),frame(9,65,3)]) {
    assert.deepEqual(await client.compute(input,input.length),input);
  }
  const stale=frame(9,68);
  await assert.rejects(client.compute(stale,stale.length),/Stale/);
  assert.deepEqual(calls,[1,5,9]);
});

test('segment and expert peer handshakes are distinct even for identical device, IDs and digest',async t=>{
  const {client,calls}=await connect(t,{...owner,segment:false});
  await assert.rejects(client.ready());
  assert.deepEqual(calls,[]);
  assert.throws(()=>connectPeer({...owner,blocks:owner.blocks.slice(1)},{...lab,port:1}),/complete/);
});

test('the advertised context bounds the whole frame at the peer',async t=>{
  const {client,calls}=await connect(t);
  await client.ready();
  const edge=frame(1,4095,1);
  await client.compute(edge,edge.length);
  const spill=frame(2,4095,2);
  await assert.rejects(client.compute(spill,spill.length),/context exceeded/);
  assert.deepEqual(calls,[1]);
});

test('nonfinite residuals are rejected before worker execution',async t=>{
  const {client,calls}=await connect(t);
  await client.ready();
  const bad=frame(1);
  bad.writeFloatLE(NaN,16);
  await assert.rejects(client.compute(bad,bad.length),/Nonfinite/);
  assert.deepEqual(calls,[]);
});

test('v2 layouts require complete ordered routed spans, replicated spine and strict budget',()=>{
  const manifest={version:2,segments:true,modelSha256:pinned,modelBytes:26760020512,
    spine:'spine.gguf',spineBytes:10,spineSha256:'8c'.repeat(32),spineTensors:992,
    banks:Array.from({length:4},(_,i)=>({device:'CPU',file:'segment-'+i+'.gguf',
      bytes:100,tensors:1006,blocks:routed.slice(7*i,7*i+7),sha256:'12'.repeat(32)}))};
  assert.equal(validateLayout(manifest,100,pinned),28);
  assert.throws(()=>validateLayout(manifest,99,pinned),/budget/);
  for(const mutate of [m=>m.banks[3].blocks.reverse(),m=>m.banks[0].tensors=14,
    m=>m.version=1,m=>m.segments=false,m=>m.banks[0].segment=false,m=>m.banks[0].file='bank-0.gguf']) {
    const copy=structuredClone(manifest);mutate(copy);
    assert.throws(()=>validateLayout(copy,100,pinned));
  }
});

test('the pinned graph edits are fully reversible, including omitted worker embeddings',()=>{
  const source=[
    'void llama_model_nemochonk::load_arch_hparams',
    '    auto * ids = build_inp_out_ids();',
    '    auto * x = build_inp_embd(model.tok_embd);',
    '    auto * streams = ggml_repeat_4d(',
    '    auto read = [&](ggml_tensor * weights',
    '        const auto & l = model.layers[il];',
    '    return read(model.hc_head_read, model.output_norm, -1);'
  ].join('\n');
  const patched=segmentGraph(source);
  assert.match(patched,/moenet_remote_span\(ctx0, il, streams\)/);
  assert.match(patched,/moenet_worker\(\) \? nullptr : build_inp_embd/);
  assert.equal(segmentGraph(patched,true),source);
  assert.throws(()=>segmentGraph('unsupported graph'),/anchor/);
});
