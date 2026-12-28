import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {helloBytes,chainHello,verifyHello,appendStats,readStats} from '../runtime/wan/chain-protocol.mjs';

const owners=['CPU','Vulkan0','Vulkan2','CPU'].map((device,i)=>({
  device,blocks:routed.slice(7*i,7*i+7),segment:true,compact:true,chain:true
}));
const manifest={version:4,chain:true,compact:true,segments:true,
  modelSha256:'00'.repeat(32),spineSha256:'01'.repeat(32),
  banks:owners.map(({blocks},i)=>({blocks,sha256:('0'+(i+2)).repeat(32)}))};
const rates=[1,12.125,20,999.9,8000];

test('one v4 session binds ordered artifacts, devices and five double-precision rates',()=>{
  const hello=chainHello(manifest,owners,rates);
  assert.equal(hello.length,helloBytes);
  const digest=createHash('sha256').update(Buffer.concat(
    Array.from({length:6},(_,i)=>Buffer.alloc(32,i)))).digest();
  assert.deepEqual(hello.subarray(24,56),digest);
  const deployed={...manifest,devices:owners.map(o=>o.device),weightBudget:123,
    banks:manifest.banks.map(b=>({...b,chain:true,segment:true}))};
  for(const [index,owner] of owners.entries())
    assert.deepEqual(verifyHello(hello,deployed,index,owner),{mbps:rates});
  // W3 receives two copies of this session's hello. A fresh session
  // with identical deployment settings must still differ by its nonce.
  assert.ok(hello.equals(Buffer.from(hello)));
  const next=chainHello(deployed,owners,rates);
  assert.ok(!hello.equals(next));
  assert.deepEqual(hello.subarray(0,8),next.subarray(0,8));
  assert.deepEqual(hello.subarray(24),next.subarray(24));
});

test('each worker checks its own role, slot, device, codec and full artifact identity',()=>{
  const adaptive=owners.map(w=>({...w,codec:'adaptive'}));
  const hello=chainHello(manifest,adaptive,rates);
  for(const [i,w] of adaptive.entries()) {
    assert.deepEqual(verifyHello(hello,manifest,i,w),{mbps:rates});
    assert.throws(()=>verifyHello(hello,manifest,i,owners[i]));
    assert.throws(()=>verifyHello(hello,manifest,(i+1)%4,w));
    assert.throws(()=>verifyHello(hello,manifest,i,{...w,device:'Vulkan99'}));
    for(const key of ['segment','compact','chain']) assert.throws(()=>verifyHello(hello,manifest,i,{...w,[key]:false}));
  }
  for(const bad of [
    {...manifest,modelSha256:'aa'.repeat(32)},
    {...manifest,spineSha256:'ab'.repeat(32)},
    {...manifest,banks:manifest.banks.toReversed()},
    {...manifest,version:3}
  ]) assert.throws(()=>verifyHello(hello,bad,0,adaptive[0]));
  for(const index of [-1,.5,4,'0']) assert.throws(()=>verifyHello(hello,manifest,index,adaptive[0]));
});

test('malformed hellos, unsupported devices and invalid bandwidth are rejected on either end',()=>{
  const hello=chainHello(manifest,owners,rates);
  const check=b=>verifyHello(b,manifest,0,owners[0]);
  assert.throws(()=>check(hello.subarray(1)));
  assert.throws(()=>check(Buffer.concat([hello,Buffer.alloc(1)])));
  for(const i of [0,4,5,6,7,25,56]) {
    const bad=Buffer.from(hello);
    bad[i]^=255;
    assert.throws(()=>check(bad));
  }
  assert.throws(()=>check(Buffer.from(hello).fill(0,8,24)));
  for(const mbps of [0,0.9,8001,NaN,Infinity]) {
    assert.throws(()=>chainHello(manifest,owners,[...rates.slice(0,4),mbps]));
    const bad=Buffer.from(hello);
    bad.writeDoubleLE(mbps,helloBytes-8);
    assert.throws(()=>check(bad));
  }
  for(const patch of [{device:'Vulkan4294967295'},{device:'CUDA0'},{device:'Vulkan-1'},
    {codec:'exp-zstd'},{codec:'adaptive'},{blocks:owners[1].blocks}])
    assert.throws(()=>chainHello(manifest,[{...owners[0],...patch},...owners.slice(1)],rates));
  assert.throws(()=>chainHello(manifest,owners,rates.slice(1)));
  assert.throws(()=>chainHello(manifest,owners.slice(1),rates));
  assert.throws(()=>chainHello({...manifest,modelSha256:'fake'},owners,rates));
});

const raw={bytes:16+segmentRowBytes,encodeNs:0,decodeNs:0,serviceUs:0};
test('stats append one little-endian record per worker without modifying earlier hops',()=>{
  const records=[raw,{bytes:24+segmentRowBytes*3/4+1,encodeNs:700,decodeNs:0,serviceUs:23},
    {...raw,decodeNs:400,encodeNs:300,serviceUs:0xffffffff},
    {...raw,bytes:16+64*segmentRowBytes,serviceUs:220}];
  let b=Buffer.alloc(0);
  assert.deepEqual(readStats(b),[]);
  for(const [i,record] of records.entries()) {
    const previous=b;
    b=appendStats(previous,record);
    assert.equal(b.length,16*(i+1));
    assert.deepEqual(b.subarray(0,i*16),previous);
    assert.deepEqual(readStats(b),records.slice(0,i+1));
    assert.deepEqual([0,4,8,12].map(offset=>b.readUInt32LE(i*16+offset)),Object.values(record));
  }
  assert.throws(()=>appendStats(b,raw));
});

test('stats reject malformed lengths, impossible byte counts and out-of-range measurements',()=>{
  for(const n of [1,15,17,63,65,80]) assert.throws(()=>readStats(Buffer.alloc(n)));
  for(const field of Object.keys(raw)) for(const n of [-1,0x100000000,.5,NaN,Infinity,undefined])
    assert.throws(()=>appendStats(Buffer.alloc(0),{...raw,[field]:n}));
  for(const bytes of [0,16,24+segmentRowBytes*3/4,raw.bytes+1,17+segmentRowBytes*64])
    assert.throws(()=>appendStats(Buffer.alloc(0),{...raw,bytes,encodeNs:100}));
  assert.throws(()=>appendStats(Buffer.alloc(0),{...raw,bytes:raw.bytes-1}));
  assert.throws(()=>appendStats(Buffer.alloc(16),raw));
  assert.throws(()=>readStats(Buffer.alloc(16)));
});
