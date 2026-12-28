import test from 'node:test';
import assert from 'node:assert/strict';
import {randomFillSync} from 'node:crypto';
import * as zlib from 'node:zlib';
import {compressionPolicy,packResidual,readResidual} from '../runtime/wan/adaptive-wire.mjs';
import {maxContext,segmentRowBytes} from '../runtime/wan/network.mjs';

const skip=!zlib.zstdCompressSync||!zlib.zstdDecompressSync||!zlib.crc32;
function residual(rows=1,position=960) {
  const b=Buffer.alloc(16+rows*segmentRowBytes);
  b.write(position<65536?'MSG1':'MSG2');
  b.writeUInt32LE(19,4);
  b.writeUInt32LE(12,8);
  b.writeUInt32LE(position<65536?position*65536+rows:position*64+rows-1,12);
  return b;
}
function reader(data,sizes=[]) {
  let offset=0;
  return async n=>{
    sizes.push(n);
    const part=data.subarray(offset,offset+n);
    offset+=n;
    return part;
  };
}

test('compression choices reflect only earlier measured attempts on the same directed link',()=>{
  const a=compressionPolicy(),b=compressionPolicy();
  assert.equal(a.choose(100,1000),true);
  assert.equal(a.choose(300,1000),false);
  a.observe(1000,1000,12000); // Spent 12 ns/B to save nothing.
  assert.equal(a.choose(100,1000),false);
  assert.equal(b.choose(100,1000),true);
  a.observe(1000,1000,0); // Bypass leaves both EWMAs unchanged.
  assert.equal(a.choose(100,1000),false);
  assert.equal(a.choose(25,1000),true);
  a.observe(1000,800,500);
  assert.equal(a.choose(100,1000),true);
  assert.equal(a.choose(null,1000),false);
});

test('stale estimates trigger occasional probes on slow and marginal paths only',()=>{
  for(const mbps of [25,300,1000,8000,null]) {
    const p=compressionPolicy();
    if(mbps===25) p.observe(1000,1000,100000);
    for(let i=1;i<=32;i++) {
      const attempt=p.choose(mbps,1000);
      assert.equal(attempt,(mbps===25||mbps===300)&&i%16===0);
      p.observe(1000,1000,attempt?100000:0);
    }
  }
  const p=compressionPolicy();
  for(const mbps of [0,-1,NaN,Infinity,'25']) assert.throws(()=>p.choose(mbps,100));
  for(const args of [[0,0,1],[10,11,1],[10,9,0],[10,9,-1],[10,9,1.5],[10,NaN,1]])
    assert.throws(()=>p.observe(...args));
});

test('bypass sends the original MSG1 buffer and reads exactly one native frame',async()=>{
  const b=residual(2),{wire,encodeNs}=packResidual(b,false);
  assert.equal(encodeNs,0);
  assert.equal(wire,b);
  const read=reader(Buffer.concat([wire,wire]));
  for(const allow of [false,true]) {
    assert.deepEqual(await readResidual(read,allow),{frame:b,compressed:false,bytes:b.length,decodeNs:0});
  }
});

test('MSZ1 round-trips bit patterns without changing either source or adjacent frames',{skip},async()=>{
  for(const rows of [1,4,64]) {
    const b=residual(rows);
    for(const [i,bits] of [0x80000000,0x7fc01234,0xff800000,1,0x3f800000].entries())
      b.writeUInt32LE(bits,16+4*i);
    const original=Buffer.from(b);
    const {wire,encodeNs}=packResidual(b,true);
    assert.ok(Number.isSafeInteger(encodeNs)&&encodeNs>0);
    assert.deepEqual(b,original);
    assert.ok(wire.length<b.length);
    assert.equal(wire.toString('ascii',0,4),'MSZ1');
    const stream=Buffer.concat([wire,b]),read=reader(stream);
    const decoded=await readResidual(read,true);
    assert.equal(decoded.compressed,true);
    assert.equal(decoded.bytes,wire.length);
    assert.ok(Number.isSafeInteger(decoded.decodeNs)&&decoded.decodeNs>0);
    assert.deepEqual(decoded.frame,original);
    assert.deepEqual(stream.subarray(0,wire.length),wire);
    assert.deepEqual((await readResidual(read,false)).frame,original);
  }
});

test('native and compressed streams preserve canonical segment versions at both context boundaries',async()=>{
  for(const [position,rows] of [[65535,2],[65536,1],[maxContext-64,64],[maxContext-1,1]]) {
    const b=residual(rows,position);
    b.writeFloatLE(-1.25,b.length-4);
    const native=packResidual(b,false);
    assert.equal(native.wire.toString('ascii',0,4),position<65536?'MSG1':'MSG2');
    assert.deepEqual((await readResidual(reader(native.wire),false)).frame,b);
    if(skip) continue;
    const {wire}=packResidual(b,true);
    assert.equal(wire.toString('ascii',0,4),position<65536?'MSZ1':'MSZ2');
    assert.deepEqual((await readResidual(reader(wire),true)).frame,b);
    await assert.rejects(readResidual(reader(wire),false),/negotiated/);
  }
});

test('invalid MSG2 and MSZ2 positions fail before body reads',async()=>{
  for(const position of [65535,maxContext-1,maxContext]) {
    const b=residual(2,65536);
    b.writeUInt32LE(position*64+1,12);
    assert.throws(()=>packResidual(b,false));
    for(const magic of ['MSG2','MSZ2']) {
      b.write(magic);
      const sizes=[];
      await assert.rejects(readResidual(reader(b,sizes),true));
      assert.deepEqual(sizes,[16]);
    }
  }
});

test('incompressible attempts retain measured time but send MSG1 without extra bytes',{skip},async()=>{
  const b=residual(4);
  randomFillSync(b,16);
  const {wire,encodeNs}=packResidual(b,true);
  assert.equal(wire,b);
  assert.ok(Number.isSafeInteger(encodeNs)&&encodeNs>0);
  const result=await readResidual(reader(wire),true);
  assert.deepEqual(result,{frame:b,bytes:b.length,compressed:false,decodeNs:0});
});

test('invalid native sizes, headers and unnegotiated compression fail before body reads',async()=>{
  const b=residual();
  for(const n of [0,12,16,b.length-1]) {
    const part=b.subarray(0,n);
    assert.throws(()=>packResidual(part,false));
    await assert.rejects(readResidual(reader(part),false));
  }
  for(const magic of ['MOE1','BAD1','MSZ1']) {
    const bad=Buffer.from(b),sizes=[];
    bad.write(magic);
    assert.throws(()=>packResidual(bad,false));
    await assert.rejects(readResidual(reader(bad,sizes),false));
    assert.deepEqual(sizes,[16]);
  }
});

test('MSZ1 rejects invalid lengths before reading bodies and checks CRC after decoding',{skip},async()=>{
  const {wire}=packResidual(residual(),true);
  for(const n of [0,segmentRowBytes*3/4,segmentRowBytes-8,segmentRowBytes,0xffffffff]) {
    const bad=Buffer.from(wire),sizes=[];
    bad.writeUInt32LE(n,16);
    await assert.rejects(readResidual(reader(bad,sizes),true));
    assert.deepEqual(sizes,[16,8]);
  }
  for(const end of [20,wire.length-1]) await assert.rejects(readResidual(reader(wire.subarray(0,end)),true));
  const bad=Buffer.from(wire);
  bad[bad.length-1]^=1;
  await assert.rejects(readResidual(reader(bad),true),/checksum/);
});
