import test from 'node:test';
import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';
import * as zlib from 'node:zlib';
import {codec,encodeResidual,decodeResidual,wireLength} from '../runtime/wan/residual.mjs';
import {startPeer,connectPeer} from '../runtime/wan/peer.mjs';
import {config} from '../runtime/wan/suite.mjs';
import {header,segmentRowBytes,routed} from '../runtime/wan/network.mjs';
import {compactLoader} from '../runtime/wan/compact-loader.mjs';

function frame(rows=1,seq=1) {
  const b=Buffer.alloc(16+rows*segmentRowBytes);
  b.write('MSG1');
  b.writeUInt32LE(seq,4);
  b.writeUInt32LE(3,8);
  b.writeUInt32LE(rows,12);
  return b;
}
const available=Boolean(zlib.zstdCompressSync);
test('lossless residuals preserve every sign and exponent plus raw subnormal and special-value bit patterns',
  {skip:!available},()=>{
    for(const rows of [1,4,64]) {
      const b=frame(rows);
      const patterns=[0,0x80000000,0x7f800000,0xff800000,0x7fc01234,1,0x7fffff,0x00800000];
      let offset=16;
      for(const bits of patterns) {b.writeUInt32LE(bits,offset);offset+=4;}
      for(let e=0;e<256;e++) for(const s of [0,1]) {
        b.writeUInt32LE(s*2**31+e*2**23+e*26567,offset);offset+=4;
      }
      const wire=encodeResidual(b);
      assert.ok(wire.length<b.length);
      assert.equal(wireLength(wire.subarray(0,24)),wire.length-24);
      assert.deepEqual(decodeResidual(wire),b);
    }
  });

test('incompressible residuals use the exact raw fallback with eight extra bytes',{skip:!available},()=>{
  const b=frame(4);
  randomBytes(b.length-16).copy(b,16);
  const encoded=encodeResidual(b);
  assert.equal(encoded.length,b.length+8);
  assert.deepEqual(encoded.subarray(24),b.subarray(16));
  assert.deepEqual(decodeResidual(encoded),b);
});

test('residual decoder rejects corruption, out-of-range lengths, truncation and oversized output',
  {skip:!available},()=>{
    const b=frame(),z=encodeResidual(b);
    for(const size of [0,segmentRowBytes*3/4,segmentRowBytes+1,0xffff_ffff]) {
      const bad=Buffer.from(z);
      bad.writeUInt32LE(size,16);
      assert.throws(()=>decodeResidual(bad),/length/);
    }
    for(const i of [20,z.length-1]) {
      const bad=Buffer.from(z);
      bad[i]^=1;
      assert.throws(()=>decodeResidual(bad),/checksum/);
    }
    assert.throws(()=>decodeResidual(z.subarray(0,-1)));
    const big=Buffer.concat([z.subarray(0,24),zlib.zstdCompressSync(Buffer.alloc(segmentRowBytes)),Buffer.alloc(segmentRowBytes*3/4)]);
    big.writeUInt32LE(big.length-24,16);
    assert.throws(()=>decodeResidual(big));
    const legacy=frame();
    legacy.write('MOE1');
    assert.throws(()=>encodeResidual(legacy));
    assert.throws(()=>encodeResidual(b.subarray(0,-1)));
  });

const owner={device:'CPU',blocks:routed.slice(0,7),segment:true,compact:true,codec};
const lab={owner,model:'fake.gguf',threads:1,modelSha256:'63'.repeat(32),
  host:'127.0.0.1',port:0,timeoutMs:5000,plaintextLoopback:true};
async function setup(t,as=owner) {
  const seen=[];
  const server=await startPeer(lab,peer=>{
    assert.deepEqual(peer,owner);
    return {ready:async()=>{},close:async()=>{},compute:async (data,n)=>{
      assert.equal(n,data.length);
      seen.push(data);
      const reply=Buffer.from(data);
      reply.writeFloatLE(-.875,n-4);
      return reply;
    }};
  });
  const client=connectPeer(as,{...lab,port:server.port});
  t.after(async()=>{await client.close();await server.close();});
  return {seen,client};
}

test('compressed request and reply cross the peer stream with intact native MSG1 payloads',
  {skip:!available},async t=>{
    const {client,seen}=await setup(t);
    await client.ready();
    for(const [i,n] of [64,4].entries()) {
      const b=frame(n,i+1);
      for(let p=16;p<b.length;p+=4) b.writeFloatLE(Math.sin(p),p);
      const request=encodeResidual(b);
      assert.ok(request.length<b.length);
      const reply=await client.compute(request,header(b.subarray(0,16),i+1).downBytes);
      assert.ok(reply.length<b.length);
      assert.deepEqual(seen[i],b);
      b.writeFloatLE(-.875,b.length-4);
      assert.deepEqual(decodeResidual(reply),b);
    }
  });

test('handshake rejects different wire codec or tensor placement before worker startup',
  {skip:!available},async t=>{
    for(const change of [{codec:undefined},{compact:false}]) {
      const {client,seen}=await setup(t,{...owner,...change});
      await assert.rejects(client.ready());
      assert.deepEqual(seen,[]);
    }
  });

test('compression is an explicit option for distributed segments',()=>{
  const args=['--dir','s','--control','l.json','--out','o.json','--mtp','head','--widths','responsive'];
  assert.equal(config([...args,'--codec',codec]).codec,codec);
  assert.throws(()=>config([...args,'--codec','unknown']));
  assert.throws(()=>config(['--model','fake','--out','o.json','--codec',codec]));
});

test('compact loader guards are reversible and preserve the separate draft model',()=>{
  const original=['void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {',
    '    tok_embd     = create_tensor(', '    output       = create_tensor(',
    '    const auto nf = nextn_flags(ml);','    if (!nf.trunk) {','        auto & l = layers[i];',
    ' : !model.output_norm) {'].join('\n');
  const updated=compactLoader(original);
  assert.ok(updated.includes('moenet_compact() && !ml.load_mtp'));
  assert.equal(compactLoader(updated,true),original);
  assert.throws(()=>compactLoader('other version'));
});
