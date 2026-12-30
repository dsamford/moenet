import test from 'node:test';
import assert from 'node:assert/strict';
import {validateReply} from '../runtime/wan/transport.mjs';

test('aligned and unaligned worker reply slices check exactly their own float payload',()=>{
  for(const offset of [4,5,6,7]) for(const size of [16+12288,16+16*36864]) {
    const pool=Buffer.alloc(size+16,255);
    const reply=pool.subarray(offset,offset+size);
    const header=Buffer.from(reply.subarray(0,16));
    // Guard bytes and header contain NaN patterns. Only payload floats count.
    reply.fill(0,16);
    reply.writeUInt32LE(0x7f7fffff,16);
    reply.writeUInt32LE(0x80000001,size-4);
    const original=Buffer.from(pool);
    validateReply(header,reply,size);
    assert.deepEqual(pool,original);
    for(const i of [16,size/2,size-4]) {
      for(const bits of [0x7f800000,0xff800000,0x7f800001,0xffc00000]) {
        reply.writeUInt32LE(bits,i);
        assert.throws(()=>validateReply(header,reply,size),/Nonfinite/);
      }
      reply.writeFloatLE(0,i);
    }
    assert.throws(()=>validateReply(header,reply.subarray(0,size-1),size-1),/Wrong expert/);
    assert.throws(()=>validateReply(Buffer.alloc(16),reply,size),/Wrong expert/);
  }
});
