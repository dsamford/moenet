import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {activationCodec} from '../../../runtime/wan/link-format.mjs';
import {createHash} from 'node:crypto';

const codec=activationCodec(3072);
const digest=b=>createHash('sha256').update(b).digest('hex');
function vector(rows,pos,streams){
  const head=Buffer.alloc(16);
  head.write(pos<65536?'MSG1':'MSG2');
  head.writeUInt32LE(9,4);
  head.writeUInt32LE(3,8);
  head.writeUInt32LE(pos<65536?pos*65536+rows:pos*64+rows-1,12);
  const data=Buffer.alloc(4*3072*rows*streams);
  // The integer sequence is shared with Rust. Keep the FP32 projection and
  // quotient rounding in the real fork codec, independently of the worker.
  for(let i=0;i<data.length/4;i++){
    const u=(Math.imul(i+1,0x9e3779b9) ^ (i>>>3))>>>0;
    const exp=108+((u>>>24)%33);
    data.writeUInt32LE(((u&0x807fffff)|(exp<<23))>>>0,4*i);
  }
  for(let s=0;s<streams;s++){
    for(let j=0;j<32;j++){
      data.writeFloatLE([127,1.5,-2.5,-3.5,-0,0.5][j%6],4*(j*streams+s));
      data.writeFloatLE(2**-126,4*((j+32)*streams+s));
    }
  }
  const wire=codec.packFrame(Buffer.concat([head,data]),'int8',streams===1);
  const frame=codec.unpackFrame(head,wire.subarray(16),'int8',streams===1);
  return {rows,pos,streams,wire:digest(wire),decoded:digest(frame.subarray(16))};
}
const cases=[[1,0],[3,65535],[8,65536],[16,1048560]].flatMap(([n,pos])=>[1,3].map(s=>vector(n,pos,s)));

test('Rust INT8 wire vectors match the unmodified Moenet codec for one and three streams',()=>{
  const saved=JSON.parse(readFileSync(new URL('./int8-wire.json',import.meta.url),'utf8'));
  assert.deepEqual(cases,saved);
});
