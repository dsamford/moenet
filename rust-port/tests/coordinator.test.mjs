import assert from 'node:assert/strict';
import {test} from 'node:test';
import {closeSync,mkdtempSync,openSync,rmSync,writeFileSync,writeSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {checkBorder,checkJobs} from './native/border-bench.mjs';
import {compare,validate} from './native/coordinator-bench.mjs';
import {LocalSlots} from './native/local-slots.mjs';

test('a matching token stream cannot mask changed raw scores',()=>{
  const hex='a'.repeat(64),bad='b'.repeat(64);
  const data={family:'nano',prompt_tokens:273,generated:8,eog:false,token_sha256:hex,decode_logits_sha256:hex,cap:8,
    last_input_exclusive:280,capacity:4096,batchRows:16,coordinatorRows:128,pipeline:16,
    prefixes:[64,128,192,256,273].map(p=>[p,3,hex]),device_bytes:[4096],wall_ms:100,setup_ms:10,prefill_ms:50};
  const options={rows:273,cap:8,'budget-mib':100};
  validate(data,128,options);
  assert(compare(data,data).exact);
  assert(!compare(data,{...data,decode_logits_sha256:bad}).exact);
  assert(!compare(data,{...data,token_sha256:bad}).exact);
  const changed=structuredClone(data);
  changed.prefixes[0][2]=bad;
  assert(!compare(data,changed).exact);
  changed.prefixes.pop();
  assert.throws(()=>validate(changed,128,options));
  assert.throws(()=>validate({...data,batchRows:128},128,options));
});

test('border checks bind jobs, request, padding, position and exact payload length',()=>{
  const h=Buffer.alloc(48),body=Buffer.alloc(60+20+10*1536*4);
  h.write('MBL1');h.writeUInt32LE(body.length,4);h.writeUInt32LE(7,8);h.writeUInt32LE(19,12);
  h[16]=1;h[17]=10;h[18]=2;h[20]=3;
  for(let i=0;i<10;i++)body.writeUInt16LE(i,2*i);
  [0,4,8].forEach((x,i)=>body.writeUInt16LE(x,60+2*i));
  assert.deepEqual(checkBorder(h,7,19,1),{bytes:body.length,products:3});
  checkJobs(body,1,3);
  for(const i of [0,4,8,12,16,17,18,22,23,24,32]){
    const b=Buffer.from(h);b[i]^=1;
    assert.throws(()=>checkBorder(b,7,19,1));
  }
  for(const i of [2,60,66,body.length-1]){
    const b=Buffer.from(body);b[i]^=1;
    assert.throws(()=>checkJobs(b,1,3));
  }
});

test('local slots never expose a stale payload after short writes or rollover',()=>{
  const dir=mkdtempSync(join(tmpdir(),'rust-slots-')),plan=join(dir,'port');
  writeFileSync(plan+'.slots',Buffer.alloc(16+64));
  const slots=new LocalSlots(plan,1,64);
  const fd=openSync(plan+'.slots','r+');
  try{
    const h=Buffer.alloc(16);
    h.write('MSG1');h.writeUInt32LE(1,4);h.writeUInt32LE(16,12);
    assert.throws(()=>slots.submit(h,Buffer.alloc(12)));
    slots.submit(h,Buffer.alloc(64));
    assert.throws(()=>slots.submit(h,Buffer.alloc(64)));
    assert.throws(()=>slots.consume(h,Buffer.alloc(64)));
    const reply=Buffer.from(h);reply[0]^=128;
    writeSync(fd,reply,0,16,0);
    slots.consume(h,Buffer.alloc(64));
    h.write('MSG2');h.writeUInt32LE(2,4);h.writeUInt32LE(65536*64+2,12);
    assert.throws(()=>slots.submit(h,Buffer.alloc(64)));
    slots.submit(h,Buffer.alloc(12));
    assert.throws(()=>slots.consume(h,Buffer.alloc(12)));
  }finally{slots.close();closeSync(fd);rmSync(dir,{recursive:true});}
});
