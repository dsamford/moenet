import assert from 'node:assert/strict';
import { test } from 'node:test';
import { existsSync } from 'node:fs';
import { nano } from '../tools/nano.mjs';
import {
  checkedRange, decodeMXFP4, expertSpec, fixtureDir, openNanoExperts,
  selectExperts, synthetic3072, verifyFixture,
} from '../runtime/weights.mjs';

test('Nano packed E2M1 is low nibble first with a fresh exponent per 32 values',()=>{
  const w=Uint8Array.from({length:32},(_,i)=>i%8*34+16);
  const out=decodeMXFP4(w,new Uint8Array([127,126]));
  const row=[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6];
  assert.deepEqual(Array.from(out),[...row,...row,...row.map(x=>x/2),...row.map(x=>x/2)]);
  assert.throws(()=>decodeMXFP4(w.slice(1),new Uint8Array([127,126])),/length/);
  assert.throws(()=>decodeMXFP4(w,new Uint8Array([127,255])),/scale/);
});

test('tensor type, shape, offset bounds and lengths are checked before reads',()=>{
  const t={dtype:'U8',shape:[768,128],data_offsets:[12,98316]};
  const spec=expertSpec(3)['experts.3.w2.weight_scale'];
  assert.deepEqual(checkedRange(t,spec,98316),[12,98316]);
  for (const change of [{dtype:'BF16'},{shape:[128,768]},{data_offsets:[11,98316]},
      {data_offsets:[-1,98303]},{data_offsets:[13,98317]}]) {
    assert.throws(()=>checkedRange({...t,...change},spec,98316));
  }
  assert.throws(()=>expertSpec(512));
});

test('router selects by biased scores but combines only normalized unbiased scores',()=>{
  const logits=new Float32Array(512), bias=new Float32Array(512);
  bias[501]=.75;
  logits[13]=Math.log(3);
  const {ids,weights}=selectExperts(logits,bias);
  assert.deepEqual(ids,[501,13,0,1,2,3,4,5,6,7]);
  assert.ok(Math.abs(weights.reduce((a,b)=>a+b)-3.16)<1e-6);
  assert.ok(Math.abs(weights[1]-weights[0]*1.5)<1e-6);
  assert.throws(()=>selectExperts(logits.fill(NaN),bias));
});

test('fixture integrity is pinned independently of its downloaded manifest',()=>{
  const m={checkpoint:nano.checkpoint,revision:nano.revision,layer:5,
           ids:Array.from({length:10},(_,i)=>i),sha256:{}};
  assert.throws(()=>verifyFixture(m),/checksum/);
  assert.throws(()=>verifyFixture({...m,revision:'moved'}),/revision/);
});

test('published Nano layer 5 weights and public residual fixture', {
  skip:existsSync(fixtureDir+'/fixture.json')?false:'run node runtime/fetch-experts.mjs first'
},async ()=>{
  const bank=await openNanoExperts();
  const {input,ids}=await bank.route();
  assert.deepEqual(ids,[338,371,248,38,57,428,261,301,373,20]);
  assert.ok(Math.abs(input[0]+1.05957890)<1e-6);
  for (const id of ids) {
    const {w1,w2}=await bank.load(id);
    assert.equal(w1.length,768*4096);
    assert.equal(w2.length,4096*768);
    if (id===338) assert.deepEqual([...w1.slice(0,4)], [1/128,-1/128,1/64,-1/128]);
  }
  assert.ok(Math.abs((await bank.shared())[0]-.10260139)<1e-6);
  assert.ok(Math.abs((await bank.finish(input))[0]+1.142164)<1e-6);
  await assert.rejects(bank.route(synthetic3072(999)),/outside/);
  await assert.rejects(bank.load(0),/absent/);
  await assert.rejects(bank.finish(new Float32Array(769)),/RMSNorm/);
});
