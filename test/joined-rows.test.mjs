import test from 'node:test';
import assert from 'node:assert/strict';
import {joinedEnvironment,joinedRows} from '../runtime/wan/joined-rows.mjs';

const MiB=2**20,row=36864;
const base={worker:{backend:'hip'},rows:16,depth:64,spareBytes:8192*MiB,rowBytes:row};
const pick=(change,source={})=>joinedRows({...base,...change},source);

test('The joined batch takes half of the frames in flight and shrinks with the memory left',()=>{
  assert.equal(pick({}),512);
  assert.equal(pick({depth:128}),1024);
  assert.equal(pick({depth:12}),64);
  assert.equal(pick({depth:2}),16);
  for(const [rows,next] of [[512,256],[256,128],[128,64],[64,32],[32,16]]) {
    const need=256*MiB+28*row*rows;
    assert.equal(pick({spareBytes:need}),rows);
    assert.equal(pick({spareBytes:need-1}),next);
  }
});

test('A layout without any room, a split or another kernel stays at 16 rows instead of failing',()=>{
  for(const change of [{spareBytes:0},{spareBytes:-1},{spareBytes:NaN},{spareBytes:undefined},{split:true},{rows:8},{worker:undefined},{worker:{backend:'metal'}}])
    assert.equal(pick(change),16);
  assert.deepEqual(joinedEnvironment(16),{});
  assert.deepEqual(joinedEnvironment(256),{MOENET_GPU_JOIN_ROWS:'256'});
});

test('The launcher can lower the maximum or switch joining off',()=>{
  assert.equal(pick({},{MOENET_GPU_JOIN_ROWS:'128'}),128);
  assert.equal(pick({},{MOENET_GPU_JOIN_ROWS:'16'}),16);
  for(const v of ['0','8','100','8192','x','']) assert.throws(()=>pick({},{MOENET_GPU_JOIN_ROWS:v}),/power of two/);
});
