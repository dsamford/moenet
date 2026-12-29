import test from 'node:test';
import assert from 'node:assert/strict';
import {gpuRates,residentSettings,checkReuse} from '../tools/gpu-benchmark.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';

test('decode rate counts the first token in prefill, sustained rate takes complete sweeps',()=>{
  const row={tokens:Array(41).fill(1),promptTokens:16384,firstTokenMs:32000,wallMs:34000,
    steps:Array.from({length:10},(_,i)=>({committed:4,ms:i<8?225:100})),drafted:30,accepted:30};
  const measured=gpuRates(row);
  assert.equal(measured.promptTokensPerSecond,512);
  assert.equal(measured.decodeTokensPerSecond,20);
  assert.deepEqual(measured.sustained,{tokens:8,excludedTokens:33,ms:200,sweeps:2,tokensPerSecond:40});
  assert.equal(measured.committedPerSweep,4);
  assert.equal(gpuRates({...row,tokens:[1],steps:[],wallMs:32000}).decodeTokensPerSecond,null);
  assert.throws(()=>gpuRates({...row,tokens:[1]}),/timing trace/);
});

test('resident request can grow its output within the selected context without relocating GPUs',()=>{
  const p=gpuPlan(16384,2,'mxfp4',[9,9,10],256),s=residentSettings(p,8,true,true);
  assert.equal(s.capacity,4096);
  assert.equal(residentSettings(p,8,true,false).capacity,256);
  checkReuse(s,16384,1024,8,true);
  for(const params of [[16384,4097,8,true],[8192,256,8,true],[16384,256,1,true],[16384,256,8,false]])
    assert.throws(()=>checkReuse(s,...params),/Resident/);
  assert.equal(residentSettings(gpuPlan(1048320,2,'mxfp4',undefined,256),8,true,true).capacity,256);
});
