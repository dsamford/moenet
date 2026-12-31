import assert from 'node:assert/strict';
import test from 'node:test';
import {loadProfile} from './native/load-profile.mjs';

test('host staging accounting separates order and rejects missing or overlapping intervals',()=>{
  const blocks=['rust','fork'].map((first_loader,block)=>({
    block,first_loader,class:'routed_recurrent',load_ns:[10000000,5000000],
  }));
  const log=blocks.map(({block})=>[
    'loading_block,'+block,'cuda_image,sm_120,cubin','stage_load_ns,1000000,7000000,1000000',
    'cuda_stage,1024,512,1000000,3000000,1000000','',
  ].join('\r\n')).join('');
  const run=s=>loadProfile(blocks,s,'sm_120');
  const profile=run(log);
  assert.equal(profile.all.ms.stage,6);
  assert.equal(profile.all.ms.other,6);
  assert.equal(profile.routedFirst.pinnedBytes,1024);
  assert.equal(profile.routedSecond.parallelBytes,512);
  for(const bad of ['7000001','Infinity','-1',''])
    assert.throws(()=>run(log.replace('3000000',bad)));
  assert.throws(()=>run(log.replace('512','1025')));
  assert.throws(()=>run(log.replace('sm_120','sm_80')));
  assert.throws(()=>run(log.replace('cuda_stage','missing')));
});
