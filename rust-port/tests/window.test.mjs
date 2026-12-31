import { test } from 'node:test';
import assert from 'node:assert/strict';
import { validateGeneration, validateLong } from './native/window-test.mjs';
test('account for every generated position and distinguish EOG from cap',()=>{
  const g={capacity:1048576,prompt_tokens:1000000,generated:48576,cap:48576,
    last_input_exclusive:1048575,eog:false,token_sha256:'a'.repeat(64)};
  assert.deepEqual(validateGeneration(g,g.capacity),{positions:g.capacity,remaining:0,ended:'cap'});
  assert.throws(()=>validateGeneration({...g,last_input_exclusive:1048576},g.capacity));
  const e={...g,last_input_exclusive:1000011,generated:12};
  assert.throws(()=>validateGeneration(e,g.capacity));
  assert.equal(validateGeneration({...e,eog:true},g.capacity).ended,'eog');
});
test('coverage of every layer and final position is independent of retrieval accuracy',()=>{
  const rows=1<<20;
  const data={blocks:40,tokens:rows,probes:Array.from({length:6},(_,j)=>({
    input_length:rows+j-5,origin:100+j,rank:9,correct:false,gold_id:1,predicted_id:8
  }))};
  const meta={input_tokens:rows,device_bytes:[42,41]};
  const passes=[0,20].map(first=>({first,end:first+20,rows,residual_sha256:'5'.repeat(64)}));
  assert.equal(validateLong(data,meta,passes,rows).correct,0);
  assert.throws(()=>validateLong(data,meta,passes.toReversed(),rows));
  data.probes[5].input_length--;
  assert.throws(()=>validateLong(data,meta,passes,rows));
});