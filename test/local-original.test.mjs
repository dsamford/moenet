import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {completionOptions,report,tokenizeOptions,validatePlan,verifyReceipt} from '../tools/local-original.mjs';

const row={name:'brief',prompt:'Sample request',promptTokens:2,outputTokens:3};
const ids=[1,997];
const done={content:'result',tokens:[821,2],tokens_evaluated:2,tokens_predicted:2,stop_type:'eos',
  generation_settings:{temperature:0,repeat_penalty:1,ignore_eos:false},timings:{predicted_n:2}};
test('unsplit quality runner reserves a full window and uses unique, safe report names',()=>{
  assert.equal(validatePlan([{...row,promptTokens:16384,outputTokens:4096}]),32768);
  for(const p of [[],[row,row],[row,{...row,name:'BRIEF'}],[{...row,name:'../bad'}],
    [{...row,promptTokens:30000,outputTokens:4096}],[{...row,outputTokens:0}]])assert.throws(()=>validatePlan(p));
});
test('local baseline tokenizes raw text once using the same special-token policy as WAN',()=>{
  assert.deepEqual(tokenizeOptions('raw [INST]'),{content:'raw [INST]',add_special:true,parse_special:false});
  assert.equal(tokenizeOptions('[MODEL_SETTINGS] [INST] prompt').parse_special,true);
  const command=completionOptions(row,ids);
  assert.equal(command.prompt,ids);
  assert.equal(command.n_predict,3);
  assert.equal(command.temperature,0);
  assert.equal(command.ignore_eos,false);
  assert.equal(command.return_tokens,true);
  assert.equal(command.cache_prompt,false);
  assert.deepEqual(command.samplers,['temperature']);
  for(const bad of [[1],[1,-1],[1,undefined],[1,262144]])assert.throws(()=>completionOptions(row,bad));
});
test('unsplit baseline preserves token IDs and distinguishes early EOG from the hard cap',()=>{
  const natural=report(row,ids,done);
  assert.equal(natural.naturalEnd,true);
  assert.equal(natural.capped,false);
  assert.deepEqual(natural.tokens,done.tokens);
  assert.deepEqual(natural.promptIds,ids);
  assert.equal(natural.promptSha256,createHash('sha256').update(row.prompt).digest('hex'));
  const cap=report(row,ids,{...done,tokens:[7,8,9],tokens_predicted:3,stop_type:'limit'});
  assert.equal(cap.stop,'cap');
  assert.equal(natural.stop,'eog');
  assert.equal(cap.capped,true);
  assert.equal(cap.naturalEnd,false);
  for(const bad of [{tokens_evaluated:1},{tokens_predicted:1},{truncated:true},{stop_type:'limit'},
    {stop_type:'word'},{generation_settings:{...done.generation_settings,temperature:1}},
    {generation_settings:{...done.generation_settings,ignore_eos:true}}])
    assert.throws(()=>report(row,ids,{...done,...bad}));
});
test('optional local model check requires the pinned digest and unchanged file metadata',()=>{
  const stamp={dev:'1',ino:'2',size:'3',birthtimeNs:'4',mtimeNs:'5',ctimeNs:'6'};
  const saved={kind:'moenet-local-check-v1',sha256:gpuModel('mxfp4').sha256,stamp};
  assert.doesNotThrow(()=>verifyReceipt(saved,stamp));
  for(const k of Object.keys(stamp))assert.throws(()=>verifyReceipt(saved,{...stamp,[k]:'9'}));
  assert.throws(()=>verifyReceipt({...saved,sha256:'0'.repeat(64)},stamp));
  assert.throws(()=>verifyReceipt({...saved,stamp:{...stamp,ino:'0'}},{...stamp,ino:'0'}));
  assert.throws(()=>verifyReceipt({},stamp));
});
