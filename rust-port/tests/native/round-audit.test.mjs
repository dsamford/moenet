import assert from 'node:assert/strict';
import test from 'node:test';
import {audit} from './round-audit.mjs';

function example() {
  const hash = 'f'.repeat(64);
  const request = {prompt:'test',cap:4,plan:{family:'nano',tile:16,shards:[{sha256:hash}],
    stages:[{first:0,end:1,helpers:[{tensor_parallel:true,transfer:'peer'}]}]},
    draft:{depth:3,dflash2:'/draft'}};
  const result = {family:'nano',capacity:4096,prompt_tokens:64,batchRows:16,generated:4,cap:4,eog:false,
    last_input_exclusive:67,token_sha256:hash,decode_logits_sha256:hash,prefixes:[[64,11,hash]],
    speculation:{drafter:'dflash2',depth:3,accepted:1,guesses:2,rewound:1,rounds:2}};
  const log='column_parallel,block,0,helper,0,matrices,3,calls,9,peer_bytes,10240,staged_bytes,0';
  return {request,result,log};
}
test('decoded prefix and column-parallel proof must cover every block',()=>{
  const {request,result,log}=example();
  assert.equal(audit(request,result,log).generated,4);
  for (const bad of ['',log+'\n'+log, log.replace('staged_bytes,0','staged_bytes,32'),log.replace('calls,9','calls,0')]){
    assert.throws(()=>audit(request,result,bad));
  }
  result.speculation.rewound=0;
  assert.throws(()=>audit(request,result,log));
});
test('accept the matching EOG only on a genuine target stop',()=>{
  const {request,result,log}=example();
  result.speculation.accepted++;
  assert.throws(()=>audit(request,result,log));
  result.eog=true;
  audit(request,result,log);
  result.decode_logits_sha256=undefined;
  assert.throws(()=>audit(request,result,log));
});
test('private completions must be requested and match the emitted token hash',()=>{
  const {request,result,log}=example();
  result.completion={ids:[1,2,3,4],text:'private answer',valid_utf8:true};
  result.token_sha256='cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72';
  assert.throws(()=>audit(request,result,log));
  request.return_completion=true;
  const publicReport=JSON.stringify(audit(request,result,log));
  assert(!publicReport.includes('private answer'));
  result.completion.ids[2]=4;
  assert.throws(()=>audit(request,result,log),/generated stream/);
  delete result.completion;
  assert.throws(()=>audit(request,result,log));
});
