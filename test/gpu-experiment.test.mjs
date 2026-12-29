import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {experiment,decoderChoice,makeReplay,validateTape,replaySummary,checkReplay} from '../runtime/wan/gpu-experiment.mjs';

const plan={promptTokens:16384,prefillRows:16,context:32768,modelSha256:'m',layerCounts:[9,9,10]};
const fixture={inputs:{check:'test'},cap:5};
const base={...plan,kind:'moenet-strict-gpu-v2',headSha256:'h',promptSha256:createHash('sha256').update('test').digest('hex'),
  tokens:[7,8,9,10,11],coverage:[9,9,10].map(n=>({blocks:Array(n)})),
  steps:[{position:16384,committed:2,proposals:[8,3,4]},{position:16386,committed:2,proposals:[10,90,91]}]};
const other={...base,tokens:[7,8,9,10,77],steps:[base.steps[0],{position:16386,committed:3,proposals:[10,77,91,92,93]}]};

test('explicit wide drafts and marginal policy require a deep route',()=>{
  for(let n=3;n<=7;n++){
    const request=experiment('fixed-'+n);
    assert.equal(decoderChoice(request.draftMode,request.policy),n);
    assert.throws(()=>decoderChoice('fixed',request.policy));
  }
  assert.equal(experiment('marginal').policy,'marginal');
  assert.throws(()=>experiment('fixed-8'));
  assert.throws(()=>experiment('fixed','x'));
  assert.equal(decoderChoice('adaptive'), 'wan');
  assert.equal(decoderChoice('fixed'),3);
});

test('teacher forcing preserves retained tokens when swapping the terminal sweep',()=>{
  const t=makeReplay(base,other,4);
  assert.deepEqual(t.batches,[{rows:[7,8,3,4],keep:2},{rows:[9,10,77,91,92,93],keep:2}]);
  checkReplay(t,fixture,plan,'h');
  assert.equal(validateTape(t,5,16384,32768),'4 2 7 8 3 4 6 2 9 10 77 91 92 93 ');
  assert.throws(()=>checkReplay(t,fixture,{...plan,layerCounts:[8,10,10]},'h'));
  assert.throws(()=>checkReplay(t,{...fixture,inputs:{check:'different'}},plan,'h'));
  assert.throws(()=>validateTape(t,5,16384,16390));
  assert.throws(()=>makeReplay(base,{...other,tokens:[7,8,4,10,11]},4));
  assert.throws(()=>makeReplay(base,other,4,0));
  t.batches[1].rows[0]=3;
  assert.throws(()=>validateTape(t,5,16384,32768));
});

test('forced traces expose divergence without presenting predictions as free generation',()=>{
  const t=makeReplay(base,base,4);
  const row={method:'prefix-replay',generatedTokens:5,tokens:[7,8,12,10,90],logitHashes:Array(5).fill('c'.repeat(64)),
    steps:t.batches.map(({rows,keep},i)=>({draft:rows.length-1,proposals:rows.slice(1),committed:keep,trimmed:i?0:2,
      ranking:(i?[10,90]:[8,12]).map(token=>[token,2,44,1])}))};
  assert.equal(replaySummary(t,row).firstMismatch,3);
  row.steps[0].trimmed=0;
  assert.throws(()=>replaySummary(t,row));
});