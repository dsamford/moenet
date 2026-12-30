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

test('shadow replay keeps recorded guesses separate and checks executed predictions',()=>{
  const t={...makeReplay(base,base,4),shadowDraft:true};
  const row={method:'prefix-replay',eog:[2],generatedTokens:5,tokens:[7,8,12,10,90],logitHashes:Array(5).fill('c'.repeat(64)),
    cudaDraftStats:{outputRows:4},steps:t.batches.map(({rows,keep},i)=>({
      draft:rows.length-1,proposals:rows.slice(1),committed:keep,trimmed:i?0:2,
      shadowProposals:i?[2]:[61,62,63],ranking:(i?[10,90]:[8,12]).map(token=>[token,2,44,1])}))};
  assert.deepEqual(replaySummary(t,row).shadowProposals,[[61,62,63],[2]]);
  assert.throws(()=>replaySummary({...t,shadowDraft:false},row),/unexpected shadow/);
  assert.throws(()=>replaySummary(t,{...row,cudaDraftStats:{outputRows:0}}),/counter/);
  for(const invalid of [undefined,[],[5],[2,8,3],[10,90,91,92],[-1,3,4]]) {
    const bad=structuredClone(row);
    bad.steps[0].shadowProposals=invalid;
    assert.throws(()=>replaySummary(t,bad),/invalid shadow/);
  }
  assert.throws(()=>validateTape({...t,shadowDraft:'true'},5,16384,32768),/shadow/);
});

// Same consumed positions as the live fixed-4 and ahead-1-2 traces. Token
// 17 is the first disagreement, so both tapes force tokens 1 through 16.
function token17() {
  const prefix=Array.from({length:16},(_,i)=>100+i);
  const fixed={...base,tokens:[...prefix,116],steps:[
    [0,4,[101,102,103,900]],
    [4,3,[105,106,901,902]],
    [7,4,[108,109,110,903]],
    [11,5,[112,113,114,115]]
  ].map(([offset,committed,proposals])=>({position:plan.promptTokens+offset,committed,proposals}))};
  const ahead={...base,draftPolicy:'ahead-1-2',sendAhead:{pattern:[1,2]},tokens:[...prefix,117],steps:[
    [0,1025,2,2,[101,102]],
    [2,1026,2,1,[103,900]],
    [4,1030,2,2,[105,106]],
    [6,1031,1,0,[901,902]],
    [7,1035,2,2,[108,109]],
    [9,1036,2,1,[110,903]],
    [11,1040,2,2,[112,113]],
    [13,1041,2,2,[114,115]],
    [15,1042,1,0,[116,904]]
  ].map(([offset,batch,committed,accepted,proposals])=>{
    const discarded=[4,7,11].includes(offset)?3:0;
    return {position:plan.promptTokens+offset,batch,rows:2,committed,accepted,proposals,
      discarded,ahead:discarded?'discarded':offset?'used':'none'};
  })};
  return {fixed,ahead,prefix};
}

test('send-ahead replay keeps physical rows and skips discarded batches and look-through guesses',()=>{
  const {ahead,prefix}=token17();
  const tape=makeReplay(ahead,ahead,16);
  assert.deepEqual(tape.prefix,prefix);
  assert.deepEqual(tape.batches.map(b=>b.rows),[
    [100,101],[102,103],[104,105],[106,901],[107,108],[109,110],[111,112],[113,114],[115,116]
  ]);
  assert.deepEqual(tape.batches.map(b=>b.keep),[2,2,2,1,2,2,2,2,1]);
  assert.deepEqual(makeReplay(ahead,ahead,16,0).batches.at(-1),{rows:[115],keep:1});
  assert.throws(()=>makeReplay(ahead,ahead,16,2),/width/);
  // With no next batch in flight, every proposal is a real input row.
  ahead.steps.at(-1).proposals.pop();
  assert.deepEqual(makeReplay(ahead,ahead,16),tape);
});

test('crossed token 17 replay swaps whole terminal schedules at a shared boundary',()=>{
  const {ahead,fixed,prefix}=token17();
  for(const history of [fixed,ahead]) for(const tail of [fixed,ahead]) {
    const tape=makeReplay(history,tail,16,undefined,11);
    assert.deepEqual(tape.prefix,prefix);
    const head=makeReplay(history,history,11).batches;
    const end=tail===fixed?[{rows:[111,112,113,114,115],keep:5}]:[
      {rows:[111,112],keep:2},{rows:[113,114],keep:2},{rows:[115,116],keep:1}
    ];
    assert.deepEqual(tape.batches,[...head,...end]);
  }
  for(const offset of [-1,3,13,16,2.5])
    assert.throws(()=>makeReplay(fixed,ahead,16,undefined,offset),/boundary/);
  assert.throws(()=>makeReplay(ahead,fixed,16,3,11),/width/);
  assert.throws(()=>makeReplay(fixed,ahead,16),/aligned/);
});

test('replay refuses missing widths and inconsistent send-ahead batch metadata',()=>{
  for(const change of [{rows:undefined},{rows:0},{rows:1},{rows:2.5},{rows:3},{rows:9},
    {proposals:[]},{proposals:[116,-1]},{accepted:1},{committed:3},{batch:1044},{discarded:1},{ahead:'none'}]) {
    const {ahead}=token17();
    Object.assign(ahead.steps.at(-1),change);
    assert.throws(()=>makeReplay(ahead,ahead,16),/GPU replay/);
  }
});
