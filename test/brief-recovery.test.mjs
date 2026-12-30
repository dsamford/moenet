import {createHash} from 'node:crypto';
import test from 'node:test';
import assert from 'node:assert/strict';
import {briefFactsCases,briefFactsFixture,scoreBriefFacts} from '../tools/brief-renderer.mjs';
import {recoverBriefLabel} from '../tools/brief-recovery.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';

const sha=s=>createHash('sha256').update(s).digest('hex');
// Synthetic, text-sensitive tokenization for unit tests. No GPU or GGUF.
function tokenize(text,prompt=false) {
  const count=prompt?16384:text.length>4000?1900:598;
  const base=1000+parseInt(sha(text).slice(0,4),16);
  return Array.from({length:count},(_,i)=>base+i);
}
function sample(name='brief-facts') {
  const fixture=briefFactsFixture(16384,4096,name);
  const prompt=fixture.inputs.check,promptIds=tokenize(prompt,true);
  const pattern=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+\.) ([^.]+\.)/g;
  const facts=[...prompt.matchAll(pattern)].slice(fixture.range.first-1,fixture.range.first+11);
  const clean=' ORCHID, LANTERN, COPPER\n\n'+facts.map(([,id,s,t,p,b,m,a])=>
    'Dispatch '+id+', '+s+'\nTime: '+t+'\nPassengers: '+p+'\nOpen bays: '+b+'\nMaintenance: '+m+'\nAction: '+a).join('\n\n');
  const raw=clean.replace('Passengers: '+facts[2][4]+'\n','Passacters: '+facts[2][4]+'\n');
  function report(text=raw) {
    const tokens=[...tokenize(text),2];
    return {kind:'moenet-local-original-v1',name,modelSha256:gpuModel('mxfp4').sha256,
      promptSha256:sha(prompt),promptTokens:16384,promptIds,promptIdsSha256:sha(JSON.stringify(promptIds)),
      addSpecial:true,parseSpecial:true,text,tokens,generatedTokens:tokens.length,outputTokens:4096,
      stopType:'eos',stop:'eog',naturalEnd:true,capped:false};
  }
  return {fixture,clean,raw,report};
}
const options={recoverLabel:true,tokenize};

test('one isolated label change yields a separate verified page and retains the failed score',async()=>{
  for(const name of briefFactsCases) {
    const {fixture,report,clean}=sample(name),row=report(),before=structuredClone(row);
    const audit=await recoverBriefLabel(row,options);
    assert.deepEqual(row,before);
    assert.equal(audit.countsAsModelPass,false);
    assert.equal(audit.generatedByModel,false);
    assert.deepEqual(audit.raw.quality,scoreBriefFacts(fixture,row));
    assert.deepEqual(audit.raw.quality.gates.failed,['instructionCompliance']);
    assert.equal(audit.raw.textSha256,sha(before.text));
    assert.equal(audit.raw.tokenSha256,sha(JSON.stringify(before.tokens)));
    assert.deepEqual(audit.audit.edit,{dispatch:fixture.range.first+2,line:19,from:'Passacters',to:'Passengers',
      start:4,before:'act',after:'eng'});
    assert.equal(audit.normalized.text,clean);
    assert.equal(audit.normalized.quality.gates.passed,true);
    assert.equal(audit.rendered.input.textSha256,sha(clean));
    assert.equal(audit.rendered.generatedByModel,false);
    assert.equal(audit.rendered.quality.gates.passed,true);
    assert.equal(audit.rendered.quality.page.complete,true);
    assert.equal(audit.rendered.quality.gates.checks.instructionCompliance.readbacks,12);
  }
});

test('rejects any factual error, ordering change, extra text, missing record or second typo',async()=>{
  const {report,raw,clean}=sample(),parts=raw.split('\n\n');
  let calls=0;
  for(const text of [
    clean,raw.replace('Passacters','Passengers signed'),raw.replace('Passacters','Time'),
    raw.replace('Passacters','Passxxxxrs'),raw.replace('Passacters','Passangars'),
    raw.replace('Passacters','Pass.engers'),raw.replace('Time:','Tme:'),raw.replace('Action:','Acton:'),
    raw.replace('Alder Grove','Cedar Wharf'),raw.replace('06:30','07:30'),raw.replace('42','41'),
    raw.replace('42','42.0'),raw.replace('Open bays: 2','Open bays: 4'),raw.replace('Thursday','Sunday'),
    raw.replace('word is ORCHID','word is COPPER'),raw.replace('ORCHID, LANTERN','LANTERN, ORCHID'),
    raw.replace('No further action is required.','No further action is required. Cancel service.'),
    raw.replace('Dispatch 3','Dispatch 2'),[parts[0],parts[2],parts[1],...parts.slice(3)].join('\n\n'),
    parts.slice(0,-1).join('\n\n'),raw+'\n\n'+parts[1],raw+'\nActually, cancel service.'
  ]) await assert.rejects(recoverBriefLabel(report(text),{recoverLabel:true,tokenize(){calls++;}}));
  assert.equal(calls,0);
});

test('requires explicit opt-in and verifiable raw prompt, token, stop and model evidence',async()=>{
  const {report}=sample(),row=report();
  await assert.rejects(recoverBriefLabel(row,{tokenize}),/Explicit/);
  for(const override of [{modelSha256:'x'},{promptSha256:'x'},{promptIdsSha256:'x'},
    {tokens:row.tokens.toSpliced(0,1,777)},{tokens:row.tokens.toSpliced(-1,1,3)},
    {generatedTokens:20},{stop:'cap'},{capped:true},{naturalEnd:false},{parseSpecial:false}])
    await assert.rejects(recoverBriefLabel({...row,...override},options));
  const ids=row.promptIds.toSpliced(0,1,3);
  await assert.rejects(recoverBriefLabel({...row,promptIds:ids,promptIdsSha256:sha(JSON.stringify(ids))},options),
    /original evidence/);
  for(const fail of [3,4]) {
    let call=0;
    await assert.rejects(recoverBriefLabel(row,{recoverLabel:true,
      tokenize:(...args)=>++call===fail?Array(1300).fill(4):tokenize(...args)}),/validation|repetition/);
  }
});
