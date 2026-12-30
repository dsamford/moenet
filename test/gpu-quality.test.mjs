import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {stageFixture,stageContext,stages,maxStageOutput} from '../tools/native-long.mjs';
import {maxContext} from '../runtime/wan/network.mjs';
import {scoreHandover,scoreSavedHandover} from '../tools/gpu-quality.mjs';

const fixture=await stageFixture(16384,256);
const answer='ORCHID, LANTERN, COPPER.';
const hash=f=>createHash('sha256').update(f.inputs.check).digest('hex');
const sample=(text,extra={},f=fixture)=>scoreHandover(f,{
  tokens:Array.from({length:f.cap},(_,i)=>i),stop:'cap',text,...extra
});

test('the 16K prompt changes only for sustained generation and stays fixed across longer caps',async()=>{
  // Both prompt digests checked at 16,384 tokens with the pinned Nano vocabulary.
  const original=await stageFixture(16384);
  assert.equal(hash(original),'c0252eccd3e083b786dc5eaf58acb7fc2ff0379bb3da295f37d6fac2e3284fb9');
  assert.equal(hash(fixture),'6869c09dd1393ed878cae549c0fcb3065a11afb51873e994c66bd8c626a71597');
  assert.match(fixture.inputs.check,/detailed numbered handover for all 48 stations/);
  assert.equal(fixture.context,32768);
  for(const cap of [17,64,1024,maxStageOutput]) {
    const longer=await stageFixture(16384,cap);
    assert.equal(hash(longer),hash(fixture));
    assert.equal(longer.cap,cap);
  }
  assert.equal(stageContext(1000000,maxStageOutput),maxContext);
  assert.equal(stageContext(maxContext-256,256),maxContext);
  assert.throws(()=>stageContext(stages.at(-1),256),/context/);
  assert.throws(()=>stageContext(maxContext-257,257),/prompt length/);
  for(const bad of [1,1.5,'256',NaN,maxStageOutput+1]) assert.throws(()=>stageContext(16384,bad),/output-tokens/);
});

test('extended handover replaces filler and keeps the same sources, primer and measurement prompt',async()=>{
  const primer=await stageFixture(16384,256,true);
  const measured=await stageFixture(16384,4096,true);
  assert.equal(primer.extended,true);
  assert.equal(primer.inputs.check,measured.inputs.check);
  // Measured at exactly 16384 tokens with the pinned Nano tokenizer.
  assert.equal(hash(measured),'eb2479129290d1c09e493b108adaf6452dee8558fa4d5db39f30189b109d09b6');
  assert.equal(sample(answer,{},measured).recovery.exact,true);
  const dispatches=f=>f.inputs.check.match(/Dispatch \d+, [^.]+\. The [^.]+\. [^.]+\. [^.]+\./g);
  assert.equal(dispatches(measured).length,48);
  assert.deepEqual(dispatches(measured),dispatches(fixture));
  await assert.rejects(stageFixture(16384,16,true),/more than 16/);
});

test('all 48 dispatches and three recovery words are scored from the actual prompt',()=>{
  const {check}=fixture.inputs;
  const text=answer+' '+check.slice(check.indexOf('Dispatch 1,'),check.indexOf('End of handover'));
  const quality=sample(text);
  assert.equal(quality.recovery.exact,true);
  assert.equal(quality.coverage.fullyCorrect,48);
  assert.equal(quality.coverage.complete,48);
  assert.equal(quality.coverage.inOrder,true);
  assert.deepEqual(quality.conflicts,[]);
  assert.deepEqual(quality.verbatim,{maintenance:48,maintenanceExpected:48,action:45,actionExpected:45});
  for(const field of Object.values(quality.fields)) {
    assert.deepEqual(field,{correct:48,conflicting:0,unknown:0,accuracy:1});
  }
  const edited={...fixture,inputs:{check:check.replace('recorded 8 passengers','recorded 9 passengers')
    .replace('word is ORCHID','word is TULIP')}};
  const changed=sample(text,{},edited);
  assert.equal(changed.recovery.exact,false);
  assert.deepEqual(changed.conflicts,[{id:1,field:'passengers',expected:9,observed:[8]}]);
});

test('strict recovery order, case and formatting are independent of fact coverage',()=>{
  const q=sample(' **ORCHID**, **LANTERN**, **COPPER**.\nHandover note:');
  assert.equal(q.recovery.exact,true);
  assert.equal(q.coverage.mentioned,0);
  assert.equal(q.fields.time.accuracy,null);
  assert.equal(q.coverage.inOrder,null);
  for(const wrong of ['ORCHID, COPPER, LANTERN.',answer.toLowerCase(),'ORCHID, LANTERN, COPPER, PEAR.',
    'ORCHID LANTERN COPPER', 'Wrong. '+answer]) assert.equal(sample(wrong).recovery.exact,false);
});

test('capped partial answers include only explicitly observed station facts',()=>{
  const q=sample(answer+'\n1. **Dispatch 1: Alder Grove**\nTime: 06:00\nPassengers waiting: 8\nOpen bays: 1\n'+
    '2) Bell Quarry — 6:15 AM. 25 passengers, 6 open bays.\n'+
    '3. Cedar Wharf — 06:30. Passengers: 4');
  assert.deepEqual(q.generation,{requested:256,generated:256,stop:'cap',hitCap:true});
  assert.equal(q.coverage.mentioned,3);
  assert.equal(q.coverage.complete,2);
  assert.deepEqual(q.coverage.partial,[{id:3,unknown:['passengers','openBays']}]);
  assert.deepEqual(q.fields.passengers,{correct:2,conflicting:0,unknown:46,accuracy:1});
  assert.deepEqual(q.conflicts,[]);
  const stopped=sample('Dispatch 2, Bell Quarry. 25 passengers. Open bays: 6',{tokens:[1,2],stop:'eog'});
  assert.equal(stopped.generation.hitCap,false);
  assert.equal(stopped.fields.openBays.correct,1);
  assert.throws(()=>sample(answer,{tokens:[1,2]}),/completion/);
});

test('wrong values and repeated dispatches cannot improve the score',()=>{
  const q=sample(answer+'\nDispatch 2, Cedar Wharf. 06:30. 25 passengers and 6 open bays.\n'+
    'Dispatch 1, Alder Grove. 06:00. 8 passengers and 1 open bay.\n'+
    'Dispatch 2, Bell Quarry. 06:15. 26 passengers and 2 open bays.\n'+
    'Dispatch 49, Elsewhere. 6:30. 25 passengers and 6 open bays.');
  assert.equal(q.coverage.mentioned,2);
  assert.equal(q.coverage.inOrder,false);
  assert.deepEqual(q.coverage.duplicates,[2]);
  assert.deepEqual(q.coverage.unexpected,[49]);
  assert.equal(q.coverage.fullyCorrect,1);
  assert.deepEqual(q.conflicts.map(c=>[c.id,c.field]),[[2,'station'],[2,'time'],[2,'passengers'],[2,'openBays']]);
  for(const f of Object.values(q.fields)) assert.equal(f.accuracy,0.5);
});

test('repeated lines and repeated token windows are visible as independent diagnostics',()=>{
  const q=sample('Dispatch 1, Alder Grove. 8 passengers waiting.\n'.repeat(2),
    {tokens:Array(32).fill(7),stop:'eog'});
  assert.deepEqual(q.repetition,{total16Grams:17,repeated16Grams:16,repeatedLines:1});
  assert.equal(q.fields.passengers.correct,1);
  assert.deepEqual(q.coverage.duplicates,[1]);
});

const extended=await stageFixture(16384,256,true);
const brief=answer+'\n1. Dispatch 1, Alder Grove. Inspection time: 06:00. '+
  'Passengers waiting: 8. Open bays: 1. Maintenance notes: A new shelter panel is scheduled for Thursday. '+
  'Required action: No further action is required.\n\n'+
  'The inspection at Alder Grove recorded eight people waiting to travel and a single open bay at the station. '+
  'The maintenance team has scheduled a new panel for the shelter on Thursday. '+
  'That is the maintenance item recorded for the incoming shift in the inspection report. No additional action is required at the station.\n\n'+
  'Radio readback: Alder Grove, inspection at zero six hundred hours, eight passengers waiting, one open bay, no further action required.';
const gate=(text,extra)=>sample(text,extra,extended).gates;

test('extended instructions are scored per finished station and tolerate paraphrase',()=>{
  const clipped=brief+'\n2. Dispatch 2, Bell Quarry. Inspection time: 06:';
  const good=gate(clipped);
  assert.equal(good.passed,true);
  assert.deepEqual(good.failed,[]);
  assert.equal(good.checks.instructionCompliance.checked,1);
  assert.equal(good.checks.instructionCompliance.excludedPartial,true);
  assert.equal(gate(brief.replace('Radio readback:', 'Read-back —')).passed,true);
  assert.deepEqual(gate(brief,{stop:'eog'}).failed,['instructionCompliance']);
  for(const text of [answer,brief.replace('Inspection time: 06:00.', 'Six in the morning.'),
      brief.replaceAll('\n\n',' '),brief.replace('eight passengers','8 passengers'),
      brief.replace('ORCHID','COPPER'),brief.replace('Dispatch 1','Dispatch 2'),
      brief.replace('The inspection at Alder Grove recorded eight people waiting to travel and a single open bay at the station. ','')])
    assert.equal(gate(text).checks.instructionCompliance.passed,false);
  assert.equal(sample(brief).gates,undefined);
});

test('the prompt itself cannot supply a valid readback and copied sources fail even once',()=>{
  const prompt=extended.inputs.check;
  const instructions=prompt.slice(prompt.indexOf('Write 100 to 120 words'));
  const copied=gate(answer+' '+prompt.slice(prompt.indexOf('Dispatch 1,'),prompt.indexOf('Dispatch 2,'))+
    instructions.toUpperCase().replaceAll(',',''));
  assert.equal(copied.checks.promptCopy.instructionEcho,true);
  assert.equal(copied.checks.promptCopy.dispatchCopy,true);
  assert.equal(copied.checks.instructionCompliance.readbacks,0);
  assert.equal(gate(brief).checks.promptCopy.passed,true);
  assert.equal(gate(brief+' The depot supervisor checked the doors, seats and mirrors. All buses passed inspection.')
    .checks.promptCopy.depotCopy,true);
});

test('spoken readback errors and contradictory repeated dispatches fail independently',()=>{
  const wrongStation=gate(brief.replace('Radio readback: Alder Grove','Radio readback: Bell Quarry'));
  assert.deepEqual(wrongStation.checks.contradictions.readbackConflicts,
    [{id:1,field:'station',expected:'Alder Grove',observed:['Bell Quarry'],source:'readback'}]);
  const mistaken=brief.replace('zero six hundred','zero seven hundred').replace('one open bay','twenty-five open bays');
  const result=gate(mistaken);
  assert.deepEqual(result.failed,['contradictions']);
  assert.deepEqual(result.checks.contradictions.readbackConflicts,[
    {id:1,field:'time',expected:'06:00',observed:['07:00'],source:'readback'},
    {id:1,field:'openBays',expected:1,observed:[25],source:'readback'}
  ]);
  const duplicate=gate(brief+'\nDispatch 1, Alder Grove. There are now 9 passengers.');
  assert.equal(duplicate.checks.contradictions.passed,false);
  assert.deepEqual(duplicate.checks.contradictions.fieldConflicts,
    [{id:1,field:'passengers',expected:8,observed:[8,9]}]);
  assert.equal(duplicate.checks.instructionCompliance.ordered,false);
});

test('radio times can omit hours while retaining spoken fields and contradiction checks',()=>{
  assert.equal(gate(brief.replace('zero six hundred hours','zero six hundred')).passed,true);
  const second=answer+'\nDispatch 2, Bell Quarry. Radio readback: Bell Quarry, inspection at zero six fifteen, '+
    'twenty-five passengers waiting, six open bays, recovery word ORCHID.';
  for(const clock of ['zero six fifteen','zero six fifteen hours','six fifteen hrs']) {
    const {instructionCompliance,contradictions}=gate(second.replace('zero six fifteen',clock)).checks;
    assert.equal(instructionCompliance.readbacks,1);
    assert.equal(contradictions.passed,true);
  }
  const wrong=gate(second.replace('zero six fifteen','zero six forty-five'));
  assert.deepEqual(wrong.checks.contradictions.readbackConflicts,
    [{id:2,field:'time',expected:'06:15',observed:['06:45'],source:'readback'}]);
  for(const text of [second.replace('zero six fifteen','06:15'),second.replace('twenty-five','25')])
    assert.equal(gate(text).checks.instructionCompliance.readbacks,0);
});

test('bare spoken times must be separate from passenger counts and unrelated numbers',()=>{
  for(const phrase of ['zero six','six eight passengers','routes six fifteen']) {
    const result=gate(brief.replace('inspection at zero six hundred hours',phrase));
    assert.equal(result.checks.instructionCompliance.readbacks,0,phrase);
    assert.equal(result.checks.contradictions.passed,true,phrase);
  }
});

test('repetition gate detects non-overlapping long loops and repeated short windows',()=>{
  const block=Array.from({length:128},(_,i)=>i);
  const long=gate(brief,{tokens:[...block,...block]});
  assert.deepEqual(long.failed,['repetition']);
  assert.equal(long.checks.repetition.longestRepeatedSpanTokens,128);
  const short=gate(brief,{tokens:Array(100).fill(123),stop:'eog'});
  assert.equal(short.checks.repetition.longestRepeatedSpanTokens,50);
  assert.equal(short.checks.repetition.passed,false);
});

test('offline grading verifies the prompt and recomputes gates on pre-gate reports',async()=>{
  const report={workload:'extended-handover',promptTokens:16384,promptSha256:hash(extended),outputTokens:256,
    generatedTokens:256,stop:'cap',text:brief,tokens:Array.from({length:256},(_,i)=>i),quality:{gates:{passed:false}}};
  assert.deepEqual(await scoreSavedHandover(report),sample(brief,{},extended));
  await assert.rejects(scoreSavedHandover({...report,promptSha256:hash(fixture)}),/prompt/);
  await assert.rejects(scoreSavedHandover({...report,workload:undefined}),/handover/);
  await assert.rejects(scoreSavedHandover({...report,generatedTokens:3}),/handover/);
});
