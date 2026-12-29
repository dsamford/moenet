import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {stageFixture,stageContext,stages,maxStageOutput} from '../tools/native-long.mjs';
import {maxContext} from '../runtime/wan/network.mjs';
import {scoreHandover} from '../tools/gpu-quality.mjs';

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
