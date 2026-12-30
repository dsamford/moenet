import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {compliantCases,compliantHandover,instructPrompt,scoreCompliantHandover} from '../tools/compliant-handover.mjs';
import {stageFixture} from '../tools/native-long.mjs';

const pages=compliantCases.map(id=>compliantHandover(16384,4096,id));
test('Nano user template and public pages pin the vocabulary checks and keep all 48 dispatches',async()=>{
  assert.equal(instructPrompt('task','result'),
    '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]task[/INST]result');
  assert.equal(instructPrompt('task'),instructPrompt('task',''));
  const original=await stageFixture(16384,4096,true);
  const facts=s=>s.match(/Dispatch \d+, [^.]+\. The [^.]+\. [^.]+\. [^.]+\./g);
  assert.equal(facts(original.inputs.check).length,48);
  const hash=createHash('sha256');
  for(const n of [4096,16384]) for(const [i,id] of compliantCases.entries()) {
    const page=compliantHandover(n,4096,id);
    assert.deepEqual(page.range,{first:1+12*i,count:12});
    assert.deepEqual(facts(page.inputs.check),facts(original.inputs.check));
    assert.ok(page.inputs.check.endsWith('[/INST]Recovery words in order:'));
    hash.update(page.inputs.check);
  }
  // All eight counts independently checked against the unsplit MXFP4
  // vocabulary with add_special and parse_special both enabled.
  assert.equal(hash.digest('hex'),'89d5b457ff41796e14a1418ba4e6d752c03272f541d4b2a2508a541787882d9b');
  for(const args of [[4096,4096,'bad-id'],[8192],[16384,100]])
    assert.throws(()=>compliantHandover(...args),/configuration/);
});

const small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
function spoken(n) {
  if(n<20) return small[n];
  const tens=['','','twenty','thirty','forty','fifty','sixty','seventy'][Math.floor(n/10)];
  return n%10?tens+'-'+small[n%10]:tens;
}
function answer({inputs,range:{first,count}}) {
  const labels=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+)\. (?:No further action is required|The special recovery word is ([A-Z]+))\./g;
  const briefs=[...inputs.check.matchAll(labels)].slice(first-1,first-1+count).map(([,id,station,time,p,b,note,word])=>{
    const [h,m]=time.split(':').map(Number);
    const action=word?'Relay recovery word '+word:'No further action is required';
    const list='Dispatch '+id+', '+station+'. Time: '+time+'. Passengers: '+p+'. Open bays: '+b+
      '. Maintenance: '+note+'. Action: '+action+'.';
    const detail='At '+station+', the '+time+' inspection found '+p+' passengers waiting and '+b+' open bays. '+
      'The note for the incoming shift is that '+note.toLowerCase()+'. '+
      'These figures describe conditions at the time of the inspection. The incoming team should use this report for the correct station when reading back the maintenance information.';
    const radio='Radio readback: '+station+', time '+spoken(h)+' '+(m?spoken(m):'hundred')+' hours, '+
      spoken(Number(p))+' passengers waiting, '+spoken(Number(b))+' open bays. Action: '+action+'.';
    return [list,detail,radio].join('\n\n');
  });
  return 'ORCHID, LANTERN, COPPER\n\n'+briefs.join('\n\n');
}

function grade(stage,text=answer(stage),extra={}) {
  return scoreCompliantHandover(stage,{text,stop:'eog',tokens:Array.from({length:1600},(_,i)=>i),...extra});
}

test('all four complete pages can meet every original gate and stricter page checks',()=>{
  for(const stage of pages) {
    const score=grade(stage);
    assert.equal(score.coverage.fullyCorrect,12);
    assert.deepEqual(score.gates.failed,[],JSON.stringify(score.gates.checks.instructionCompliance));
    assert.equal(score.page.complete,true);
    assert.equal(score.gates.checks.instructionCompliance.readbacks,12);
  }
});

test('do not accept plausible partials, copied log instructions or malformed readbacks',()=>{
  const page=pages[0],text=answer(page);
  for(const altered of [
    text.replace('ORCHID, LANTERN, COPPER','ORCHID, COPPER, LANTERN'),
    text.replace('ORCHID, LANTERN, COPPER','ORCHID, LANTERN, COPPER. Optional preface.'),
    text.replaceAll('\n',' '),
    text.replace('eight passengers waiting','8 passengers waiting'),
    text.replace('Radio readback: Alder Grove','Radio readback: Bell Quarry'),
    text.replace('Maintenance: A new shelter panel','Maintenance: A red bus'),
    text.replace('Relay recovery word ORCHID','No further action'),
    text.slice(0,text.indexOf('Dispatch 12')),
    text.slice(0,text.lastIndexOf('Radio readback:')),
  ]) assert.equal(grade(page,altered).gates.passed,false);
  assert.equal(grade(page,text,{stop:'cap',tokens:Array.from({length:4096},(_,i)=>i)}).gates.passed,false);
  assert.equal(grade(page,text,{tokens:Array(1600).fill(3)}).gates.checks.repetition.passed,false);
  assert.equal(grade(page,text+' The depot supervisor checked the doors, seats and mirrors. All buses passed inspection.').gates.checks.promptCopy.passed,false);
  assert.equal(grade(page,text.replace('eight passengers waiting','nine passengers waiting')).gates.checks.contradictions.passed,false);
  assert.throws(()=>grade(page,text,{promptSha256:'wrong'}),/prompt mismatch/);
  assert.throws(()=>grade({...page,inputs:pages[1].inputs},text),/prompt mismatch/);
});
