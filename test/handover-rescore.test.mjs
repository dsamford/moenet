import test from 'node:test';
import assert from 'node:assert/strict';
import {compliantHandover,scoreCompliantHandover} from '../tools/compliant-handover.mjs';
import {rescoreHandoverPage} from '../tools/handover-rescore.mjs';

const page=compliantHandover(4096);
const first='Dispatch 1, Alder Grove\nTime: 06:00\nPassengers: 8\nOpen bays: 1\n\n'+
  'A new shelter panel is scheduled for Thursday.\n\n'+
  'Radio readback: Alder Grove, zero six zero zero, eight passengers, one open bay, no further action required.';
const second='Dispatch 2, Bell Quarry\nTime: 06:15\nPassengers: 25\nOpen bays: 6\n\n'+
  'The supervisor checked the ramp and replaced one worn sign.\n\n'+
  'Radio readback: Bell Quarry, zero six one five, twenty-five passengers, six open bays, relay ORCHID.';
const row=text=>({text,stop:'eog',tokens:[1,2,3,4]});
const grade=(text,stage=page)=>rescoreHandoverPage(stage,row(text)).corrected;

test('recognize digit clocks and numbered headings without changing original evidence or gates',()=>{
  const report=row('ORCHID, LANTERN, COPPER\n\n1. **'+first+'**\n\n2) **'+second+'**');
  report.quality={gates:{passed:true}};
  const original=structuredClone(report);
  const {raw,corrected}=rescoreHandoverPage(page,report);
  assert.deepEqual(report,original);
  assert.deepEqual(raw,scoreCompliantHandover(page,report));
  assert.equal(raw.gates.passed,false);
  assert.equal(raw.gates.checks.instructionCompliance.readbacks,0);
  assert.equal(raw.page.records.filter(r=>r.threeBlocks).length,1);
  assert.equal(corrected.threeBlocks,2);
  assert.equal(corrected.readbacks,2);
  assert.equal(corrected.correctReadbacks,2);
  assert.deepEqual(corrected.readbackConflicts,[]);
  assert.throws(()=>rescoreHandoverPage(page,{...report,promptSha256:'bad'}),/prompt mismatch/);
  assert.throws(()=>rescoreHandoverPage({...page,inputs:{check:'bad'}},report),/prompt mismatch/);
});

test('spoken times need an unambiguous, complete, valid clock field',()=>{
  for(const clock of ['zero six fifteen','time: zero six fifteen','inspection at six fifteen hours',
    'time zero six one five hours','zero-six-one-five'])
    assert.equal(grade(second.replace('zero six one five',clock)).correctReadbacks,1,clock);
  for(const clock of ['06:15','zero six','zero six one','zero six one five six','zero six six zero',
    'two four zero zero','route zero six one five','zero six one five passengers'])
    assert.equal(grade(second.replace('zero six one five',clock)).readbacks,0,clock);
  assert.equal(grade(second.replace('zero six one five, twenty-five','zero six one five')).readbacks,0);
  assert.equal(grade(first.replace('eight passengers','8 passengers')).readbacks,0);
  assert.equal(grade(first.replace('Radio readback: Alder Grove','Radio readback: Alder Groves')).readbacks,0);
  assert.equal(grade(first.replace('Radio readback:','')).readbacks,0);
  assert.equal(grade(first+'\nRadio readback: repeated.').readbacks,0);
});

test('relay requires the correct word for the given dispatch on each page',()=>{
  for(const action of ['relay','do not relay ORCHID','relay ORCHIDAL','relay COPPER',
    'relay COPPER, relay ORCHID','no further action, relay ORCHID','no further action required'])
    assert.equal(grade(second.replace('relay ORCHID',action)).readbacks,0,action);
  assert.equal(grade(second.replace('relay ORCHID','relay recovery word ORCHID')).correctReadbacks,1);
  const another=compliantHandover(4096,4096,'handover-briefs-2');
  const later='Dispatch 24, York Steps\n\nInspection.\n\nRadio readback: York Steps, '+
    'one one four five, twenty-one passengers, eight open bays, relay LANTERN.';
  assert.equal(grade(later,another).correctReadbacks,1);
  assert.equal(grade(later.replace('LANTERN','ORCHID'),another).readbacks,0);
});

test('a recognized radio message can conflict with the source and never repairs the field list',()=>{
  const altered=second.replace('zero six one five','zero six three zero')
    .replace('six open bays','two open bays').replace('twenty-five passengers','twenty-six passengers');
  const corrected=grade(altered);
  assert.equal(corrected.readbacks,1);
  assert.equal(corrected.correctReadbacks,0);
  assert.deepEqual(corrected.readbackConflicts.map(({field,expected,observed})=>[field,expected,observed]),[
    ['time','06:15',['06:30']],['passengers',25,[26]],['openBays',6,[2]]]);
  const duplicated=second.replace('Open bays: 6','Open bays: 1\nOpen bays: 6');
  const {raw,corrected:counts}=rescoreHandoverPage(page,row(first+'\n\nDispatch 2, Bell Quarry\nTime: 1. '+first+'\n\n'+duplicated));
  assert.equal(raw.gates.checks.contradictions.passed,false);
  assert.equal(counts.checked,4);
  assert.equal(counts.threeBlocks,3);
  assert.equal(counts.correctReadbacks,3);
  assert.equal(grade(first+'\n\n2. A stray numbered paragraph.').threeBlocks,0);
});
