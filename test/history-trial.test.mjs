import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {qualityFixture,scoreQualityCase} from '../tools/quality-cases.mjs';
import {schedule,auditRounds,summarize,validateTimingStart,acceptance} from '../tools/history-trial.mjs';
import {workloadIds} from '../tools/history-workloads.mjs';

test('discarded extra guesses count against precision and row cost',()=>{
  const rows=[{accepted:3,proposals:Array(7)},{accepted:6,proposals:Array(7)},{accepted:1,proposals:[1]}];
  assert.deepEqual(acceptance(rows),{mtpOffered:9,mtpAccepted:8,extendedRounds:2,reachedRounds:1,
    unreachable:3,eligible:3,conditionalPrecision:2/3,rows:18});
  assert.equal(acceptance([rows[2]]).conditionalPrecision,null);
});

test('timing reports use ISO UTC strings and request numbers',()=>{
  const start=Date.parse('2026-01-01T00:00:00.123Z');
  const report={started:new Date(start).toISOString(),sites:[{options:{request:3}}]};
  validateTimingStart(report,start,3);
  assert.throws(()=>validateTimingStart(report,start+1,3));
  assert.throws(()=>validateTimingStart(report,start,2));
  assert.throws(()=>validateTimingStart({...report,started:'invalid'},start,3));
});

test('paired trial keeps the case constant and alternates who goes first',()=>{
  assert.deepEqual(schedule(['original','stock-json']).map(x=>x.label),['primer','original-fixed-4','original-extend','stock-json-extend','stock-json-fixed-4']);
  for(const ids of [[],['constructor'],['ledger','ledger']])assert.throws(()=>schedule(ids));
  const a={generated:11,decodeMs:100,rounds:4,bytes:100,proposed:0,hits:0,policy:'fixed-4',quality:true};
  const b={...a,policy:'extend',proposed:3,hits:2,rounds:3,decodeMs:80};
  const s=summarize([a,b,{...b,decodeMs:120},{...a,decodeMs:100}]);
  assert.equal(s.gain,0);
  assert.equal(s.pooled.extend.precision,2/3);
});
test('workload prompts stay pinned at the calibrated Nano lengths',()=>{
  const h=createHash('sha256');
  for(const id of workloadIds)for(const n of [4096,16384]){
    const f=qualityFixture(id,n,4096);
    assert.equal(f.promptTokens,n);
    assert.ok(f.inputs.check.startsWith('[MODEL_SETTINGS]'));
    h.update(f.inputs.check);
    assert.throws(()=>qualityFixture(id,n,64));
  }
  assert.equal(h.digest('hex'),'5032df9e0441f8d378ed0240174af748102e689eee70e7ece0505770e3137381');
});
test('strict workload comparisons reject executable additions, duplicates and wrong facts',()=>{
  const stage=qualityFixture('python-tests',16384,4096);
  const lines=Array.from({length:24},(_,i)=>'assert enabled("sensor_'+String(11+i).padStart(3,'0')+'", '+(10+23*i%83)+') is True');
  const score=rows=>scoreQualityCase(stage,{stop:'eog',text:rows.join('\n'),tokens:[2]}).gates.passed;
  assert.equal(score(lines),true);
  assert.equal(score(lines.with(3,lines[4])),false);
  assert.equal(score([...lines,'print(0)']),false);
  assert.equal(score(lines.toReversed()),false);
  assert.equal(score(lines.with(0,lines[0].replace('10)','11)'))),false);
});
test('history audit validates exactly the sampled prefix and full rollback of rejected suffixes',()=>{
  const tokens=[0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5,6,7,90,91];
  const steps=[];
  for(let i=1;i<13;i++)steps.push({position:16383+i,proposals:[99,98,97,96],committed:1,accepted:0,trimmed:4,extendProposed:0,extendAccepted:0});
  steps.push({position:16396,proposals:[3,4,5,6,7,8,9],committed:6,accepted:5,trimmed:2,extendProposed:3,extendAccepted:1});
  steps.push({position:16402,proposals:[91],committed:1,accepted:1,trimmed:0,extendProposed:0,extendAccepted:0});
  const r={draftPolicy:'extend',extendPolicyVersion:2,decodeSweeps:steps.length,steps,tokens,outputTokens:64,generatedTokens:tokens.length,stop:'eog'};
  assert.deepEqual(auditRounds(r,'extend'),{proposed:3,hits:1});
  assert.throws(()=>auditRounds({...r,extendPolicyVersion:1},'extend'));
  steps.at(-2).proposals[5]=90;
  assert.throws(()=>auditRounds(r,'extend'));
});
