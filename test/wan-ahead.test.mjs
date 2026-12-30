import test from 'node:test';
import assert from 'node:assert/strict';
import {aheadSuffix} from '../runtime/wan/wan-history.mjs';
import {maxDepth,methodFor,validate} from '../runtime/wan/decoder.mjs';

const key=[1,2],mtp=[3,4,5,6],suffix=[7,8,9],block=[...key,...mtp,...suffix];
const prefix=[...block,...key],full=[...mtp,...suffix];

test('extend looks up one prior complete six-token match, with no overlapping or future rows',()=>{
  assert.deepEqual(aheadSuffix(prefix,mtp,7),suffix);
  assert.deepEqual(aheadSuffix([...block,...block.slice(0,6),10,11,12,...key],mtp,7),[10,11,12]);
  assert.deepEqual(aheadSuffix(prefix,mtp,6),[]);
  assert.deepEqual(aheadSuffix(prefix,mtp.slice(0,3),7),[]);
  assert.deepEqual(aheadSuffix(prefix,mtp.with(3,0),7),[]);
  assert.deepEqual(aheadSuffix(prefix.with(0,0),mtp,7),[]);
  assert.deepEqual(aheadSuffix(Array(10).fill(7),Array(4).fill(7),7),[]);
  assert.deepEqual(aheadSuffix(Array(11).fill(7),Array(4).fill(7),7),[7,7,7]);
});

// Force a known history by rejecting every early MTP guess. In the
// extended batch keep precisely hits rows, then feed the correction
// through the unextended final batch. A stop token must never be extended.
function trace(hits) {
  const tokens=[...prefix,...full.slice(0,hits),500,501];
  const steps=[];
  function add(proposals,accepted,committed=accepted+1) {
    const draft=proposals.length,n=Math.min(draft,4);
    steps.push({proposals,draft,accepted,committed,replay:0,trimmed:draft-accepted,
      extendProposed:draft-n,extendAccepted:Math.max(0,accepted-n),
      gaps:Array(n).fill(1000),ms:100,elapsedUs:100000,draftMs:n,draftUs:n*1000});
  }
  for(let i=1;i<prefix.length;i++) add([600,600,600,600],0);
  add([...full],hits);
  add([501],1,1);
  return {method:'extend',steps,tokens,generatedTokens:tokens.length,promptTokens:16,
    firstTokenMs:10,wallMs:1300,syncRows:16+tokens.length-2,syncMs:1,draftMs:45,
    eog:[501],stop:'eog',logitHashes:tokens.map(()=>'a'.repeat(64)),checkpointBytes:0};
}

test('extend audits every rejection boundary, target correction and full acceptance',()=>{
  assert.equal(maxDepth('extend'),7);
  assert.equal(methodFor('extend'),'extend');
  for(let hits=0;hits<=7;hits++) {
    const row=trace(hits);
    const result=validate(row,'extend',64,7);
    assert.equal(result.accepted,hits+1);
    assert.equal(result.trimmed,40+7-hits);
    assert.equal(result.passes,row.steps.length);
  }
});

test('at the output cap, preserve a target bonus with no extension or extra pass',()=>{
  const row=trace(4);
  row.steps.pop();
  row.tokens.pop();
  row.logitHashes.pop();
  row.generatedTokens--;
  row.syncRows=16+prefix.length-1;
  row.stop='cap';
  row.draftMs--;
  Object.assign(row.steps.at(-1),{proposals:mtp,draft:4,trimmed:0,extendProposed:0});
  const result=validate(row,'extend',row.tokens.length,7);
  assert.equal(result.passes,row.steps.length);
  assert.equal(result.accepted,4);
});

test('extend refuses a fabricated suffix, missing audit evidence or insufficient rollback',()=>{
  assert.throws(()=>validate(trace(2),'extend',64,3),/rollback/);
  for(const invalid of [{extendProposed:0},{extendAccepted:1},{extendAccepted:undefined},
    {proposals:full.with(6,123)},{gaps:Array(7).fill(1)},
    {proposals:mtp,draft:4,trimmed:2,extendProposed:0},
    {draft:3,proposals:mtp.slice(0,3),gaps:[1,2,3],trimmed:1,extendProposed:0}]) {
    const row=trace(2);
    Object.assign(row.steps.at(-2),invalid);
    assert.throws(()=>validate(row,'extend',64,7),/extend|extending|policy|gaps/);
  }
  const row=trace(2);
  row.tokens[0]=123;
  assert.throws(()=>validate(row,'extend',64,7),/extend|extending/);
  assert.throws(()=>validate({...trace(2),logitHashes:undefined},'extend',64,7),/evidence/);
});
