import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {flashCoverage,flashPrefix,flashRoute,flashFilesForSite} from '../runtime/wan/flash-runtime.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {flashLicense} from '../runtime/wan/flash-model.mjs';
const input=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
const {session}=flashRoute(input,{epoch:1,manifestSha256:'1d'.repeat(32)});
test('capacity trial checks exact token count, every checkpoint, MTP work and early EOG',()=>{
  const context=1048576,outputTokens=4096;
  const promptTokens=flashPrefix({outputTokens,fillContextFromPrefix:true},context);
  assert.equal(promptTokens,1044480);
  assert.equal(flashPrefix({outputTokens:2},context),undefined);
  for(const v of [true,3,'4096',4097,0,5.1])
    assert.throws(()=>flashPrefix({outputTokens:v,fillContextFromPrefix:true},context));
  assert.throws(()=>flashPrefix({outputTokens,fillContextFromPrefix:1},context));
  const digest='ab'.repeat(32);
  const report={promptTokens,generatedTokens:4096,k:3,method:'mtp',drafted:18,accepted:5,
    prefixes:Array.from({length:promptTokens/64},(_,i)=>[64*(i+1),19,digest]),tokens:[19],logitHashes:[digest]};
  const coverage=flashCoverage(report,session,promptTokens);
  assert.equal(coverage.used,context);
  assert.ok(coverage.filled&&coverage.mtpExercised);
  assert.equal(coverage.checkpoints,16320);
  assert.equal(flashCoverage({...report,generatedTokens:7},session,promptTokens).filled,false);
  assert.equal(flashCoverage({...report,drafted:0},session,promptTokens).mtpExercised,false);
  assert.throws(()=>flashCoverage({...report,promptTokens:8},session,promptTokens));
  assert.throws(()=>flashCoverage({...report,k:0},session,promptTokens));
  assert.throws(()=>flashCoverage({...report,tokens:[42]},session,promptTokens));
  report.prefixes.splice(13,1);
  assert.throws(()=>flashCoverage(report,session,promptTokens));
});

test('local caches require the assigned shards, MTP only at the coordinator and tail only at the final site',()=>{
  const m={...flashPins,license:{...flashLicense,file:'MISTRAL-LICENSE.md'}};
  const [left,right]=session.sites.map((_,i)=>flashFilesForSite(m,session,i));
  assert.deepEqual(left.slice(-2),[m.spine,m.mtp]);
  assert.equal(right.at(-1),m.tail);
  assert.deepEqual([...left.slice(1,-2),...right.slice(1,-1)],m.layers);
});
