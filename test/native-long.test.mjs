import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {checkLong} from '../tools/check-native-long.mjs';
import {validateControl} from '../tools/native-long.mjs';
import {verify} from '../tools/native-parity.mjs';

const saved=JSON.parse(await readFile(new URL('../results/native-long.json',import.meta.url),'utf8'));

test('the native chain matches local greedy across the indexer boundary and after real rejections',async()=>{
  const proof=await checkLong(saved);
  assert.equal(proof.layout,'direct');
  assert.equal(proof.routedLayers,28);
  assert.equal(proof.promptTokens,2174);
  assert.equal(proof.matchedTokens,48);
  assert.equal(proof.matchedLogits,48);
  assert.deepEqual(saved.mixed.batches.slice(31,34),[[1984,64],[2048,64],[2112,62]]);
  assert.equal(saved.mixed.batches[34][0],2174);
  assert.ok(proof.accepted>0&&proof.rollbacks>0);
  assert.match(saved.local.text.trim(),/^ORCHID, LANTERN, COPPER/);
});

test('a success flag cannot hide wrong decisions, stale prompt text or incomplete worker execution',async()=>{
  for(const change of [
    r=>r.mixed.tokens[24]++,
    r=>r.mixed.logitHashes[37]='f'.repeat(64),
    r=>r.inputs.check+=' ',
    r=>r.identity.promptSha256='a'.repeat(64),
    r=>r.local.logitHashes.pop(),
    r=>r.mixed.stop='eog',
    r=>r.mixed.text+='!',
    r=>r.workers[1].platform='win32',
    r=>r.workers[3].blocks[0]=3,
    r=>r.workers[0].cacheBytes++,
    r=>r.mixed.visits[3]--,
    r=>r.mixed.batches[32][0]++,
    r=>r.mixed.batches[35+r.mixed.steps.findIndex(s=>s.trimmed>0)][0]++,
    r=>r.mixed.steps.find(s=>s.trimmed>0).trimmed--,
    r=>r.mixed.steps.find(s=>s.accepted>0).proposals[0]++
  ]) {
    const altered=structuredClone(saved);
    change(altered);
    await assert.rejects(checkLong(altered));
  }
});

test('a reusable control requires the same engine, parameters and complete greedy evidence',()=>{
  const {identity,local}=saved;
  assert.equal(validateControl({identity,local},identity),local);
  for(const patch of [{threads:0},{context:8192},{modelSha256:'0'.repeat(64)},{engine:{}}])
    assert.throws(()=>validateControl(saved,{...identity,...patch}),/incompatible/);
  for(const patch of [{k:3},{tokens:[]},{stop:'eog'},{promptTokens:2048},{accepted:1}])
    assert.throws(()=>validateControl({identity,local:{...local,...patch}},identity),/Incomplete/);
});

test('the regression run rejects conflicting or synthetic options before loading a model',async()=>{
  for(const options of [{probe:true},{segmentOnly:true},{trace:true},{reference:'a',saveReference:'b'}])
    await assert.rejects(verify({long:true,...options}),/--long/);
  await assert.rejects(verify({reference:'a'}),/--long/);
});
