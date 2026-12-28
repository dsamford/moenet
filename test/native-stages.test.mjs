import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {contextSize} from '../runtime/wan/context.mjs';
import {maxContext} from '../runtime/wan/network.mjs';
import {pinned} from '../runtime/wan/suite.mjs';
import {stageFixture,stages,stageCap,firstPrefixDifference,validateControl} from '../tools/native-long.mjs';
import {checkLong} from '../tools/check-native-long.mjs';
import {verify} from '../tools/native-parity.mjs';

const read=async file=>JSON.parse(await readFile(new URL('../results/'+file+'.json',import.meta.url)));
const vocabulary=await read('native-stage-vocab');

test('all nine handovers match actual vocabulary counts through the final 16-token reserve',async()=>{
  assert.equal(vocabulary.kind,'moenet-stage-vocabulary-v1');
  assert.equal(vocabulary.contextAllocated,false);
  assert.equal(vocabulary.generatedTokens,0);
  assert.equal(vocabulary.modelSha256,pinned);
  assert.equal(vocabulary.verifiedPrefixSha256,(await read('paired-tokenizer')).verifiedPrefixSha256);
  assert.deepEqual(vocabulary.cases.map(c=>c.promptTokens),stages);
  assert.equal(stages.length,9);
  for(const row of vocabulary.cases) {
    const f=await stageFixture(row.target);
    assert.equal(f.promptTokens,row.promptTokens);
    assert.equal(f.cap,row.outputCap);
    assert.equal(f.context,contextSize(row.context));
    assert.ok(f.promptTokens+f.cap<=f.context&&f.promptTokens+f.cap>f.context/2);
    assert.equal(Buffer.byteLength(f.inputs.check),row.inputBytes);
    assert.equal(createHash('sha256').update(f.inputs.check).digest('hex'),row.promptSha256);
  }
  assert.equal(stages.at(-1)+stageCap,maxContext);
});

test('invalid stage, oversized request or conflicting route is rejected before worker startup',async()=>{
  for(const stage of [0,2174,4095,4097,NaN,'8192',maxContext-stageCap+1,maxContext])
    await assert.rejects(stageFixture(stage),/--stage/);
  for(const options of [{long:true},{compact:true},{probe:true},{segmentOnly:true},{trace:true}])
    await assert.rejects(verify({stage:4096,...options}),/--stage|--long/);
});

test('prefix coverage requires the partial last batch and the same first generated result',()=>{
  const hash='a'.repeat(64);
  const row={promptTokens:112,prefixes:[[64,10,hash],[112,9,hash]],tokens:[9],logitHashes:[hash]};
  assert.equal(firstPrefixDifference(row,row,112),null);
  const changed=structuredClone(row);
  changed.prefixes[0][1]++;
  assert.equal(firstPrefixDifference(row,changed,112),64);
  changed.prefixes[1][0]=128;
  assert.throws(()=>firstPrefixDifference(row,changed,112),/checkpoint/);
  assert.throws(()=>firstPrefixDifference(row,{...row,tokens:[8]},112),/Last prefix/);
});

for(const [stage,context,targetBytes,headBytes] of [
  [4096,8192,158867456,10485760],
  [8192,16384,242753536,20971520],
  [16384,32768,410525696,41943040]
]) test('native direct execution matches every checkpoint and all generated logits at '+stage+' tokens',async()=>{
  const report=await read('native-stage-'+stage);
  const fixture=vocabulary.cases.find(row=>row.target===stage);
  const stats=await checkLong(report);
  const prefill=stage/64;
  assert.equal(report.stage,stage);
  assert.equal(stats.context,context);
  assert.equal(stats.promptTokens,stage);
  assert.equal(stats.prefill,prefill);
  assert.equal(stats.matchedPrefixes,prefill);
  assert.equal(stats.matchedTokens,16);
  assert.equal(stats.matchedLogits,16);
  assert.equal(stats.routedLayers,28);
  assert.match(report.local.text.trim(),/^ORCHID, LANTERN, COPPER/);
  assert.equal(report.mixed.batches[prefill][0],stage);
  assert.equal(report.identity.promptSha256,fixture.promptSha256);
  assert.equal(report.identity.engine['llama.dll'],vocabulary.tokenizerDllSha256);
  assert.deepEqual(stats.visits,Array(4).fill(prefill+stats.verification));
  assert.equal(report.local.cacheBytes,targetBytes);
  assert.equal(report.local.headCacheBytes,headBytes);
});

for(const stage of [8192,16384]) test('the '+stage+'-token audit catches a shorter control and late divergence',async()=>{
  const report=await read('native-stage-'+stage);
  const shorter=await read('native-stage-'+stage/2);
  assert.throws(()=>validateControl(shorter,report.identity),/incompatible/);
  const changed=structuredClone(report);
  const pos=3*stage/4;
  changed.mixed.prefixes[pos/64-1][2]='a'.repeat(64);
  assert.equal(firstPrefixDifference(report.local,changed.mixed,stage),pos);
  await assert.rejects(checkLong(changed),/Prefill decision or logits diverged/);
  const missing=structuredClone(report);
  missing.mixed.batches.splice(pos/64,1);
  await assert.rejects(checkLong(missing),/mispositioned sweep/);
});

test('the two longest CPU fixtures resume at the retained position after a rejection',async()=>{
  for(const [stage,trimmed,batches] of [
    [8192,1,[[8192,4],[8196,4],[8199,4],[8203,4]]],
    [16384,2,[[16384,4],[16388,4],[16390,4],[16394,4],[16398,1]]]
  ]) {
    const {mixed}=await read('native-stage-'+stage);
    assert.deepEqual(mixed.batches.slice(stage/64-1),[[stage-64,64],...batches]);
    assert.equal(mixed.steps[1].trimmed,trimmed);
    assert.equal(mixed.steps[1].committed,4-trimmed);
  }
});

test('an old reference or a changed intermediate prediction cannot pass the stage audit',async()=>{
  const report=await read('native-stage-4096');
  const old=await read('native-long');
  assert.throws(()=>validateControl(old,report.identity),/incompatible/);
  assert.throws(()=>validateControl(report,old.identity),/incompatible/);
  for(const change of [
    r=>r.mixed.prefixes.splice(31,1),
    r=>r.local.prefixes[31][0]++,
    r=>r.mixed.prefixes[32][1]++,
    r=>r.mixed.prefixes[33][2]='a'.repeat(64),
    r=>r.local.prefixes.at(-1)[2]='a'.repeat(64),
    r=>r.mixed.firstPrefixDifference=1024,
    r=>r.stage=8192,
    r=>r.identity.promptTokens=8192,
    r=>r.context=4096,
    r=>{r.mixed.cacheBytes++;r.workers[0].cacheBytes--;},
    r=>r.mixed.visits[0]--,
    r=>r.mixed.batches[64][0]=0
  ]) {
    const changed=structuredClone(report);
    change(changed);
    await assert.rejects(checkLong(changed));
  }
});
