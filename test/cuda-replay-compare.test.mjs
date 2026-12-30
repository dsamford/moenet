import assert from 'node:assert/strict';
import test from 'node:test';
import {gpuLayout,gpuModel} from '../runtime/wan/gpu-model.mjs';
import {makeReplay,replaySummary} from '../runtime/wan/gpu-experiment.mjs';
import {compareReplays} from '../tools/cuda-lab/replay-compare.mjs';

const hash='a'.repeat(64),other='b'.repeat(64);
function fixture() {
  const model=gpuModel('mxfp4'),counts=[8,10,10],tokens=[1000,1001,1002,1003,1004];
  const steps=[
    {position:128,proposals:[1001,1150,1151],accepted:1,committed:2,trimmed:2},
    {position:130,proposals:[1288],accepted:0,committed:1,trimmed:1},
    {position:131,proposals:[],accepted:0,committed:1,trimmed:0}
  ];
  const workers=['cuda','hip','hip'].map((backend,index)=>({backend,index,site:index?'linux':'windows',
    device:index===2?'Vulkan1':'Vulkan0'}));
  const coverage=gpuLayout(2,'mxfp4',counts).map((g,index)=>({...g,index,site:workers[index].site,
    device:workers[index].device,calls:8+steps.length}));
  const shared={strictGpu:true,promptTokens:128,context:256,prefillRows:16,pipeline:12,coverage,workers,
    modelSha256:model.sha256,headSha256:model.head.sha256,promptSha256:hash,placement:{layerCounts:counts},
    prefixes:[[64,1088,hash],[128,1000,hash]],logitHashes:Array(5).fill(hash)};
  const source={...shared,kind:'moenet-strict-gpu-v2',tokens,generatedTokens:5,outputTokens:5,steps,
    coordinator:{backend:'cuda',draftKernels:'native-q8'}};
  const tape=makeReplay(source,source,4);
  const diagnostic=replaySummary(tape,{method:'prefix-replay',generatedTokens:5,tokens,logitHashes:shared.logitHashes,
    steps:steps.map((s,i)=>({...s,draft:s.proposals.length,
      ranking:tokens.slice(s.position-127,s.position-127+tape.batches[i].keep).map(t=>[t,2,99,1])}))});
  const a=structuredClone({...shared,kind:'moenet-prefix-replay-v1',predictions:tokens,diagnostic,
    coordinator:{backend:'cuda',draftKernels:'ggml'}});
  return {source,a,b:structuredClone(a)};
}

test('the CUDA draft comparator points send-ahead users to the retained-batch comparison',()=>{
  const {source,a}=fixture();
  source.sendAhead={discarded:2};
  assert.throws(()=>compareReplays(source,a),/gpu-replay-compare/);
});

test('forced prefix excludes the final target prediction, comparison includes it',()=>{
  const {source,a,b}=fixture();
  b.predictions[4]=990;
  b.diagnostic.ranking[3][0]=990;
  b.logitHashes[4]=other;
  b.coordinator={backend:'vulkan'};
  const {runs,comparisons:c}=compareReplays(source,a,b);
  assert.match(runs.A.draftEvidence,/no shadow predictions/);
  assert.equal(c['source:A'].outputHashes.matching,5);
  assert.equal(c['A:B'].sameTargetBackend,false);
  assert.equal(c['A:B'].proposals,null);
  for(const k of ['source:B','A:B']) {
    assert.equal(c[k].outputHashes.firstMismatch,5);
    assert.deepEqual(c[k].outputTokens,{compared:5,matching:4,firstMismatch:5});
  }
});

test('prefill positions, forced mismatches and changes to attempted guesses stay separate',()=>{
  const {source,a,b}=fixture();
  a.diagnostic.shadowProposals=[[1001,2],[1288],[]];
  b.diagnostic.shadowProposals=[[1001,2],[1288],[]];
  b.prefixes[0][2]=other;
  b.prefixes[1][1]=b.predictions[0]=999;
  b.prefixes[1][2]=b.logitHashes[0]=other;
  b.diagnostic.firstMismatch=1;
  const {comparisons:c}=compareReplays(source,a,b);
  assert.equal(c['A:B'].promptHashes.firstMismatch,64);
  assert.equal(c['A:B'].promptChoices.firstMismatch,128);
  assert.equal(c['A:B'].outputTokens.firstMismatch,1);
  assert.equal(c['A:B'].proposals.matching,3);
  assert.deepEqual(c['source:A'].proposals.firstMismatch,{batch:1,proposal:2});
  assert.equal(c['source:A'].outputHashes.firstMismatch,null);
});

test('a free B is historical evidence only when even its discarded guesses match',()=>{
  const {source,a}=fixture(),b=structuredClone(source);
  b.tokens[4]=998;
  b.logitHashes[4]=other;
  assert.equal(compareReplays(source,a,b).comparisons['A:B'].outputTokens.firstMismatch,5);
  b.steps[0].proposals[2]++;
  assert.throws(()=>compareReplays(source,a,b),/different tape/);
  assert.throws(()=>compareReplays(source,source),/A must/);
});

test('legacy replays are float32 with an unrecorded return mode',()=>{
  const {source,a,b}=fixture();
  source.returnMode='head';
  Object.assign(b,{linkFormat:'float32',returnMode:'head'});
  const {runs}=compareReplays(source,a,b);
  assert.equal(runs.A.linkFormat,'float32');
  assert.equal(runs.A.returnMode,null);
  assert.equal(runs.B.returnMode,'head');
  b.linkFormat='int8';
  assert.throws(()=>compareReplays(source,a,b),/different linkFormat/);
  b.linkFormat='float32';
  b.returnMode='full';
  assert.throws(()=>compareReplays(source,a,b),/different returnMode/);
  delete source.returnMode;
  a.returnMode='head';
  assert.throws(()=>compareReplays(source,a,b),/different returnMode/);
});

test('only matching recorded links and return modes support a compressed replay comparison',()=>{
  const {source,a,b}=fixture();
  for(const row of [source,a,b]) Object.assign(row,{linkFormat:'int8',returnMode:'full'});
  assert.equal(compareReplays(source,a,b).comparisons['A:B'].outputHashes.matching,5);
  a.linkFormat='bf16';
  assert.throws(()=>compareReplays(source,a,b),/different linkFormat/);
  a.linkFormat='int8';
  delete a.returnMode;
  assert.throws(()=>compareReplays(source,a),/missing returnMode/);
  a.linkFormat=['int8'];
  assert.throws(()=>compareReplays(source,a),/invalid linkFormat/);
});

test('invalid replay evidence cannot be counted as parity',()=>{
  for(const change of [
    a=>delete a.predictions,a=>a.predictions.pop(),a=>a.logitHashes.pop(),a=>a.logitHashes[3]='bad',
    a=>a.headSha256=other,a=>a.promptSha256=other,a=>a.prefillRows=8,a=>a.prefixes.pop(),
    a=>a.coverage[1].calls--,a=>a.coverage[2].blocks.reverse(),a=>a.workers[1].device='changed',
    a=>a.diagnostic.prefixLength--,a=>a.diagnostic.prefixSha256=other,a=>a.diagnostic.firstMismatch=5,
    a=>a.diagnostic.batches[0].rows[3]++,a=>a.diagnostic.batches[0].keep--,
    a=>a.diagnostic.ranking.pop(),a=>a.diagnostic.ranking[0][0]++,a=>a.diagnostic.finalRow=[0,0,0,0],
    a=>a.diagnostic.shadowProposals=[[]],a=>a.diagnostic.shadowProposals=[[],[],[]],
    a=>a.diagnostic.shadowProposals=[[1],[1],[2]],a=>a.diagnostic.shadowProposals=[[1,2,3,4],[1],[]],
    a=>a.diagnostic.shadowProposals=[[262144],[1],[]]
  ]) {
    const {source,a}=fixture();
    change(a);
    assert.throws(()=>compareReplays(source,a),change.toString());
  }
});

test('source and replay cannot agree on invalid block order or segment indices',()=>{
  for(const change of [c=>c.blocks.reverse(),c=>c.segments.reverse(),c=>c.index++]) {
    const {source,a}=fixture();
    for(const row of [source,a]) change(row.coverage[0]);
    assert.throws(()=>compareReplays(source,a),/block order|segment indices|coverage index/);
  }
});
