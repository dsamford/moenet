import assert from 'node:assert/strict';
import test from 'node:test';
import {createHash} from 'node:crypto';
import {gpuModel,gpuLayout} from '../runtime/wan/gpu-model.mjs';
import {compareCrossover} from '../tools/gpu-replay-compare.mjs';

const hash=v=>createHash('sha256').update(JSON.stringify(v)).digest('hex');

function setup() {
  const model=gpuModel('mxfp4'),layout=gpuLayout(2,'mxfp4',[9,9,10]);
  const workers=['cuda','hip','hip'].map((backend,index)=>({backend,index,site:index?'linux':'windows',
    device:index===2?'Vulkan1':'Vulkan0'}));
  const prefix=[10,11,12,13];
  const base=calls=>({strictGpu:true,promptTokens:64,prefillRows:16,pipeline:12,context:128,
    linkFormat:'int8',returnMode:'head',modelSha256:model.sha256,headSha256:model.head.sha256,
    promptSha256:hash('prompt'),prefixes:[[64,10,hash('prefill')]],workers:structuredClone(workers),
    coordinator:{backend:'cuda'},coverage:layout.map((g,index)=>({...g,index,calls,
      device:workers[index].device,site:workers[index].site}))});
  const hashes=(x,y)=>[hash('prefill'),hash(x+1),hash(x+2),hash(x+y+3),hash(x+y+4)];
  const F={...base(6),kind:'moenet-strict-gpu-v2',draftMode:'fixed',generatedTokens:5,
    tokens:[...prefix,14],logitHashes:hashes('F','F'),steps:[
      {position:64,proposals:[11,42,43],accepted:1,committed:2},
      {position:66,proposals:[13],accepted:1,committed:2}
    ]};
  const A={...base(10),kind:'moenet-strict-gpu-v2',draftMode:'ahead',draftPolicy:'ahead-1-2',
    sendAhead:{used:4,discarded:2,pattern:[1,2]},generatedTokens:5,tokens:[...prefix,15],
    logitHashes:hashes('A','A'),steps:[
      {position:64,batch:5,rows:2,proposals:[20,21],accepted:0,committed:1,ahead:'none',discarded:0},
      {position:65,batch:7,rows:2,proposals:[22,23],accepted:0,committed:1,ahead:'discarded',discarded:1},
      {position:66,batch:9,rows:2,proposals:[24],accepted:0,committed:1,ahead:'discarded',discarded:1},
      {position:67,batch:10,rows:1,proposals:[],accepted:0,committed:1,ahead:'none',discarded:0}
    ]};
  const left={F:[{rows:[10,11,42,43],keep:2}],A:[{rows:[10,20],keep:1},{rows:[11,22],keep:1}]};
  const right={F:[{rows:[12,13],keep:2}],A:[{rows:[12,24],keep:1},{rows:[13],keep:1}]};
  const runs={};
  for(const label of ['FF','AA','FA','AF']) {
    const [x,y]=label,batches=structuredClone([...left[x],...right[y]]);
    const predictions=[...prefix,x==='F'?14:15];
    const ranking=predictions.slice(1).map(t=>[t,4,25,3.5]);
    runs[label]={...base(4+batches.length),kind:'moenet-prefix-replay-v1',predictions,
      logitHashes:hashes(x,y),diagnostic:{prefixLength:4,prefixSha256:hash(prefix),firstMismatch:null,
        batches,ranking,finalRow:ranking.at(-1)}};
  }
  return [F,A,runs,2];
}

test('crossed replays compare the unforced next token, margins and first hash changes',()=>{
  const c=compareCrossover(...setup());
  assert.equal(c.controlsMatch,true);
  assert.deepEqual(c.controls.AA.hashes,{matches:5,first:null});
  assert.equal(c.decisionToken,5);
  assert.deepEqual(c.decisions.FA.widths,[4,2,1]);
  assert.equal(c.decisions.AF.margin,.5);
  assert.equal(c.comparisons['FF-FA'].tokens.first,null);
  assert.equal(c.comparisons['FF-FA'].hashes.first,4);
  assert.equal(c.comparisons['FF-AF'].tokens.first,5);
  assert.equal(c.comparisons['FF-AF'].hashes.first,2);
});

test('direct controls flag logit mismatches even with the same predictions',()=>{
  const args=setup();
  args[2].AA.logitHashes[4]=hash('changed');
  const result=compareCrossover(...args);
  assert.equal(result.controlsMatch,false);
  assert.equal(result.controls.AA.hashes.first,5);
  assert.equal(result.controls.AA.tokens.first,null);
});

test('reject unmatched model, placement, transport, prefix, row schedule or ranking',()=>{
  for(const change of [
    r=>r.modelSha256=hash('other model'), r=>r.promptSha256=hash('other prompt'),
    r=>r.workers[1].backend='vulkan', r=>r.coverage[1].blocks=[], r=>r.linkFormat='bf16',
    r=>r.diagnostic.prefixSha256=hash([10]), r=>r.diagnostic.batches[0].rows.push(21),
    r=>r.diagnostic.ranking[0][3]=5, r=>r.diagnostic.finalRow=[14,5,23,4]
  ]) {
    const args=setup();
    change(args[2].FA);
    assert.throws(()=>compareCrossover(...args));
  }
  const [f,a,r]=setup();
  assert.throws(()=>compareCrossover(f,a,r,1),/boundary/);
});
