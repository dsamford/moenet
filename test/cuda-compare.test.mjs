import test from 'node:test';
import assert from 'node:assert/strict';
import {stageFixture} from '../tools/native-long.mjs';
import {gpuModel,gpuLayout} from '../runtime/wan/gpu-model.mjs';
import {compare,qualityChanges,summarize,validateTrial} from '../tools/cuda-lab/compare.mjs';

const fixture=await stageFixture(16384,4096,true);
const model=gpuModel('mxfp4');
const hash='1'.repeat(64);
const ready={backend:'cuda',draftKernels:'native-q8',overlap:true};
function trial(request=2,counts=[9,9,10]) {
  const tokens=Array.from({length:4096},(_,i)=>1000+i);
  const prefixes=Array.from({length:256},(_,i)=>[64*(i+1),1000,hash]);
  const steps=[],histogram=[0,0,0,0,0];
  let drafted=0,accepted=0,trimmed=0;
  for(let i=1;i<4096;) {
    const proposals=tokens.slice(i,i+Math.min(4,4095-i));
    // Reject the second proposal on the first sweep, and a short EOS
    // proposal on the second. All later guesses agree with the target.
    if(i===1) proposals[1]=1088;
    if(i===3) proposals.splice(0,4,2);
    const keep=i===1?1:i===3?0:proposals.length;
    steps.push({position:16383+i,proposals,accepted:keep,committed:keep+1,
      gaps:proposals.map(()=>123),trimmed:proposals.length-keep});
    histogram[proposals.length]++;
    drafted+=proposals.length;
    accepted+=keep;
    trimmed+=proposals.length-keep;
    i+=keep+1;
  }
  const workers=['cuda','hip','hip'].map((backend,index)=>({backend,index,site:index?'linux':'windows',
    device:index===2?'Vulkan1':'Vulkan0',path:'matrix',experts:'int8',sha256:{worker:hash,library:hash}}));
  const coverage=gpuLayout(2,'mxfp4',counts).map((g,index)=>({...g,index,calls:1024+steps.length,
    device:workers[index].device,site:workers[index].site}));
  return {kind:'moenet-strict-gpu-v2',strictGpu:true,promptTokens:16384,generatedTokens:4096,outputTokens:4096,
    workload:'extended-handover',stop:'cap',pipeline:12,prefillRows:16,draftPolicy:'fixed-4',maxDraft:4,
    draftMode:'fixed',rollbackWindow:7,returnMode:'head',warmup:true,warmupPrefix:16384,transfer:null,
    context:32768,modelSha256:model.sha256,headSha256:model.head.sha256,
    promptSha256:'eb2479129290d1c09e493b108adaf6452dee8558fa4d5db39f30189b109d09b6',
    placement:{layerCounts:counts,policy:'equal-stage-speed'},coverage,workers,steps,draftHistogram:histogram,
    tokens,prefixes,logitHashes:Array(4096).fill(hash),text:' ORCHID, LANTERN, COPPER.',decodeSweeps:steps.length,
    rates:{drafted,accepted,trimmed,decodeTokens:4095,decodeMs:100000},
    timings:{startupBatches:0,warmupMs:0,nativeMs:120000,firstTokenMs:20000},
    residency:{enabled:true,reused:true,decoderPid:123,request}};
}

function candidate(request,counts) {
  const row=trial(request,counts);
  row.coordinator=ready;
  const outputRows=row.rates.drafted;
  row.cudaDraftStats={outputRows,inputRows:outputRows+16384+4095-row.steps.at(-1).committed};
  return row;
}

test('fixed-4 checks rollback, accepted guesses, corrected rows, counts and token evidence',()=>{
  const row=candidate(2);
  const result=validateTrial(row,fixture,undefined,()=>row.text);
  assert.equal(result.textVerified,true);
  assert.equal(result.drafts.corrections,2);
  assert.equal(result.drafts.firstRejected,1);
  assert.equal(result.drafts.trimmed,4);
  assert.equal(result.recovery,true);
  assert.equal(result.instructions.checked,0);
  assert.ok(result.failed.includes('instructionCompliance'));
  assert.throws(()=>validateTrial(row,fixture,undefined,()=>''),/decoded text/);
  const broken=structuredClone(row);
  broken.prefixes[255][2]='a'.repeat(64);
  assert.throws(()=>validateTrial(broken,fixture),/Last prefix/);
  for(const corrupt of [
    r=>r.steps[0].proposals[0]++, r=>r.steps[0].proposals[1]=r.tokens[2],
    r=>r.steps[0].trimmed--, r=>r.steps[1].position++, r=>r.steps[1].proposals[0]=1100,
    r=>r.rates.accepted++, r=>r.draftHistogram[4]++,r=>r.cudaDraftStats.outputRows--,
    r=>r.cudaDraftStats.inputRows++, r=>r.tokens[4]=2,
    r=>r.logitHashes[1]='', r=>r.tokenHash=hash, r=>r.workers[2].device='Vulkan0',
    r=>r.coverage[1].blocks[0]++, r=>r.coverage[2].calls--,r=>r.placement.layerCounts[0]++
  ]) {
    const copy=structuredClone(row);
    corrupt(copy);
    assert.throws(()=>validateTrial(copy,fixture),assert.AssertionError,String(corrupt));
  }
});

test('placement follows actual GPU ownership, with no pooled speedup across different splits',()=>{
  const base=trial(2);
  const control=summarize([base,trial(3)],fixture,base);
  assert.equal(control.decodeTokensPerSecond,40.95);
  assert.throws(()=>summarize([base,base],fixture,base),/duplicate/);
  const one=candidate(2,[7,10,11]),two=candidate(3,[7,10,11]);
  two.logitHashes[2]='f'.repeat(64);
  const changed=summarize([one,two],fixture,base);
  assert.equal(changed.repeatHashes,false);
  assert.equal(changed.repeatTokens,true);
  assert.equal(compare(control,changed).decodeChangePct,null);
  const mixed=summarize([one,candidate(3)],fixture,base);
  assert.equal(mixed.decodeTokensPerSecond,null);
  assert.deepEqual(Object.keys(mixed.bySplit),['7/10/11','9/9/10']);
  const same=summarize([candidate(2),candidate(3)],fixture,base);
  assert.equal(compare(control,same).decodeChangePct,0);
  assert.throws(()=>compare(control,control),/CUDA reports/);
  const noKernels=structuredClone(same);
  delete noKernels.runs[0].coordinator.draftKernels;
  assert.throws(()=>compare(control,noKernels),/native CUDA/);
});

test('an existing formatting failure cannot mask further quality regressions',()=>{
  const run={coverage:30,recovery:true,failed:['instructionCompliance'],conflicts:[],unexpected:[],
    promptCopy:false,instructions:{checked:29,ordered:true,labeled:29,readbacks:29,paragraphs:0,inWordRange:5,unsupportedNoAction:[2,24]}};
  const control={runs:[run,run]};
  assert.deepEqual(qualityChanges(control,run),[]);
  for(const change of [
    r=>r.coverage--,r=>r.recovery=false,r=>r.conflicts.push({field:'time'}),r=>r.promptCopy=true,
    r=>r.failed.push('repetition'),r=>r.instructions.inWordRange--,r=>r.instructions.labeled--,
    r=>r.instructions.readbacks--,r=>r.instructions.ordered=false,r=>r.instructions.unsupportedNoAction.push(46)
  ]) {
    const other=structuredClone(run);
    change(other);
    assert.ok(qualityChanges(control,other).length,String(change));
  }
});
