import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mtp} from '../runtime/wan/decoder.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {lookupProposal} from '../runtime/wan/wan-history.mjs';
import {stageFixture} from '../tools/native-long.mjs';
import {compareGpuReturns} from '../tools/gpu-return-comparison.mjs';

const fixture=await stageFixture(16384,4096,true);
const promptSha256=createHash('sha256').update(fixture.inputs.check).digest('hex');
const hash='0'.repeat(64);

function trial(label,start=1) {
  const reduced=['reduced','combined'].includes(label);
  const lookup=['history','combined'].includes(label);
  // Repeating output is intentional. Interrupt it once so a history
  // continuation is rejected and the verified correction must be retained.
  const tokens=Array.from({length:4096},(_,i)=>i%16);
  tokens[203]=99;
  const steps=[],lines=['MOENET_GPU_TIMING_ID '+(reduced?'a':'b').repeat(32)];
  const frame=(pos,rows)=>lines.push('MOENET_GPU_EXCHANGE '+JSON.stringify({
    pos,rows,seq:start++,depth:12,inFlight:1,bytes:16+rows*segmentRowBytes,
    replyBytes:16+rows*(reduced?12288:segmentRowBytes),
    workerMs:8,writeMs:1,replyMs:reduced?90:110,tailMs:reduced?10:30
  }));
  for(let pos=0;pos<16384;pos+=16) frame(pos,16);
  let drafted=0,acceptedTotal=0;
  for(let offset=1;offset<4096;) {
    const candidate=lookup?lookupProposal(tokens.slice(0,offset),4096):[];
    const proposals=candidate.length?candidate:tokens.slice(offset,Math.min(4095,offset+3));
    let accepted=0;
    while(accepted<proposals.length&&proposals[accepted]===tokens[offset+accepted]) accepted++;
    const position=16384+offset-1;
    frame(position,1+proposals.length);
    steps.push({position,proposals,accepted,committed:accepted+1,trimmed:proposals.length-accepted,
      ms:reduced?120:140,...(lookup&&{source:candidate.length?'history':'mtp'})});
    offset+=accepted+1;
    acceptedTotal+=accepted;
    drafted+=proposals.length;
  }
  const decodeMs=steps.length*(reduced?120:140);
  const coverage=[routed.slice(0,9),routed.slice(9,18),routed.slice(18)].map((blocks,index)=>({
    index,blocks,site:index?'linux':'windows',calls:steps.length+1024,device:index===2?'Vulkan1':'Vulkan0'
  }));
  return {label,log:lines.join('\r\n'),report:{
    kind:'moenet-strict-gpu-v2',strictGpu:true,workload:'extended-handover',
    modelSha256:gpuModel('mxfp4').sha256,headSha256:mtp.sha256,promptSha256,
    promptTokens:16384,context:32768,outputTokens:4096,generatedTokens:4096,stop:'cap',
    draftPolicy:lookup?'history':'marginal',...(reduced&&{returnMode:'head'}),
    maxDraft:7,rollbackWindow:7,coverage,placement:{layerCounts:[9,9,10]},
    pipeline:12,prefillRows:16,residency:{reused:true},warmup:true,warmupPrefix:16384,
    prefixes:Array.from({length:256},(_,i)=>[(i+1)*64,tokens[0],hash]),logitHashes:tokens.map(()=>hash),
    text:'ORCHID, LANTERN, COPPER.',tokens,steps,decodeSweeps:steps.length,
    quality:{gates:{passed:true}}, // stale grades must be ignored
    timings:{startupBatches:0,warmupMs:0,firstTokenMs:24000,nativeMs:24000+decodeMs,requestMs:25000+decodeMs},
    rates:{drafted,accepted:acceptedTotal,decodeMs,decodeTokensPerSecond:4095000/decodeMs}
  }};
}

test('bracket once per control side, separate frame directions and rescore the saved output',async()=>{
  const {runs}=await compareGpuReturns([trial('marginal'),trial('history',3000),trial('reduced'),
    trial('combined',3000),trial('marginal',6000)]);
  const [control,history,reduced,combined]=runs;
  assert.ok(reduced.bracketed);
  assert.deepEqual(reduced.versusMarginal.map(c=>c.control),[0,4]);
  assert.equal(reduced.versusMarginal[0].commonOutputTokens,4096);
  assert.equal(reduced.versusMarginal[0].gainPercent,16.6667);
  assert.equal(reduced.decodeBytes.sent,control.decodeBytes.received);
  assert.equal(reduced.decodeBytes.received,4095*12288+16*reduced.sweeps);
  assert.equal(reduced.prefillBytes.received,16384*12288+16*1024);
  assert.equal(reduced.versusMarginal[0].phaseMsSaved.returnTail,20*reduced.sweeps);
  assert.equal(reduced.versusMarginal[0].phaseMsSaved.beforeReply,0);
  assert.equal(reduced.fourRowQuarters[3].returnTailMs.median,10);
  assert.ok(history.bySource.history.corrections>0);
  assert.ok(history.sweeps<control.sweeps);
  assert.equal(combined.sweeps,history.sweeps);
  assert.equal(combined.recovery,true);
  assert.equal(combined.gates.checks.repetition.passed,false);
  assert.equal(combined.gates.passed,false);
});

test('reject duplicate, cold, mislabeled, incomplete and differently placed runs',async()=>{
  const first=trial('marginal');
  await assert.rejects(compareGpuReturns([first,first]),/Duplicate/);
  await assert.rejects(compareGpuReturns([first,{...first,label:'history'}]),/label/);
  for(const [field,value,re] of [
    ['pipeline',5,/pipeline/],['generatedTokens',4000,/complete/],['warmup',false,/resident/]
  ]) {
    const changed={...first,report:{...first.report,[field]:value}};
    await assert.rejects(compareGpuReturns([changed]),re);
  }
  const other=trial('reduced');
  other.report.coverage[2].device='Vulkan2';
  await assert.rejects(compareGpuReturns([first,other]),/placement/);
  // Each is a valid trial alone, but its hashes and tokens belong to other arithmetic.
  const workers=[{index:0,site:'windows',device:'Vulkan0',backend:'vulkan'}];
  const native=[{...workers[0],backend:'cuda',path:'matrix',experts:'int8'}];
  const solved={modelSha256:gpuModel('mxfp4-q8').sha256,headSha256:gpuModel('mxfp4-q8').head.sha256};
  for(const [a,b] of [[{},solved],[{workers},{workers:native}],[{workers:native},{workers:[{...native[0],experts:'nvfp4'}]}],
    [{workers:native},{workers:[{...native[0],path:'dot'}]}]]) {
    const runs=[trial('marginal'),trial('reduced')];
    Object.assign(runs[0].report,a);
    Object.assign(runs[1].report,b);
    await assert.rejects(compareGpuReturns(runs),/Profile, backend, kernel path or expert format/);
  }
});

test('reject swapped reply widths, lost exchanges, invalid rollback and fabricated lookup proposals',async()=>{
  const first=trial('marginal');
  await assert.rejects(compareGpuReturns([{...first,log:first.log.replace('"replyBytes":589840','"replyBytes":196624')}]),/size/);
  await assert.rejects(compareGpuReturns([{...first,log:first.log.split('\n').slice(0,-1).join('\n')}]),/exactly one/);
  const other=trial('combined');
  const corrected=other.report.steps.find(s=>s.source==='history'&&s.trimmed>0);
  corrected.trimmed--;
  await assert.rejects(compareGpuReturns([first,other]),/rollback/);
  corrected.trimmed++;
  corrected.proposals[corrected.accepted]=999;
  await assert.rejects(compareGpuReturns([first,other]),/committed prefix/);
});
