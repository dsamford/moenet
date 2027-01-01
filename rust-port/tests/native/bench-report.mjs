// Recheck a completed, monitored CUDA run locally, without touching the GPU.
// Never promote a run rejected by the recorder. Paths and device identifiers
// are private and are deliberately excluded from the emitted summary.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {available,classify} from '../grouped-bench.mjs';
import {dispatched,ready,summarize} from './compare-full.mjs';
import {verifyVectors} from './verify-full.mjs';

const hash=path=>createHash('sha256').update(readFileSync(path)).digest('hex');
const json=path=>JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''));

export function recheckLoad(report,budget){
  const {before,samples,during,after,gpu,gpuAfter}=report;
  assert(report.complete&&report.exit===0&&samples.length>0);
  assert(Number.isSafeInteger(budget)&&budget>0);
  assert.deepEqual(gpu.identity,gpuAfter.identity);
  const bytes=budget*2*1048576;
  assert(available(gpu,bytes),'Insufficient starting headroom');
  const replay=classify({before,runs:[...samples,during].map(during=>({during})),after,gpuAfter},bytes);
  return ready(before)&&report.quiet.qualified===true&&replay.qualified;
}

// With unequal numbers of routed blocks in the two loading orders, raw
// sums alone can hide which engine encountered the uncached file pages.
export function loadBreakdown(trace){
  const blocks=trace.filter(t=>Number.isInteger(t.block));
  assert(blocks.length>0);
  return [0,1].map(side=>{
    let first=0,second=0,count=0;
    for(const b of blocks){
      const time=b.load_ns[side];
      assert(Number.isSafeInteger(time)&&time>0);
      const loader=b.first_loader===undefined?b.block%2:['rust','fork'].indexOf(b.first_loader);
      assert(loader===0||loader===1,'Unknown first loader');
      if(loader===side){first+=time;count++;}else second+=time;
    }
    return {firstCount:count,firstSeconds:first/1e9,secondSeconds:second/1e9,totalSeconds:(first+second)/1e9};
  });
}

// Classify by the Rust allocation observed for each paired block. This
// keeps the hardware reports independent of model-specific layer lists.
// Within each class sum the matching warm rounds before taking medians.
export function byAllocation(trace,log){
  const blocks=trace.filter(t=>Number.isInteger(t.block));
  const segments=[...log.matchAll(/^native_rust_segment,(\d+),(\d+),dispatches,\d+,device_bytes,(\d+)\r?$/gm)];
  assert.equal(segments.length,blocks.length,'Missing allocation record');
  const groups=new Map();
  for(const [index,block] of blocks.entries()){
    const [,start,end,size]=segments[index];
    assert.equal(+start,block.block);
    assert.equal(+end,block.block);
    assert(Number.isSafeInteger(+size)&&+size>0);
    if(!groups.has(+size))groups.set(+size,[]);
    groups.get(+size).push(block);
  }
  return Array.from(groups,([deviceBytes,items])=>{
    const warmMedianMs=[0,1].map(side=>{
      const times=items[0].decode_ns.slice(1).map((_,round)=>
        items.reduce((total,b)=>total+b.decode_ns[round+1][side],0)).sort((a,b)=>a-b);
      assert(times.length>=2&&times.length%2===0&&times.every(Number.isSafeInteger));
      const mid=times.length/2;
      return (times[mid-1]+times[mid])/2e6;
    });
    return {deviceBytes,ids:items.map(b=>b.block),load:loadBreakdown(items),warmMedianMs};
  });
}

// spec and identity may include private paths or identifiers. Only emit summary.
export function checkedRun(dir,plan,exe){
  assert(dir&&plan&&exe,'Expected RUN_DIRECTORY CASE.json COMPARATOR');
  const read=name=>readFileSync(join(dir,name),'utf8');
  const report=json(join(dir,'report.json')),spec=json(plan);
  assert.equal(report.caseDigest,hash(plan));
  assert.equal(report.runner,hash(exe));
  assert.equal(report.family,spec.family);
  assert.equal(report.path,spec.path);
  assert.equal(report.library,spec.reference.sha256);
  assert.equal(report.library,hash(spec.reference.library));
  assert.equal(spec.reference.product,report.gpu.identity.name);
  const rawTrace=readFileSync(join(dir,'trace.jsonl'));
  if(report.traceSha256!==undefined)
    assert.equal(report.traceSha256,createHash('sha256').update(rawTrace).digest('hex'));
  const trace=rawTrace.toString('utf8').trim().split(/\r?\n/).map(line=>JSON.parse(line));
  const {pairedMs,warmMedianMs,end,launches}=summarize(trace,spec,readFileSync(join(dir,'logits.f32')));
  verifyVectors(trace,spec);
  const log=read('worker.log');
  assert.deepEqual(launches,report.launches);
  assert.equal(dispatched(log,spec,end.verified_blocks,true,launches),report.dispatches);
  assert.deepEqual(report.pairedMs,pairedMs);
  assert.deepEqual(report.end,end);
  const qualified=recheckLoad(report,spec.reference.budget_mib);
  const samples=report.samples.map(s=>s.busyPct).filter(Number.isFinite);
  const summary={
    family:spec.family,runner:report.runner,reference:report.library,verifiedBlocks:end.verified_blocks,
    logitsSha256:end.logits_sha256,qualified,recordedReasons:report.quiet.reasons,
    cpuBeforePct:report.before.slice(-3).map(s=>s.busyPct),cpuDuringPct:report.during.busyPct,
    cpuAfterPct:report.after.busyPct,validSamples:samples.length,sampleCount:report.samples.length,
    peakCpuPct:Math.max(...samples),minFreeMiB:Math.min(...report.samples.map(s=>s.freeMiB)),
    gpuBusyPct:[report.gpu.busyPct,report.gpuAfter.busyPct],order:['rust','fork'],
    reverseLoad:spec.reverse_load===true,
    load:loadBreakdown(trace),byAllocation:byAllocation(trace,log),
    firstMs:pairedMs[0],warmMedianMs,warmRoundsMs:pairedMs.slice(1),launches,
    warmMedianMsPerStep:launches&&warmMedianMs.map(t=>t/launches.stepsPerPass),
    warmLatencyReductionPct:qualified?100*(1-warmMedianMs[0]/warmMedianMs[1]):null,
  };
  return {summary,spec,identity:report.gpu.identity,traceSha256:report.traceSha256,
    blocks:trace.filter(t=>Number.isInteger(t.block))};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {summary}=checkedRun(...process.argv.slice(2));
  console.log(JSON.stringify(summary,null,2));
  if(!summary.qualified)process.exitCode=2;
}
