import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {maxCards} from '../runtime/wan/layer-files.mjs';
import {RunSampler} from '../runtime/wan/run-sampler.mjs';
import {RunRecorder,maxBatches,maxSites,maxWorkerSlots,nanoReportSlots,packPart,packParts,readPart,readParts} from '../runtime/wan/run-report.mjs';
import {combineParts,readReport,render,summarize,timingLines} from '../tools/gpu-report.mjs';
import {gpuTelemetry} from '../tools/gpu-telemetry.mjs';

test('Nano uses a wide table only if every participating reader supports it',()=>{
  const newer={shareReports:true,reportSlots:maxWorkerSlots},older={shareReports:true};
  assert.equal(nanoReportSlots([older]),8);
  assert.equal(nanoReportSlots([newer,newer,older]),8);
  assert.equal(nanoReportSlots([newer,{...newer,reportSlots:1e6}]),8);
  assert.equal(nanoReportSlots([newer,{shareReports:false},newer]),maxWorkerSlots);
});

const indexes=(n,start=1)=>Array.from({length:n},(_,i)=>i+start);
const id='fedcba9876543210',promptTokens=16;
const measured=index=>({index,queueMs:.25,serviceMs:index+.5,idleMs:index+.5});
function simulated(count,{ahead=false,skew=0,windowsCount=1}={}) {
  const ids=indexes(count,windowsCount),localIds=indexes(windowsCount,0);
  const local=new RunRecorder({id,slots:maxWorkerSlots});
  const peer=new RunRecorder({id,role:'worker',site:1,slots:maxWorkerSlots});
  const format='int8';
  for(const recorder of [local,peer]) {
    recorder.set({promptTokens,rows:16,maxDraft:7,returnMode:'head',pipeline:12});
    recorder.link(recorder.site,1-recorder.site,{format});
    recorder.begin();
  }
  for(const i of localIds) local.gpu(i,{device:'Vulkan'+i});
  // Device discovery order can differ from the route order.
  for(const i of ids.toReversed()) peer.gpu(i,{device:'Vulkan'+(i-1),layers:1});
  const batches=ahead?[[0,16],[16,2],[18,2],[17,1],[18,1]]:[[0,16],[16,5],[19,5]];
  const held=ids.reduce((sum,i)=>sum+i+.75,.25)+skew;
  for(const [j,[pos,rows]] of batches.entries()) {
    const seq=j+100,at=100*j;
    const line=t=>'MOENET_GPU_SEGMENT '+[seq,pos,rows,t].join(' ');
    for(const i of localIds) local.line(i,line(.25));
    local.batch({seq,pos,rows,at,workers:localIds.map(measured),localMs:windowsCount,writeMs:1,replyMs:held+43,checkMs:.1});
    for(const i of ids) peer.line(i,line(i+.25));
    peer.batch({seq,pos,rows,at,workers:ids.map(measured),heldMs:held,replyQueueMs:.25});
  }
  const rounds=[1,2].map(i=>({draft:4,accepted:2,committed:3,ms:100,draftMs:5,targetMs:92,commitMs:3}));
  const a=local.finish('ok',ahead?{}:{rounds});
  const b=peer.finish('ok');
  const site=readPart(packPart(b),1);
  const shared=readParts(packParts([a,site]),b);
  const saved=readReport(JSON.stringify(combineParts(shared.parts)));
  const logs=timingLines(saved);
  const coverage=[...localIds.map(index=>({index,site:'windows',device:'Vulkan'+index,calls:batches.length})),
    ...ids.map(index=>({index,site:'linux',device:'Vulkan'+(index-windowsCount),calls:batches.length}))];
  const inference={strictGpu:true,promptTokens,prefillRows:16,coverage,returnMode:'head',linkFormat:format,
    steps:[16,19].map(position=>({position,proposals:[1,2,3,4]}))};
  if(ahead) Object.assign(inference,{generatedTokens:3,sendAhead:{used:2,discarded:2,discardedRows:3},
    steps:[{position:16,rows:2,proposals:[1,2],batch:2,discarded:0,committed:1},
      {position:17,rows:1,proposals:[3],batch:4,discarded:1,committed:1}]});
  return {saved,inference,...logs};
}

test('one link reports every local worker slot through the Nano inventory limit',()=>{
  assert.ok(maxCards>8);
  for(const n of indexes(maxCards)) {
    const {saved,inference,windows,linux}=simulated(n);
    assert.equal(saved.links.length,2);
    assert.equal(saved.sites.length,2);
    const {rounds,workers}=saved.summary;
    assert.equal(workers.length,n+1);
    assert.equal(rounds.partsMs['worker W'+n],n+.25);
    assert.equal(rounds.partsMs.links,44);
    assert.equal(workers[n].output.busyPercent,66.7);
    assert.ok(render(saved).includes('W'+n+' Vulkan'+(n-1)));
    const t=gpuTelemetry(inference,windows,linux);
    assert.equal(t.decode.workers.length,n);
    assert.equal(t.decode.workers.at(-1).nativeMs.mean,n+.25);
    assert.equal(t.decode.ipcAndHostMs.mean,n*.25);
    assert.equal(t.decode.queueMs.mean,(n+1)*.25);
    assert.equal(t.decode.transportResidualMs.mean,44);
    assert.equal(t.byProposals[4].count,2);
  }
});

test('allow accumulated microsecond rounding while rejecting inconsistent stages and card identities',()=>{
  const {inference,windows,linux}=simulated(8,{skew:.008});
  assert.equal(gpuTelemetry(inference,windows,linux).decode.count,2);
  assert.throws(()=>gpuTelemetry(inference,windows,simulated(8,{skew:.010}).linux),/stage totals/);
  assert.throws(()=>gpuTelemetry(inference,windows,linux.replace('W8 ','W9 ')),/extra Linux worker/);
  assert.throws(()=>gpuTelemetry(inference,windows,linux.replace('W8 ','W7 ')),/duplicate/);
  assert.throws(()=>gpuTelemetry(inference,windows,linux.replace('"index":8','"index":7')),/worker timing/);
  assert.throws(()=>gpuTelemetry(inference,windows,linux.replace(/W8 [^\n]+\n/,'')),/W8 segment/);
  assert.throws(()=>gpuTelemetry({...inference,coverage:inference.coverage.toReversed()},windows,linux),/worker count/);
});

test('all workers count rejected chains and abandoned batches without treating them as accepted steps',()=>{
  const {inference,windows,linux}=simulated(maxCards,{ahead:true});
  const report=gpuTelemetry(inference,windows,linux,{frames:true});
  assert.equal(report.decode.count,4);
  assert.equal(report.discarded.count,2);
  assert.equal(report.byProposals[2].count,1);
  assert.equal(report.byProposals[1].count,1);
  assert.deepEqual(report.frames.slice(1).map(f=>f.discarded),[false,true,false,true]);
  assert.equal(report.marginalCosts,undefined);
  assert.throws(()=>gpuTelemetry({...inference,sendAhead:{...inference.sendAhead,discardedRows:2}},windows,linux),/discarded rows/);
  assert.throws(()=>gpuTelemetry(inference,windows.replace('"pos":18','"pos":19'),linux),/position/);
});

test('native timing retention obeys the batch bound on long prompts, even for late stderr',()=>{
  const remote=new RunRecorder({id,role:'worker',site:1,slots:maxWorkerSlots}),workers=indexes(maxCards).map(measured);
  remote.begin();
  for(const {index} of workers) remote.gpu(index,{device:'Vulkan'+(index-1)});
  for(let seq=1;seq<=maxBatches+1;seq++) {
    const pos=seq*16;
    for(const {index} of workers) remote.line(index,'MOENET_GPU_SEGMENT '+seq+' '+pos+' 16 '+index);
    remote.batch({seq,pos,rows:16,at:seq,workers,heldMs:42.25,replyQueueMs:.25});
  }
  const gone=(maxBatches>>2)+1;
  remote.line(8,'MOENET_GPU_SEGMENT '+gone+' '+gone*16+' 16 8');
  assert.equal(remote.gpuMs.size,maxCards*remote.batches.length);
  const b=readPart(packPart(remote.finish('ok')),1);
  assert.equal(b.batches.columns.gpu7Ms.at(-1),8);
  assert.equal(b.batches.columns['gpu'+(maxCards-1)+'Ms'].at(-1),maxCards);
  assert.equal(b.batches.columns.seq.length+b.batches.omitted,maxBatches+1);
  assert.ok(!b.batches.columns.seq.includes(gone));
  assert.throws(()=>timingLines({complete:true,sites:[{role:'coordinator',site:0,batches:{}},b]}),/all batches/);
});

test('sensor samples remain paired with their own card across a full Linux inventory',async t=>{
  const root=await mkdtemp(join(tmpdir(),'moenet-8gpu-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const cards=indexes(maxCards).toReversed().map(index=>({index,root:join(root,'card'+index),vendor:'amd'}));
  for(const card of cards) {
    await mkdir(card.root);
    await writeFile(join(card.root,'mem_info_vram_used'),String(card.index*1024));
  }
  const sampler=new RunSampler({cards,platform:'linux'});
  t.after(()=>sampler.close());
  sampler.begin();
  for(let i=0;i<250&&sampler.busy;i++) await delay(10);
  const {gpus}=sampler.finish();
  for(const i of indexes(maxCards)) assert.equal(gpus[i].usedBytes.peak,i*1024);
});

test('multiple local GPUs keep their slots and shift Linux worker indices without changing the wire',()=>{
  for(const windowsCount of [2,maxCards]) {
    const {saved,inference,windows,linux}=simulated(maxCards,{windowsCount});
    const last=windowsCount+maxCards-1;
    assert.equal(saved.summary.workers.length,last+1);
    assert.equal(saved.sites[1].batches.columns['gpu'+(maxCards-1)+'Ms'].at(-1),last+.25);
    assert.equal(saved.sites[1].batches.columns['gpu'+maxCards+'Ms'],undefined);
    const report=gpuTelemetry(inference,windows,linux);
    assert.equal(report.decode.workers[0].index,windowsCount);
    assert.equal(report.decode.workers.at(-1).index,last);
    assert.equal(report.decode.workers.at(-1).nativeMs.mean,last+.25);
    assert.throws(()=>gpuTelemetry(inference,windows,linux.replace('W'+last+' ','W1 ')),/extra Linux worker/);
  }
});

test('missing timing slots after the eighth worker do not shift another card’s samples',()=>{
  const {saved}=simulated(10);
  const {columns}=saved.sites[1].batches;
  for(const name of ['service','gpu','idle','queue']) delete columns[name+'8Ms'];
  const {workers}=summarize(saved.sites);
  assert.equal(workers[9].output.gpuMs,null);
  assert.equal(workers[10].output.gpuMs.p50,10.25);
});

test('large Flash reports cover every active site and GPU, preserving site and slot checks',()=>{
  const sitePart=(site,n)=>{
    const r=new RunRecorder({id,role:site?'worker':'coordinator',site,slots:maxWorkerSlots});
    r.begin();
    const workers=indexes(n,site).map(measured);
    for(const {index} of workers) r.gpu(index,{device:'Vulkan'+index});
    r.batch({seq:1,pos:0,rows:1,at:0,workers});
    const part=r.finish('ok');
    return site?readPart(packPart(part),site):part;
  };
  const parts=indexes(maxSites,0).map(i=>sitePart(i,1));
  const last=parts.at(-1),payload=packParts(parts);
  assert.equal(readParts(payload,last).parts.length,maxSites);
  assert.throws(()=>sitePart(maxSites,1),/site/);
  const big=sitePart(1,maxWorkerSlots);
  assert.equal(big.batches.columns['service'+(maxWorkerSlots-1)+'Ms'][0],maxWorkerSlots+.5);
  assert.deepEqual(readParts(packParts([parts[0],big]),big).parts[1],big);
});
