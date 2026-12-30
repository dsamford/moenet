// Offline only. Never open a registration server, probe a card or submit a job.
import assert from 'node:assert/strict';
import test from 'node:test';
import {checkResult,checkSession,request,waitForReport} from './trial.mjs';
import {routed} from '../../runtime/wan/network.mjs';

const id='abc123abc123abcd';
const cards=['cuda','hip','hip'].map((backend,index)=>({backend,id:'Vulkan'+Number(index===2),
  path:'matrix',experts:'int8',sha256:{worker:'w'+index,library:'lib'+index}}));
const workers=cards.map(({id:device,...fields},index)=>({index,site:index?'linux':'windows',device,...fields}));
const settings={tokens:16384,rows:16,capacity:4096,pipeline:12,returnMode:'head',warmup:true,draftMode:'adaptive',draftPolicy:'fixed-4'};
const transfer={mode:'cache-only',transferredBytes:0};
const base={kind:'moenet-strict-gpu-v2',workers,strictGpu:true,context:32768,modelSha256:'model',
  headSha256:'head',promptSha256:'prompt',workload:'extended-handover',warmup:true,warmupPrefix:16384,
  promptTokens:16384,prefillRows:16,pipeline:12,returnMode:'head',draftPolicy:'fixed-4',rollbackWindow:7};
const ready=()=>structuredClone({profile:'mxfp4',coordinator:'cuda',draftKernels:'native-q8',gpuWorkers:cards.slice(0,1),
  workers:[{id,status:'ready',requests:0,allowInference:true,cacheOnly:true,tail:true,resident:true,
    limits:{rows:16,drafts:7,depth:16},transfer,gpuWorkers:cards.slice(1),devices:['Vulkan0','Vulkan1']}]});

test('the trial leaves placement to the server and requests fixed-4 on the seven-slot wire protocol',()=>{
  for(const prime of [true,false]) assert.deepEqual(request(id,'run.json',prime),{
    command:'run',id,out:'run.json',tokens:16384,outputTokens:prime?256:4096,extendedHandover:true,
    pipeline:12,rows:16,returnMode:'head',warmup:true,draftMode:'adaptive',policy:'fixed-4'
  });
});

test('the preflight refuses stale workers, missing capabilities, transfers and a non-native coordinator',()=>{
  checkSession(ready(),id,base,0);
  for(const change of [
    s=>delete s.coordinator,s=>delete s.draftKernels,s=>s.workers[0].status='offline',s=>s.workers[0].requests++,
    s=>s.workers[0].limits.depth=8,s=>s.workers[0].limits.rows=8,s=>s.workers[0].limits.drafts=3,
    s=>s.workers[0].allowInference=false,s=>s.workers[0].transfer.transferredBytes=1,
    s=>s.workers[0].gpuWorkers[0].sha256.library='different',s=>s.gpuWorkers[0].experts='nvfp4',
    s=>s.workers[0].gpuWorkers.pop(),s=>s.workers[0].tail=false
  ]) {
    const status=ready();
    change(status);
    assert.throws(()=>checkSession(status,id,base,0));
  }
});

function result(layerCounts,index,reused=false) {
  const output=index===1?256:4096;
  let offset=0;
  return {...base,coordinator:{backend:'cuda',draftKernels:'native-q8',overlap:true},
    cudaDraftStats:{inputRows:17000,outputRows:180},residency:{enabled:true,capacity:4096,decoderPid:51,reused,request:index},
    stop:'cap',generatedTokens:output,tokens:Array(output).fill(1234),steps:[{}],placement:{layerCounts},
    coverage:workers.map(({index,device,site},i)=>({index,device,site,calls:1025,blocks:routed.slice(offset,offset+=layerCounts[i])})),
    transfer:index===1?transfer:null,timings:{warmupMs:0,startupBatches:0}};
}

test('automatic splits and a reload are recorded while migration inside a warm request is rejected',()=>{
  const a=[6,11,11],b=[8,10,10];
  const prime=result(a,1),warm=result(a,2,true),moved=result(b,3),last=result(b,4,true);
  checkResult(prime,base,1,{layerCounts:a});
  checkResult(warm,base,2,{layerCounts:a},prime);
  assert.throws(()=>checkResult(moved,base,3,{layerCounts:b},warm));
  moved.rebalance={reload:true};
  checkResult(moved,base,3,{layerCounts:b},warm);
  checkResult(last,base,4,{layerCounts:b},moved);
  assert.throws(()=>checkResult(last,base,4,{layerCounts:b},warm));
  for(const change of [r=>r.coverage[2].blocks.pop(),r=>r.coverage[0].calls--,r=>r.cudaDraftStats.outputRows=0,
    r=>r.coordinator.overlap=false,r=>r.residency.decoderPid++,r=>r.timings.warmupMs=1]) {
    const bad=structuredClone(last);change(bad);
    assert.throws(()=>checkResult(bad,base,4,{layerCounts:b},moved));
  }
});

test('the poll loop only reads status, requires the exact completed request and stops on disconnect',async()=>{
  const status=ready(),worker=status.workers[0],phases=['starting','running','rebalancing','running','resident'];
  const options={sleep:async()=>{},progress:()=>{},send:async msg=>{
    assert.deepEqual(msg,{command:'list'});
    worker.status=phases.shift();
    if(worker.status==='resident') Object.assign(worker,{session:settings,requests:1,last:'Report written to run.json'});
    return status;
  }};
  checkSession(await waitForReport(id,1,'run.json',options),id,base,1);
  phases.push('resident','offline');
  await assert.rejects(waitForReport(id,1,'stale.json',options),/different request/);
  await assert.rejects(waitForReport(id,1,'run.json',options),/changed/);
});
