import test from 'node:test';
import assert from 'node:assert/strict';
import {checkCoordinator,coordinatorFor,coordinatorRows,coordinatorScratchBytes,cudaDecoderEnvironment,
  cudaPrefillRows,flashMtpRows,localCoordinatorRows} from '../runtime/wan/cuda-coordinator.mjs';
import {checkCoordinatorMemory,checkPrefill} from '../runtime/wan/decoder.mjs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {flashFiles} from '../runtime/wan/flash-model.mjs';
import {checkFlashBudget,flashAllocations,flashCoordinatorOptions,flashCoordinatorProbe} from '../runtime/wan/flash-runtime.mjs';
import {gpuPlan,nanoDecoderReserve,nanoSegmentLimit} from '../tools/gpu-plan.mjs';
import {nanoDecoderAllocation} from '../tools/gpu-sites.mjs';

const id='Vulkan0',pci='0000:01:00.0',GiB=2**30;
const worker={id,pci,backend:'cuda',arch:'sm_120',index:1};
const gpu={id,deviceId:pci,totalBytes:32*GiB,freeBytes:25*GiB};
const env=rows=>({MOENET_COORDINATOR:'cuda',...(rows!==16&&{MOENET_COORDINATOR_ROWS:String(rows)})});
const binding=rows=>coordinatorFor(id,[worker],[gpu],env(rows));
const ready={cudaDevice:'CUDA1',cudaPci:pci,cudaOverlap:true,draftKernels:'native-q8',batchRows:16};

function policy(t,rows) {
  const values={...env(rows),MOENET_CUDA_DRAFT:'native-q8'},before={...process.env};
  delete process.env.MOENET_COORDINATOR_ROWS;
  Object.assign(process.env,values);
  t.after(()=>{for(const k of [...Object.keys(values),'MOENET_COORDINATOR_ROWS'])
    if(before[k]===undefined) delete process.env[k];else process.env[k]=before[k];});
}

test('wide CUDA prefill needs explicit selection, sixteen wire rows and a full depth window',()=>{
  assert.equal(cudaPrefillRows({}),16);
  for(const invalid of ['8','16','32','0128','128.0','128 ','512','']) assert.throws(()=>cudaPrefillRows(env(invalid)),/COORDINATOR_ROWS/);
  assert.equal(coordinatorRows(binding(16),8,1),8);
  assert.equal(coordinatorRows(binding(16),16,128),16);
  assert.equal(cudaDecoderEnvironment(binding(16),16,12).MOENET_COORDINATOR_ROWS,undefined);
  checkCoordinator(ready,binding(16),12,16);
  checkCoordinator({...ready,batchRows:8,coordinatorRows:8},binding(16),12,8);
  checkCoordinatorMemory({},false,32768,16);
  for(const tile of [64,128,256]) {
    const c=binding(tile),depth=tile/16;
    assert.equal(c.prefillRows,tile);
    assert.equal(coordinatorRows(c,16,depth),tile);
    assert.throws(()=>coordinatorRows(c,16,depth-1),/--pipeline/);
    assert.throws(()=>coordinatorRows(c,8,128),/--rows 16/);
    assert.throws(()=>localCoordinatorRows('vulkan',16,128,env(tile)),/CUDA coordinator/);
    assert.equal(coordinatorFor(id,[worker],[gpu],{...env(tile),MOENET_COORDINATOR:'vulkan'}),undefined);
    const vars=cudaDecoderEnvironment(c,16,depth);
    assert.equal(vars.MOENET_COORDINATOR_ROWS,String(tile));
    assert.equal(vars.MOENET_GPU_ROWS,undefined);
    assert.equal(nativeEnvironment(id,env(tile)).MOENET_COORDINATOR_ROWS,undefined);
    const ok={...ready,targetMicroRows:16,coordinatorRows:tile,pipeline:depth,computeBytes:123,mtpRows:tile};
    checkPrefill(ok,depth,false,16);
    checkCoordinator(ok,c,depth,16);
    assert.throws(()=>checkCoordinator({...ok,targetMicroRows:tile},c,depth,16),/confirmation mismatch/);
    checkCoordinatorMemory(ok,false,32768,tile);
    for(const coordinatorRows of [undefined,16,String(tile),tile===128?256:128])
      assert.throws(()=>checkCoordinator({...ok,coordinatorRows},c,depth,16),/confirmation mismatch/);
    assert.throws(()=>checkCoordinator(ok,binding(16),depth,16),/confirmation mismatch/);
    assert.throws(()=>checkPrefill({...ok,batchRows:tile},depth,false,16),/16 prompt/);
    for(const bad of [{computeBytes:0},{computeBytes:undefined},{mtpRows:16}])
      assert.throws(()=>checkCoordinatorMemory({...ok,...bad},false,32768,tile),/Nano MTP/);
  }
});

test('Nano wide workspace and the calibrated BF16 reservation are paid once on the coordinator',t=>{
  policy(t,16);
  const plan=profile=>gpuPlan(16384,2,profile,[7,10,11],4096,16,'adaptive',true,[true,true,true]);
  const plain=plan('mxfp4'),calibrated=plan('mxfp4-q8');
  for(const tile of [64,128,256]) {
    process.env.MOENET_COORDINATOR_ROWS=String(tile);
    const wide=plan('mxfp4-q8'),g=wide.sites.windows.gpus[0];
    const extra=coordinatorScratchBytes('nano',wide.context,tile);
    const projection=(tile-16)*3072*(2*3*4+14.25),logits=(tile/16-1)*262144*4;
    assert.ok(extra>=(tile-16)*wide.context*16*4+projection+logits);
    assert.ok(extra>wide.context*16*4*(tile-16));
    assert.equal(g.wideScratchBytes,extra);
    assert.equal(wide.sites.windows.estimatedVramBytes-calibrated.sites.windows.estimatedVramBytes,extra);
    assert.equal(wide.sites.windows.estimatedVramBytes-plain.sites.windows.estimatedVramBytes,extra+1509949440);
    assert.equal(wide.prefillRows,16);
    assert.deepEqual(wide.sites.linux,plain.sites.linux);
    assert.equal(nanoSegmentLimit(calibrated,calibrated.sites.windows.gpus[0],worker,true,gpu.freeBytes)-
      nanoSegmentLimit(wide,g,worker,true,gpu.freeBytes),extra);
    const launch={budgetBytes:gpu.freeBytes},head=gpuModel('mxfp4-q8').head.bytes;
    const measured={coordinatorRows:tile,nativeDraft:true,weightBytes:1,headBytes:100,cacheBytes:2,headCacheBytes:3,computeBytes:4};
    const bytes=nanoDecoderAllocation(measured,wide,true,launch,worker);
    assert.equal(bytes,head+10+(tile-16)*3072*15);
    assert.equal(nanoDecoderAllocation({...measured,headBytes:head},wide,true,launch,worker),bytes);
    const tooMuch=nanoDecoderReserve(wide,g,true)+extra;
    assert.throws(()=>nanoDecoderAllocation({...measured,computeBytes:tooMuch},wide,true,launch,worker),/exceed/);
    assert.throws(()=>nanoDecoderAllocation(measured,wide,true,launch,worker,
      {weightBytes:gpu.freeBytes-head,stateBytes:1,scratchBytes:1}),/exceed/);
  }
});

test('Flash widens the CUDA target while respecting the separate 256 MiB MTP score limit',t=>{
  policy(t,256);
  const config={coordinatorBackend:'cuda'},session={context:32768,rows:16,pipeline:16,rollback:7};
  const get=s=>flashCoordinatorOptions(config,s,{strictDevice:id},[worker],[gpu]);
  assert.equal(get(session).cuda.prefillRows,256);
  assert.throws(()=>get({...session,rows:8}),/--rows 16/);
  assert.throws(()=>get({...session,pipeline:15}),/--pipeline/);
  for(const [context,mtpRows] of [[8192,256],[16384,128],[32768,64],[524288,4]]) {
    assert.equal(flashMtpRows(context,256),mtpRows);
    checkCoordinatorMemory({mtpRows,computeBytes:1024},true,context,256);
    assert.throws(()=>checkCoordinatorMemory({mtpRows:8,computeBytes:1024},true,context,256),/Flash MTP/);
  }
});

test('Flash plans with the extra workspace before launch and rechecks physical free memory and caps',()=>{
  const config={coordinatorBackend:'cuda'},session={context:32768,rows:16,pipeline:16};
  const cap=23*GiB,inventory={backends:[{backend:'cuda',devices:[{...gpu,index:worker.index}]}]};
  const probe={id:'home',devices:[{id,worker,freeBytes:gpu.freeBytes,vramLimitBytes:cap}]};
  assert.equal(flashCoordinatorProbe(probe,{},session,env(16)),probe);
  const selected=flashCoordinatorProbe(probe,config,session,env(256));
  const extra=coordinatorScratchBytes('flash',session.context,256);
  assert.equal(selected.devices[0].freeBytes,cap-extra);
  assert.equal(probe.devices[0].freeBytes,gpu.freeBytes);
  const card={...selected.devices[0],deviceId:id,id:'home/'+id,pci,coordinator:true,
    budgetBytes:cap-extra,estimatedVramBytes:cap-extra,runtimeBytes:0};
  const check=(available=gpu.freeBytes,limit=cap,planned=true)=>checkFlashBudget(
    [card],[worker],[{...gpu,freeBytes:available}],inventory,{[id]:limit},extra,planned);
  assert.equal(check().get(card.id),cap);
  assert.throws(()=>check(cap-1),/changed memory/);
  assert.throws(()=>check(cap,cap-1),/changed memory/);
  assert.throws(()=>check(cap,cap,false),/changed memory/);
  const decoder={nativeDraft:true,weightBytes:1,headBytes:100,cacheBytes:1,headCacheBytes:1,computeBytes:1};
  const stages=[{id:card.id,memory:{weights:5,cache:6,scratch:7}}];
  const charged=flashAllocations([card],stages,check(),decoder)[0].coordinator;
  assert.equal(charged,flashFiles[3].bytes-flashFiles[3].headerBytes+4);
  assert.equal(flashAllocations([card],stages,check(),{...decoder,coordinatorRows:256})[0].coordinator,
    charged+(256-16)*5632*15);
  assert.throws(()=>flashAllocations([card],stages,check(),{...decoder,headBytes:0}),/memory evidence/);
});
