import test from 'node:test';
import assert from 'node:assert/strict';
import {coordinatorFor,checkCoordinator,checkDraftStats} from '../runtime/wan/cuda-coordinator.mjs';
import {gpuPlan} from '../tools/gpu-plan.mjs';

const id='Vulkan1',gpu={id,deviceId:'00000000:AF:00.0'},worker={id,backend:'cuda',index:3};
const request={MOENET_COORDINATOR:'cuda'};
const binding={device:'CUDA3',pci:'0000:af:00.0',overlap:true,draftKernels:'native-q8'};
test('coordinator takes the private matched CUDA index and independent Vulkan PCI evidence',()=>{
  assert.equal(coordinatorFor(id,[worker],[gpu],{}),undefined);
  assert.deepEqual(coordinatorFor(id,[worker],[gpu],request),binding);
  assert.equal(coordinatorFor(id,[worker],[gpu],{...request,MOENET_CUDA_OVERLAP:'0'}).overlap,false);
  for(const bad of [{id,backend:'vulkan'}, {...worker,index:undefined}, {...worker,id:'Vulkan2'}, {...worker,index:-1}])
    assert.throws(()=>coordinatorFor(id,[bad],[gpu],request),/PCI-matched/);
  for(const devices of [[],[gpu,gpu],[{...gpu,deviceId:'GPU-8'}]])
    assert.throws(()=>coordinatorFor(id,[worker],devices,request),/PCI-matched/);
  assert.throws(()=>coordinatorFor(id,[worker],[gpu],{...request,GGML_CUDA_DEVICES:'0'}),/Virtual/);
  assert.throws(()=>coordinatorFor(id,[worker],[gpu],{...request,MOENET_CUDA_OVERLAP:'yes'}),/OVERLAP/);
  assert.throws(()=>coordinatorFor(id,[worker],[gpu],{MOENET_COORDINATOR:'other'}),/Choose/);
});
test('decoder must confirm both the physical card and requested overlap mode',()=>{
  const ready={cudaDevice:binding.device,cudaPci:binding.pci,cudaOverlap:true,draftKernels:'native-q8'};
  assert.throws(()=>checkCoordinator({...ready,draftKernels:'ggml'},binding,12),/mismatch/);
  checkCoordinator(ready,binding,12);
  checkCoordinator({...ready,cudaOverlap:false},binding,1);
  checkCoordinator({},undefined,12);
  for(const bad of [{},{...ready,cudaDevice:'CUDA1'},{...ready,cudaPci:'0000:af:00.1'},{...ready,cudaOverlap:false}])
    assert.throws(()=>checkCoordinator(bad,binding,12),/mismatch/);
  assert.throws(()=>checkCoordinator(ready,undefined,12),/Unexpected/);
});

test('native draft requires device evidence for every confirmed and proposed row',()=>{
  const row={method:'mtp',syncRows:9,steps:[{proposals:[2,5,7,11]},{proposals:[13,17]}],cudaDraftStats:{inputRows:15,outputRows:6}};
  checkDraftStats(row,binding);
  for(const cudaDraftStats of [undefined,{inputRows:14,outputRows:6},{inputRows:14,outputRows:5},{inputRows:9,outputRows:0}])
    assert.throws(()=>checkDraftStats({...row,cudaDraftStats},binding),/draft counts/);
  const control=coordinatorFor(id,[worker],[gpu],{...request,MOENET_CUDA_DRAFT:'ggml'});
  assert.equal(control.draftKernels,'ggml');
  assert.throws(()=>checkDraftStats(row,control),/Unexpected/);
  assert.throws(()=>coordinatorFor(id,[worker],[gpu],{...request,MOENET_CUDA_DRAFT:'other'}),/DRAFT/);
});

test('native draft scratch is charged once on Windows and never duplicated on the HIP workers',()=>{
  const saved={...process.env};
  const budget=()=>gpuPlan(16384,2,'mxfp4',undefined,4096,16,'adaptive',true,[true,true,true]).sites;
  try {
    process.env.MOENET_COORDINATOR='cuda';
    process.env.MOENET_CUDA_DRAFT='ggml';
    const control=budget();
    process.env.MOENET_CUDA_DRAFT='native-q8';
    const trial=budget();
    assert.equal(trial.windows.estimatedVramBytes-control.windows.estimatedVramBytes,96*2**20);
    assert.deepEqual(trial.linux,control.linux);
  } finally {
    for(const k of ['MOENET_COORDINATOR','MOENET_CUDA_DRAFT'])
      if(saved[k]===undefined) delete process.env[k]; else process.env[k]=saved[k];
  }
});
