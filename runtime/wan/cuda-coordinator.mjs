// The CUDA decoder is a separate source build. Only the local operator selects
// it. Never interpret a remote ordinal or a Vulkan ordinal as a CUDA index.
import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {installRoot,bundleFile,gpuBin} from './gpu-bin.mjs';
import {pciAddress} from './gpu-memory.mjs';

export function draftKernels(env=process.env) {
  const mode=env.MOENET_CUDA_DRAFT??'native-q8';
  if(!['native-q8','ggml'].includes(mode)) throw Error('Choose MOENET_CUDA_DRAFT=native-q8 or ggml');
  return mode;
}

export function coordinatorFor(device,workers,gpus,env=process.env) {
  const backend=env.MOENET_COORDINATOR??'vulkan';
  if(backend==='vulkan') return undefined;
  if(backend!=='cuda') throw Error('Choose MOENET_COORDINATOR=cuda or vulkan');
  const local=workers.filter(w=>w.id===device);
  const gpu=gpus.filter(g=>g.id===device);
  const worker=local[0],pci=pciAddress(gpu[0]?.deviceId);
  if(local.length!==1||gpu.length!==1||worker.backend!=='cuda'||!pci||
    !Number.isSafeInteger(worker.index)||worker.index<0)
    throw Error('CUDA coordinator requires a PCI-matched native CUDA worker on the selected Windows device');
  if(env.GGML_CUDA_DEVICES!==undefined) throw Error('Virtual CUDA devices are unsupported on the coordinator');
  const overlap=env.MOENET_CUDA_OVERLAP??'1';
  if(!['0','1'].includes(overlap)) throw Error('MOENET_CUDA_OVERLAP must be 0 or 1');
  return {device:'CUDA'+worker.index,pci,overlap:overlap==='1',draftKernels:draftKernels(env)};
}

export const decoderProgram=(platform=process.platform)=>'moenet-decode'+(platform==='win32'?'.exe':'');

export function decoderDirectory(cuda,platform=process.platform) {
  if(!cuda) return gpuBin(platform);
  if(platform!=='win32') throw Error('The CUDA decoder exists only for Windows. Leave out MOENET_COORDINATOR to use the Vulkan decoder');
  if(existsSync(bundleFile)) throw Error('CUDA coordinator requires a source build');
  const bin=join(installRoot,'.cache','cuda-coordinator','bin');
  for(const name of ['moenet-decode.exe','ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll','llama.dll'])
    if(!existsSync(join(bin,name))) throw Error('Build the CUDA coordinator first. Missing '+name);
  return bin;
}

export function checkCoordinator(ready,cuda,pipeline) {
  if(cuda && (ready.cudaDevice!==cuda.device || ready.cudaPci!==cuda.pci || ready.draftKernels!==cuda.draftKernels ||
      ready.cudaOverlap!==(cuda.overlap&&pipeline>1)))
    throw Error('CUDA coordinator device or pipeline confirmation mismatch');
  if(!cuda && ready.cudaDevice) throw Error('Unexpected CUDA coordinator');
}

export function checkDraftStats(row,cuda) {
  const stats=row.cudaDraftStats;
  if(cuda?.draftKernels!=='native-q8') {
    if(stats!==undefined) throw Error('Unexpected native CUDA draft evidence');
    return;
  }
  if(!Number.isSafeInteger(stats?.inputRows)||!Number.isSafeInteger(stats?.outputRows)||
     stats.outputRows<0||stats.inputRows!==row.syncRows+stats.outputRows||
     (['mtp','extend','cost'].includes(row.method)&&stats.outputRows!==row.steps.reduce(
       (n,x)=>n+x.proposals.length-(row.method==='extend'?x.extendProposed:0),0))||
     (row.method==='ahead'&&stats.outputRows!==row.steps.reduce(
       (n,x)=>n+(Number.isSafeInteger(x.mtpDrafted)&&x.mtpDrafted>=0?x.mtpDrafted:NaN),0)))
    throw Error('Missing or incorrect native CUDA draft counts');
}
