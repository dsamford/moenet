// The CUDA decoder is a separate source build. Only the local operator selects
// it. Never interpret a remote ordinal or a Vulkan ordinal as a CUDA index.
import {coordinatorRows as configuredRows} from './context.mjs';
import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {installRoot,bundleFile,gpuBin} from './gpu-bin.mjs';
import {pciAddress} from './gpu-memory.mjs';

export function draftKernels(env=process.env) {
  const mode=env.MOENET_CUDA_DRAFT??'native-q8';
  if(!['native-q8','ggml'].includes(mode)) throw Error('Choose MOENET_CUDA_DRAFT=native-q8 or ggml');
  return mode;
}

// This is local coordinator policy. Neither a remote worker's joined
// width nor a new decoder binary opts the operator into larger batches.
export function cudaPrefillRows(env=process.env) {
  return configuredRows(16,16,env)??16;
}

export function coordinatorRows(cuda,rows,pipeline) {
  const tile=cuda?.prefillRows??16;
  if(tile===16) return rows; // Legacy 8-row sessions still use 8.
  return configuredRows(rows,pipeline,{MOENET_COORDINATOR_ROWS:String(tile)});
}

export function cudaDecoderEnvironment(cuda,rows,pipeline) {
  if(!cuda) return {};
  const tile=coordinatorRows(cuda,rows,pipeline);
  return {MOENET_COORDINATOR_PCI:cuda.pci,
    ...(cuda.draftKernels==='native-q8'&&{MOENET_CUDA_DRAFT:'native-q8'}),
    ...(cuda.overlap&&pipeline>1&&{MOENET_CUDA_OVERLAP:'1'}),
    ...(tile>16&&{MOENET_COORDINATOR_ROWS:String(tile)})};
}

export function localCoordinatorRows(backend,rows,pipeline,env=process.env) {
  const prefillRows=cudaPrefillRows(env);
  if(prefillRows>16&&backend!=='cuda') throw Error('Wide CUDA prefill requires a CUDA coordinator');
  return coordinatorRows({prefillRows},rows,pipeline);
}

export function flashMtpRows(context,tile) {
  while(tile>1&&context*32*tile*4>256*2**20) tile/=2;
  return tile;
}

// Native projection scratch is allocated outside llama.cpp. Its two
// normalized FP32 inputs, int8 codes, scales and FP32 result use 14.25
// bytes per hidden element. Round up for planned and measured admission.
export function extraProjectionBytes(width,tile=16) {
  return Math.max(0,tile-16)*width*15;
}

// Increment over the existing 16-row coordinator budget. The MTP graph
// materializes FP32 attention scores. Flash limits its physical microbatch.
// Allow two three-stream frames and the native projection. Normalized
// returns still project once per wire tile.
// The separate worker still uses the negotiated wire width.
export function coordinatorScratchBytes(model,context,tile) {
  if(tile<=16) return 0;
  if(!['nano','flash'].includes(model)||![64,128,256].includes(tile)||!Number.isSafeInteger(context)||context<1)
    throw Error('Invalid CUDA coordinator workspace');
  const flash=model==='flash',width=flash?5632:3072;
  const extra=flash?flashMtpRows(context,tile)-flashMtpRows(context,16):tile-16;
  const scores=extra*context*(flash?32:16)*4;
  const staging=(tile-16)*width*2*3*4+extraProjectionBytes(width,tile);
  const logits=(tile/16-1)*262144*4;
  return Math.ceil((scores+staging+logits)/2**20)*2**20;
}

export function coordinatorFor(device,workers,gpus,env=process.env) {
  const backend=env.MOENET_COORDINATOR??'vulkan';
  const prefillRows=cudaPrefillRows(env);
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
  return {device:'CUDA'+worker.index,pci,overlap:overlap==='1',draftKernels:draftKernels(env),
    ...(prefillRows>16&&{prefillRows})};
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

export function checkCoordinator(ready,cuda,pipeline,rows) {
  if(cuda && (ready.cudaDevice!==cuda.device || ready.cudaPci!==cuda.pci || ready.draftKernels!==cuda.draftKernels ||
      ready.cudaOverlap!==(cuda.overlap&&pipeline>1)))
    throw Error('CUDA coordinator device or pipeline confirmation mismatch');
  if(!cuda && ready.cudaDevice) throw Error('Unexpected CUDA coordinator');
  if(cuda) {
    const tile=coordinatorRows(cuda,rows??ready.batchRows,pipeline);
    if((tile>16 && ready.targetMicroRows!==rows)||((tile>16||ready.coordinatorRows!==undefined)&&ready.coordinatorRows!==tile))
      throw Error('CUDA coordinator prefill confirmation mismatch. Rebuild the requested decoder');
  }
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
