// Offline planning only. This module never opens sockets or loads model weights.
import {isIP} from 'node:net';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {fitsGpuFileLimit,gpuLayout,gpuModel,gpuProfiles,nativeExperts,windowsRange} from '../runtime/wan/gpu-model.mjs';
import {batchRows,defaultRows,largestRows,maxRows,maxGpuDraft} from '../runtime/wan/context.mjs';
import {legacyPipeline,pipelineDepth} from '../runtime/wan/lanes.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';
import {evenCounts,layerFile,layerLayout,maxBoxes,maxCards} from '../runtime/wan/layer-files.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {decoderChoice} from '../runtime/wan/gpu-experiment.mjs';
import {automaticCosts} from '../runtime/wan/automatic-costs.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {residentPeak,residentPeaks,residentPrices,residentStages,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {nanoFixedCosts,nanoSplitCuts,nanoSplits} from '../runtime/wan/nano-split-layout.mjs';
import {bindResidentLayout} from '../runtime/wan/resident-memory.mjs';
import {coordinatorDevices,isNative,siteChoice} from '../runtime/wan/gpu-native.mjs';
import {maxContext,routed,segmentRowBytes,headRowBytes} from '../runtime/wan/network.mjs';
import {stageCap,stageContext} from './native-long.mjs';

const full=maxContext-stageCap;
const checkpointRows=64,timeoutMs=600000;

// Aligned tensor spans from the pinned V4 GGUF directories. A routed block
// owns all following dense blocks up to the next route, or the tail at 38.
// Quantization varies by layer in IQ2. MXFP4 uses one size per block type.
const attention=new Set([3,7,12,17,22,27,32,36]);
const iq2LayerBytes=[
  829544736,798934496,1091082016,829544736,949929440,949929440,990418720,
  930208032,949929440,949929440,1040750368,980539680,1000261088,1000261088,
  1040750368,980539680,1000261088,1000261088,839423776,779213088,798934496,
  798934496,839423776,779213088,798934496,839423776,779213088,798934496
];
const mxfp4LayerBytes=routed.map((b,i)=>(attention.has(b)?1779910880:1815127456)+
  ((routed[i+1]??38)-b-1)*65777952);

// Bytes of metadata at the start of every GGUF in a profile. It stays in system
// memory, but the estimate keeps charging it once per file set.
const headerBytes=model=>model.files[2][0]-(model.id==='iq2'?iq2LayerBytes:mxfp4LayerBytes).slice(7,14).reduce((a,b)=>a+b,0);

export function layerWeights(model,layerFiles=false) {
  if(layerFiles) return model.id==='iq2'?iq2LayerBytes:mxfp4LayerBytes;
  const sizes=[...(model.id==='iq2'?iq2LayerBytes:mxfp4LayerBytes)];
  // Preserve the original conservative file budgets, charging the header
  // once to the owner of the first block even when two GPUs open that file.
  for(let part=0;part<4;part++) {
    const first=part*7;
    sizes[first]+=model.files[part+1][0]-sizes.slice(first,first+7).reduce((a,b)=>a+b,0);
  }
  return sizes;
}

// Memory of the GPU runtime around a native worker's own buffers. Measured with
// HIP on an R9700: up to 656 MiB above the rest of this estimate. With CUDA on an
// RTX 4090 under Linux up to 516 MiB above its own buffers. Unmeasured on Windows.
// This is for a native worker of an unknown card. gpu-cards.mjs has each card's own.
const nativeRuntimeBytes=768*2**20;

const spineStates=returnHead=>returnHead?3:5;
const recurrentState=(maxDraft,ahead)=>(2343168+(maxDraft-3)*141888)*(ahead?4:1);
const scoreBuffer=(context,rows)=>context*rows*16*4;

// A segment reports only its own buffers. Preserve the same runtime,
// coordinator, head and draft allowances as the admission estimate when
// reconciling those reports against the device's launch budget.
export function nanoSegmentLimit(plan,g,worker,returnHead,budget) {
  let available=budget-runtimeReserve(worker)-(g.draftScratchBytes??0);
  if(g.index===0) {
    const model=gpuModel(plan.profile);
    available-=model.files[0][0]+model.head.bytes+g.headStateBytes+
      spineStates(returnHead)*recurrentState(plan.maxDraft,plan.draftMode==='ahead')+
      scoreBuffer(plan.context,plan.prefillRows);
  }
  return available;
}

export function gpuBudget(index,{segments,blocks},context,model,weights,prefillRows,maxDraft,returnHead,native,ahead=false,layerFiles=false) {
  const windows=index===0;
  const first=routed.indexOf(blocks[0]),end=first+blocks.length;
  // Reserve the extra file, recurrent states and context scratch on the
  // final worker. Keep the Windows estimate conservative (full spine).
  const tail=returnHead&&end===routed.length;
  const weightFileBytes=(layerFiles?headerBytes(model):0)+(tail?model.tail.bytes:0)+weights.slice(first,end).reduce((a,b)=>a+b,0)+(windows?model.files[0][0]+model.head.bytes:0);
  // Count the selected physical layers, including dense recurrent blocks.
  // Five more recurrent blocks live on the spine and the head has its own KV.
  const kv=1280*context;
  const attn=blocks.filter(b=>attention.has(b)).length;
  const spine=windows?spineStates(returnHead):0;
  const recurrence=(routed[end]??38)-blocks[0]-attn+(tail?2:0);
  // Nano rs_replay retains one recurrent state plus pending conv/GDN rows.
  // Each additional rollback position costs 141,888 bytes per recurrent layer.
  // Sending ahead, llama.cpp also keeps this state for three earlier batches.
  // A native worker's own window spans batches and needs nothing more.
  const recurrentBytes=recurrentState(maxDraft,ahead);
  // A native worker keeps a snapshot of the update state after each row that
  // can be rolled back, and the convolution inputs of a batch.
  const segmentRecurrentBytes=native?786432*(maxDraft+2)+67584*(maxDraft+prefillRows+4):recurrentBytes;
  const targetStateBytes=attn*kv+recurrence*segmentRecurrentBytes+spine*recurrentBytes;
  const headStateBytes=windows?kv:0;
  const estimatedWeightAndStateBytes=weightFileBytes+targetStateBytes+headStateBytes;
  // Each attention graph can reserve score scratch even when its worker
  // executes multiple contexts sequentially on a shared device. All layer
  // files of a worker share one context.
  const oneScoreMatrixPerGraphBytes=((layerFiles?1:segments.length)+Number(windows)+Number(tail))*scoreBuffer(context,prefillRows);
  // The native draft nodes replace the sidecar's Q8 weights in place in
  // the budget. Allow for projections, staging and CUDA graph allocations
  // once on the coordinator, before scoring *each* possible cut.
  const draftScratchBytes=windows && native && process.env.MOENET_COORDINATOR==='cuda' &&
    process.env.MOENET_CUDA_DRAFT!=='ggml'?96*2**20:0;
  const runtimeBytes=(native===true?nativeRuntimeBytes:native||0)+draftScratchBytes;
  const nominalVramBytes=32*2**30;
  return {
    index,segments,routedBlocks:blocks,
    nominalVramBytes,weightFileBytes,targetStateBytes,headStateBytes,estimatedWeightAndStateBytes,
    ...(draftScratchBytes&&{draftScratchBytes}),
    remainingBeforeScratchBytes:nominalVramBytes-estimatedWeightAndStateBytes,
    oneScoreMatrixPerGraphBytes,...(native&&{runtimeBytes}),estimatedVramBytes:estimatedWeightAndStateBytes+oneScoreMatrixPerGraphBytes+runtimeBytes
  };
}

function siteBudget(windows,gpus,head,layerFiles=false) {
  const segments=[...new Set(gpus.flatMap(g=>g.segments))];
  const sum=key=>gpus.reduce((n,g)=>n+g[key],0);
  return {
    gpu:windows?'NVIDIA GeForce RTX 5090':'AMD Radeon AI PRO R9700',
    coordinator:windows,mtp:windows,workers:gpus.map(g=>g.index),gpus,
    routedBlocks:gpus.flatMap(g=>g.routedBlocks),
    files:[...(layerFiles?segments.map(layerFile):['manifest.json',...segments.map(i=>'segment-'+i+'.gguf')]),
      ...(windows?['spine.gguf',head.file]:[])],
    nominalVramBytes:sum('nominalVramBytes'),weightFileBytes:sum('weightFileBytes'),
    targetStateBytes:sum('targetStateBytes'),headStateBytes:sum('headStateBytes'),
    estimatedWeightAndStateBytes:sum('estimatedWeightAndStateBytes'),
    remainingBeforeScratchBytes:sum('remainingBeforeScratchBytes'),
    oneScoreMatrixPerGraphBytes:sum('oneScoreMatrixPerGraphBytes'),
    estimatedVramBytes:sum('estimatedVramBytes')
  };
}

// A single duplex site link carries one raw frame each way per sweep.
// Local workers use IPC. Their number does not change the WAN payload.
function wanTraffic(rows,sweeps,returnHead) {
  const frameBytes=rows*segmentRowBytes+16*sweeps;
  const linuxToWindowsBytes=returnHead?rows*headRowBytes+16*sweeps:frameBytes;
  return {rows,sweeps,windowsToLinuxBytes:frameBytes,linuxToWindowsBytes,totalBytes:frameBytes+linuxToWindowsBytes};
}

// Prefer 16 rows when the context fits. The implicit wire value must stay
// eight for older peers, so resolve the planning default before serialization.
export function plannedRows(rows,context) {
  return rows===undefined?largestRows(context):batchRows(rows,context);
}

export function gpuDraftMode(value,supported=true,ahead=supported) {
  if(value===undefined) return supported?'adaptive':'fixed';
  if(!['fixed','adaptive','ahead'].includes(value)) throw Error('Choose --draft adaptive, fixed or ahead');
  if(value==='ahead'&&!(supported&&ahead)) throw Error('Sending ahead requires an upgraded worker. Use --draft adaptive or upgrade both sites.');
  if(value==='adaptive'&&!supported) throw Error('Adaptive drafting requires an upgraded worker. Use --draft fixed or upgrade both sites.');
  return value;
}

// 'adaptive' on the wire reserves seven rollback slots. The coordinator can
// switch policies within that window without reloading resident workers.
export const defaultGpuPolicy='fixed-4';
export function gpuDraftSelection(requested,{policy,resident,supported=true,ahead=supported}={}) {
  if(requested===defaultGpuPolicy) {
    if(policy!==undefined) throw Error('Choose one draft policy');
    policy=requested;
    requested='adaptive';
  }
  // A session that sends ahead can also run every policy with the same rollback window.
  if(requested==='adaptive'&&policy!==undefined&&resident==='ahead') requested=undefined;
  const draftMode=gpuDraftMode(requested===undefined?resident:requested,supported,ahead);
  if(requested===undefined&&policy===undefined&&draftMode==='adaptive') policy=defaultGpuPolicy;
  const k=decoderChoice(draftMode,policy);
  return {draftMode,policy,proposalLimit:typeof k==='number'?k:maxGpuDraft};
}

export function nanoVerifyRows(draftMode,policy) {
  // A finished report represents an unspecified CLI policy as null.
  const choice=decoderChoice(draftMode,policy??undefined);
  return typeof choice==='number'?choice+1:0;
}

// The rollback window stays fixed in a resident session. The draft
// policy can change between requests, even for the same loaded route.
export function nanoCalibration(history,sites,{profile,digest,rows,tokens,draftMode,policy},options) {
  const scope=p=>{
    return {model:'nano',digest,profile,rows,verifyRows:nanoVerifyRows(draftMode,p),
      draftMode,draft:p??draftMode,context:Math.ceil(Math.log2(Math.max(1,tokens)))};
  };
  return {
    expertPlan:automaticCosts(history,scope(policy),sites,options),
    onPhaseSample:(sample,active)=>{
      if(sample.draftMode!==draftMode) return;
      // A two-site elastic pool may omit GPUs. Preserve the binding of
      // its offer, but index the report by the actual loaded workers.
      const observed=active?[{...sites[0],devices:active.slice(0,1)},{...sites[1],devices:active.slice(1)}]:sites;
      history.record(scope(sample.policy),observed,sample);
    }
  };
}

export function gpuPlan(tokens=full,linuxCount=1,profile='iq2',counts,outputCap=stageCap,rows,requested,returnHead=false,native=[],policy,layers) {
  if(typeof returnHead!=='boolean'||(returnHead&&!nativeExperts(profile))) throw Error('Head return requires MXFP4');
  const model=gpuModel(profile);
  const context=stageContext(tokens,outputCap),prefillRows=plannedRows(rows,context);
  const {draftMode,policy:draftPolicy,proposalLimit}=gpuDraftSelection(requested,{policy});
  const maxDraft=draftMode==='fixed'?mtp.width:maxGpuDraft;
  // One file per layer: any split over any number of cards in each box.
  const local=layers?.localCards??1;
  if(layers) checkCards(local,linuxCount,layers.boxes,layers.alone);
  const weights=layerWeights(model,Boolean(layers));
  const layout=layers?layerLayout(counts??evenCounts(local+linuxCount)):gpuLayout(linuxCount,profile,counts);
  if(layout.length!==local+linuxCount) throw Error('Expected one layer count per GPU');
  const gpus=layout.map((part,i)=>gpuBudget(i,part,context,model,weights,prefillRows,maxDraft,returnHead,native[i],draftMode==='ahead',Boolean(layers)));
  // A machine of a longer chain budgets its own cards, the coordinator all.
  const from=layers?.box?local+layers.boxes.slice(0,layers.box-1).reduce((a,b)=>a+b,0):local;
  const remote=layers?.box?gpus.slice(from,from+layers.boxes[layers.box-1]):gpus.slice(local);
  const prefillBatches=Math.ceil(tokens/prefillRows);
  // Budget VRAM for the rollback window, but WAN traffic for the selected policy.
  const remaining=outputCap-1;
  const tile=Math.min(proposalLimit+1,remaining);
  const worstRows=tile*(remaining-tile)+tile*(tile+1)/2;
  return {
    kind:'moenet-gpu-plan-v2',profile,modelSha256:model.sha256,strictGpu:true,layout:layers?'layer-files':'direct-v4',codec:'raw',
    promptTokens:tokens,outputCap,context,reservedPositions:tokens+outputCap,
    prefillRows,prefillBatches,draftMode,maxDraft,...(draftPolicy&&{draftPolicy}),proposalLimit,checkpointRows,checkpoints:Math.ceil(tokens/checkpointRows),
    routedLayers:routed.length,layerCounts:gpus.map(g=>g.routedBlocks.length),
    sites:{windows:siteBudget(true,gpus.slice(0,local),model.head,Boolean(layers)),linux:siteBudget(false,remote,undefined,Boolean(layers))},
    wan:{
      crossingsPerSweep:2,links:['Windows -> Linux','Linux -> Windows'],
      helloBytes:2*helloBytes,
      prefill:wanTraffic(tokens,prefillBatches,returnHead),
      decodeAllAccepted:wanTraffic(remaining,Math.ceil(remaining/(proposalLimit+1)),returnHead),
      decodeAllRejected:wanTraffic(worstRows,remaining,returnHead)
    },
    caveats:[
      'Planning estimates only. Full-window allocation, GPU operation coverage and parity require live validation.',
      'Check free memory separately on each GPU. Scratch, driver reservations, repacking and alignment require extra space.',
      'Score illustration assumes one dense FP32 matrix per attention graph, 16 heads and one full prompt batch.',
      'WAN counts are raw application bytes. Session hello is separate. TLS, packet overhead and retries are excluded.',
      'GPU-only model compute still uses host orchestration, staging and mutual TLS. Both sites see plaintext activations.'
    ]
  };
}

// Only a session that says so has every card in one computer.
function checkCards(local,remote,boxes=[remote],alone=false) {
  if(alone) {
    if(remote!==0||boxes.length!==1) throw Error('A session on one computer has no other GPUs');
    if(!Number.isInteger(local)||local<2||local>maxCards) throw Error('A session on one computer needs 2 to '+maxCards+' GPUs');
    return;
  }
  if(boxes.reduce((a,b)=>a+b,0)!==remote) throw Error('Expected the GPU count of every machine');
  for(const n of [local,...boxes]) if(!Number.isInteger(n)||n<1||n>maxCards) throw Error('Expected 1 to '+maxCards+' GPUs per box');
}

function checkKeys(value,keys,name) {
  if(!value||typeof value!=='object'||Array.isArray(value)) throw Error('Expected '+name+' object');
  for(const key of Object.keys(value)) {
    if(!keys.includes(key)) throw Error('Unexpected '+name+' option: '+key);
  }
}

function* candidateSplits(linuxCount,first,last) {
  for(let w=first;w<=last;w++) {
    const linux=routed.length-w;
    if(linuxCount===1) yield [w,linux];
    else for(let n=1;n<linux;n++) {
      const counts=[w,n,linux-n];
      if(fitsGpuFileLimit(counts)) yield counts;
    }
  }
}

function better(score,previous) {
  if(!previous) return true;
  for(const [i,value] of score.entries()) if(value!==previous[i]) return value<previous[i];
  return false;
}

// Cold selection and resident review must rank the same movable stages
// in the same units. Never compare a layer count with milliseconds.
export function gpuStageCosts(cards,counts,shared,local=1) {
  const linux=cards.slice(local);
  const timed=linux.every(c=>c.layerMs!==undefined);
  const costs=linux.map((c,i)=>counts[i+local]*(timed?c.layerMs:1));
  if(shared) {
    // When only Linux has timings, estimate Windows at their median, so that one
    // slow card does not take layers from Windows. The estimate is used for
    // ranking only.
    const sorted=timed?linux.map(c=>c.layerMs).sort((a,b)=>a-b):[1],mid=sorted.length>>1;
    const midpoint=sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;
    costs.unshift(...cards.slice(0,local).map((c,i)=>(timed?c.layerMs??midpoint:1)*counts[i]));
  }
  return costs;
}

// Any split of the layers over any number of cards, without listing them all
// (8 + 8 cards have millions). The order of preference is the same as below:
// the slowest stage, total work, the spread between stages, spare memory on
// the tightest card, then the earliest cut. Each step fixes one limit and asks
// whether a split within all limits so far exists. `cut(i,start)` says whether
// card i may start with that layer, which limits the cuts between two boxes.
// A resident profile prices a specific range. Two equally wide ranges on
// one card need not have the same cost, so consider every feasible interval.
// When present, serialMs breaks peak-stage ties with generation latency.
// Summing the physical GPU demands would count concurrent work twice.
export function chooseLayers(cards,cut,cost,vram,layers=routed.length,sliceMs,serialMs) {
  const n=cards.length,width=layers+1;
  // Flash solves this for up to 1,023 subsets of its cards, so everything the
  // search asks repeatedly is read from flat tables.
  const need=new Float64Array(n*layers*width),starts=[];
  const at=(i,s,c)=>(i*layers+s)*width+c;
  for(let i=0;i<n;i++) for(let s=0;s<layers;s++) {
    starts.push(Boolean(cut(i,s)));
    for(let c=1;c<=layers-s;c++) need[at(i,s,c)]=vram(i,s,c);
  }
  const spare=(i,s,c)=>cards[i].budgetBytes-need[at(i,s,c)];
  const best=new Float64Array((n+1)*width),pick=new Int32Array(n*layers);
  // Smallest sum of the stage weights from card i and layer s to the end.
  function shortest(weight) {
    best.fill(Infinity);
    best[n*width+layers]=0;
    for(let i=n-1;i>=0;i--) for(let s=0;s<layers;s++) {
      if(!starts[i*layers+s]) continue;
      let least=Infinity,count=0;
      for(let c=1;c<=layers-s;c++) {
        const rest=best[(i+1)*width+s+c];
        if(rest===Infinity) continue;
        const w=weight(i,s,c)+rest;
        if(w<least) {least=w;count=c;}
      }
      best[i*width+s]=least;
      pick[i*layers+s]=count;
    }
    if(best[0]===Infinity) return null;
    const counts=[];
    for(let i=0,s=0;i<n;i++) {counts.push(pick[i*layers+s]);s+=counts[i];}
    return {total:best[0],counts};
  }
  // Integers, so that equal sums compare as equal in any order.
  let ms,stages,serial;
  if(sliceMs) {
    const prices=new Float64Array(need.length),values=new Set();
    if(serialMs) serial=new Float64Array(need.length);
    const checked=value=>{
      const price=Math.round(value*1e6);
      if(!(price>0&&price<=Number.MAX_SAFE_INTEGER/n)) throw Error('Invalid resident stage cost');
      return price;
    };
    for(let i=0;i<n;i++) for(let s=0;s<layers;s++) if(starts[i*layers+s]) {
      for(let c=1;c<=layers-s;c++) if(spare(i,s,c)>=0) {
        const price=checked(sliceMs(i,s,c));
        prices[at(i,s,c)]=price;
        if(serial) serial[at(i,s,c)]=checked(serialMs(i,s,c));
        values.add(price);
      }
    }
    ms=(i,s,c)=>prices[at(i,s,c)];
    stages=[...values];
  } else {
    const unit=cards.map((_,i)=>Math.round(cost(i)*1e6));
    ms=(i,s,c)=>unit[i]*c;
  }
  let most=Infinity,least=0,room=0;
  const within=()=>shortest((i,s,c)=>{
    const value=ms(i,s,c);
    return value<=most&&value>=least&&spare(i,s,c)>=room?(serial?serial[at(i,s,c)]:value):Infinity;
  });
  if(!within()) {
    const closest=shortest((i,s,c)=>Math.max(0,-spare(i,s,c)));
    return {closest:closest?.counts};
  }
  stages??=[...new Set(cards.flatMap((_,i)=>Array.from({length:layers},(_,c)=>ms(i,0,c+1))))];
  stages.sort((a,b)=>a-b);
  // Smallest or largest value for which `works` holds, in a sorted list.
  function bound(list,works,largest) {
    let lo=0,hi=list.length-1;
    while(lo<hi) {
      const mid=largest?Math.ceil((lo+hi)/2):Math.floor((lo+hi)/2);
      if(works(list[mid])) largest?lo=mid:hi=mid;
      else if(largest) hi=mid-1;
      else lo=mid+1;
    }
    return list[lo];
  }
  most=bound(stages,v=>{most=v;return within();});
  const {total}=within();
  least=bound([0,...stages],v=>{least=v;return within()?.total===total;},true);
  const spares=new Set([0]);
  for(let i=0;i<n;i++) for(let s=0;s<layers;s++) for(let c=1;c<=layers-s;c++) if(spare(i,s,c)>0) spares.add(spare(i,s,c));
  room=bound([...spares].sort((a,b)=>a-b),v=>{room=v;return within()?.total===total;},true);
  return within();
}

// The same Vulkan ordinal can exist on both sites. Keep model identity and
// ownership separate from the card count chosen for this particular cut.
export function nanoResidentStages({profile,expertPlan,layers},devices) {
  if(!expertPlan||!nativeExperts(profile)||expertPlan.modelSha256!==gpuModel(profile).sha256) return;
  validateExpertPlan(expertPlan,'nano');
  const local=layers?.localCards??1;
  return residentStages(expertPlan,devices.map((d,i)=>({...d,site:i<local?'coordinator':'remote'})),'nano');
}

const nanoCards=(cards,source,local)=>cards.map((c,i)=>({...c,site:i<local?'coordinator':'remote',nanoSplit:source[i].nanoSplit===true}));

// A fixed expert map can force a different owner even if all whole layers
// already fit. Price it while making cuts, before the final local binding.
export function chooseNanoLayers(cards,cut,unit,vram,stages,previous,reserved) {
  const fixed=stages?.plan?.exact?.fixed.length;
  if(fixed) {
    const terms=nanoFixedCosts(cards,stages.plan,reserved);
    if(!terms) return {};
    const need=(i,s,n)=>terms[i].fits(s,n)?vram(i,s,n)+terms[i].bytes:Infinity;
    const serial=(i,s,n)=>stages.cost(i,s,n)+terms[i].ms;
    const peak=(i,s,n)=>residentPeak(stages,i,s,n,terms[i]);
    return chooseLayers(cards,cut,unit,need,routed.length,peak,serial);
  }
  const phased=stages?.plan?.exact||stages?.wholePhases;
  const peak=phased?(i,s,n)=>residentPeak(stages,i,s,n):stages?.cost;
  const result=chooseLayers(cards,cut,unit,vram,routed.length,peak,phased&&stages.cost);
  if(!result.counts&&stages?.split)
    result.counts=nanoSplitCuts({cards,stages,cut,vram,previous,reserved});
  return result;
}

// Do not put capability flags, profiles or guessed native ordinals in a plan.
function assignNano(devices,source,local,options) {
  const result=nanoSplits({...options,devices:nanoCards(devices,source,local)});
  if(!result) return;
  result.devices=result.devices.map(({site,nanoSplit,...d})=>d);
  return result;
}

// Rebuild whole-layer memory from scratch before testing the exact incumbent.
// This avoids adding IPC buffers twice or inheriting a candidate's helper.
export function repriceNanoLayout(options,plan,previous) {
  const {tokens,profile,outputCap,rows,draftMode,returnHead,layers,devices:source}=options;
  const layerCounts=previous.layerCounts,local=layers?.localCards??1;
  const {sites}=gpuPlan(tokens,layerCounts.length-local,profile,layerCounts,outputCap,rows,draftMode,
    returnHead,plan.devices.map(d=>runtimeReserve(d.worker)),undefined,layers);
  const budgets=[...sites.windows.gpus,...sites.linux.gpus];
  const devices=plan.devices.map(({ipcBytes,...d},i)=>{
    const {estimatedVramBytes}=budgets[i];
    const stageMs=d.layerMs===undefined?null:d.layerMs*layerCounts[i];
    return {...d,estimatedVramBytes,spareBytes:d.budgetBytes-estimatedVramBytes,stageMs};
  });
  const stages=plan.expertCostMs&&nanoResidentStages(options,devices);
  if(previous.expertMoves?.length) {
    if(!layers||!stages||!(options.expertPlan.splits.length||stages.plan?.exact)) return;
    return assignNano(devices,source,local,{stages,layerCounts,previous,retain:true});
  }
  if(stages?.plan?.exact?.fixed.length||devices.some(d=>d.spareBytes<0)) return;
  return {devices,...residentPrices(stages,layerCounts)};
}

// A single WAN request and response carries the same residual for every
// cut. Search the overlap of the two caches only after both peers opt in.
export function chooseGpuLayout({tokens=full,profile='iq2',devices,outputCap=stageCap,rows,draftMode,returnHead=false,flexible=false,fullCache=false,layers,expertPlan,previous,reserved}) {
  if(layers?!Array.isArray(devices)||devices.length<2:!Array.isArray(devices)||![2,3].includes(devices.length))
    throw Error('Expected one Windows GPU followed by one or two Linux GPUs');
  const local=layers?.localCards??1,linuxCount=devices.length-local;
  if(layers) checkCards(local,linuxCount);
  if(typeof flexible!=='boolean'||typeof fullCache!=='boolean') throw Error('Invalid flexible GPU placement mode');
  // With layer files the only limits are the files that each site has.
  const [first,last]=layers?[Math.max(local,layers.remoteFrom??0),Math.min(routed.length-linuxCount,layers.localTo??routed.length)]:
    windowsRange(linuxCount,profile,flexible,fullCache);
  if(first>last) throw Error('No layer split fits the layer files of both sites. The coordinator has layers 1 to '+
    (layers.localTo??routed.length)+', the worker '+((layers.remoteFrom??0)+1)+' to '+routed.length);
  const shared=Boolean(layers)||first!==last;
  const cards=Array.from(devices,(d,i)=>{
    if(typeof d?.id!=='string'||!d.id.trim()) throw Error('Missing GPU id at '+i);
    const {id,freeBytes,vramLimitBytes,layerMs,worker}=d;
    if(!Number.isSafeInteger(freeBytes)||freeBytes<0) throw Error('Invalid freeBytes on '+id);
    if(vramLimitBytes!==undefined&&(!Number.isSafeInteger(vramLimitBytes)||vramLimitBytes<=0))
      throw Error('Invalid vramLimitBytes on '+id);
    if(layerMs!==undefined&&(!Number.isFinite(layerMs)||layerMs<=0||!Number.isFinite(layerMs*routed.length)))
      throw Error('Invalid layerMs on '+id);
    return {id,...(worker&&{worker}),freeBytes,vramLimitBytes,layerMs,budgetBytes:Math.min(freeBytes,vramLimitBytes??freeBytes)};
  });
  if([cards.slice(0,local),cards.slice(local)].some(box=>new Set(box.map(c=>c.id)).size!==box.length)) throw Error('Linux workers require distinct GPUs');
  const timed=cards.slice(local).every(c=>c.layerMs!==undefined);
  const allTimed=timed&&cards.slice(0,local).every(c=>c.layerMs!==undefined);
  const resident=nanoResidentStages({profile,expertPlan,layers},devices);
  const fixed=expertPlan?.exact?.fixed.length;
  const split=resident&&layers&&(expertPlan.splits.length||expertPlan.exact)&&devices.some(d=>d.nanoSplit===true);
  if(fixed&&!split) throw Error('Insufficient GPU memory or eligible layer-file workers for fixed Nano expert placement');
  let best,shortfall=Infinity,shortage;
  const natives=cards.map(c=>runtimeReserve(c.worker));
  let candidates;
  if(layers) {
    const model=gpuModel(profile),context=stageContext(tokens,outputCap),prefillRows=plannedRows(rows,context);
    const mode=gpuDraftSelection(draftMode).draftMode,maxDraft=mode==='fixed'?mtp.width:maxGpuDraft,weights=layerWeights(model,true);
    const unit=gpuStageCosts(cards,Array(cards.length).fill(1),true,local);
    const cut=(i,start)=>i!==local||(start>=first&&start<=last);
    const vram=(i,start,count)=>{
      const segments=Array.from({length:count},(_,k)=>start+k);
      return gpuBudget(i,{segments,blocks:segments.map(k=>routed[k])},context,model,weights,prefillRows,maxDraft,returnHead,natives[i],mode==='ahead',true).estimatedVramBytes;
    };
    const roster=split?nanoCards(cards,devices,local):cards;
    const pricing=split?resident:resident&&{...resident,split:undefined};
    const {counts,closest}=chooseNanoLayers(roster,cut,i=>unit[i],vram,pricing,previous,reserved);
    // Keep viable whole cuts. If no such cut exists, search the allowed
    // cache ranges again with directed, disjoint expert capacity included.
    if(!counts&&fixed) throw Error('Insufficient GPU memory, eligible workers or cached layers for fixed Nano expert placement');
    candidates=[counts??closest];
  } else candidates=candidateSplits(linuxCount,first,last);
  for(const layerCounts of candidates) {
    const {sites}=gpuPlan(tokens,linuxCount,profile,layerCounts,outputCap,rows,draftMode,returnHead,natives,undefined,layers);
    const budgets=[...sites.windows.gpus,...sites.linux.gpus];
    const whole=cards.map((card,i)=>{
      const {estimatedVramBytes}=budgets[i];
      const stageMs=card.layerMs===undefined?null:card.layerMs*layerCounts[i];
      return {...card,estimatedVramBytes,spareBytes:card.budgetBytes-estimatedVramBytes,stageMs};
    });
    const paired=split&&assignNano(whole,devices,local,{layerCounts,stages:resident,previous,reserved});
    if(fixed&&!paired) throw Error('Insufficient GPU memory or incompatible fixed Nano expert placement');
    const placement=paired?.devices??whole;
    const missing=placement.reduce((n,c)=>n+Math.max(0,-c.spareBytes),0);
    if(missing>0) {
      if(missing<shortfall) {
        shortfall=missing;
        shortage=placement.flatMap((c,i)=>c.spareBytes<0?
          [(i<local?'Windows ':'Linux ')+c.id+' short by '+(-c.spareBytes)+' bytes']:[]).join(', ');
      }
      continue;
    }
    const measured=gpuStageCosts(cards,layerCounts,shared,local);
    const {expertCostMs,expertPrefillMs,expertServiceMs}=paired||residentPrices(resident,layerCounts);
    const prices={expertCostMs,...(expertPrefillMs&&{expertPrefillMs,expertServiceMs})};
    const offset=shared?0:local;
    const costs=residentPeaks(prices)?.slice(offset)??measured;
    const linuxBottleneckMs=timed?Math.max(...measured.slice(shared?local:0)):null;
    const slowest=Math.max(...costs),total=(expertCostMs?.slice(offset)??measured).reduce((a,b)=>a+b,0);
    // First minimize the slowest stage and total work. When Windows can
    // move, prefer a balanced pipeline, then the most spare memory on the
    // tightest card. Keep earlier cuts for reproducibility on exact ties.
    const score=[slowest,total];
    if(shared) score.push(Math.max(...costs)-Math.min(...costs),
      -Math.min(...placement.map(d=>d.spareBytes)));
    if(better(score,best?.score)) best={score,linuxBottleneckMs,layerCounts,devices:placement,prices,
      expertMoves:paired?.expertMoves,hipDiagnostics:paired?.hipDiagnostics};
  }
  if(!best) throw Error('Insufficient GPU memory for any cached layer split. Closest split: '+shortage);
  return bindResidentLayout({layerCounts:best.layerCounts,devices:best.devices,linuxBottleneckMs:best.linuxBottleneckMs,
    ...(resident&&best.prices),
    ...(best.expertMoves&&{expertMoves:best.expertMoves}),
    ...(best.hipDiagnostics&&{hipDiagnostics:best.hipDiagnostics}),
    policy:resident?'resident-experts':shared?(allTimed?'all-layer-ms':timed?'linux-layer-ms-windows-midpoint':'equal-stage-speed'):
      (timed?'linux-layer-ms':'equal-linux-speed'),
    ...(shared&&{windowsRange:[first,last],bottleneckMs:allTimed?Math.max(...best.devices.map(c=>c.stageMs)):null})},devices);
}

// Further GPUs of the coordinator run layers only. The first one also has the
// decoder. They need one file per layer.
// A session with several other machines lists the cards of each in chain order.
// `box` is this machine's own place in it, from 1. The coordinator has none.
export const siteLayers=config=>config.layerFiles?{localCards:coordinatorDevices(config).length,...(config.alone&&{alone:true}),
  ...(config.chain&&{boxes:config.chain.boxes.map(b=>b.length),box:config.chain.box})}:undefined;
export const remoteCards=({chain,linuxDevices})=>chain?chain.boxes.flat().length:linuxDevices.length;
function checkChain({site,layerFiles,linuxDevices,chain}) {
  checkKeys(chain,['boxes','box','hops'],'chain');
  const {boxes,box,hops}=chain;
  if(!layerFiles) throw Error('More than two machines need one file per layer (layerFiles)');
  if(!Array.isArray(boxes)||boxes.length<2||boxes.length>maxBoxes||boxes.some(b=>!Array.isArray(b)||!b.length||b.length>maxCards||new Set(b).size!==b.length))
    throw Error('Expected the distinct GPUs of 2 to '+maxBoxes+' other machines');
  if(site==='windows'?box!==undefined:!Number.isInteger(box)||boxes[box-1]?.join()!==linuxDevices.join())
    throw Error('Wrong place of this machine in the chain');
  if(hops!==undefined&&(!Array.isArray(hops)||hops.length!==boxes.length-1||hops.some(h=>!['relay','direct'].includes(h)))) throw Error('Invalid way between two machines of the chain');
}

// Only the local site's choice of worker is known before a session.
export function localNatives(config) {
  const chosen=siteChoice(config).map(isNative);
  const before=[...coordinatorDevices(config),...(config.chain?.boxes.slice(0,config.chain.box-1).flat()??[])];
  return config.site==='windows'?chosen:[...before.map(()=>false),...chosen];
}

// Vulkan ordinals are host-local. Never attach a local limit to the shared
// owner list, where both sites may have a device called Vulkan0.
export function localVramLimits({site,windowsDevice,windowsWorkers,linuxDevices,vramLimitBytes={}}) {
  checkKeys(vramLimitBytes,site==='windows'?coordinatorDevices({windowsDevice,windowsWorkers}):linuxDevices,'vramLimitBytes');
  for(const [device,bytes] of Object.entries(vramLimitBytes)) {
    if(!Number.isSafeInteger(bytes)||bytes<=0)
      throw Error('Expected a positive safe integer for vramLimitBytes.'+device);
  }
  return vramLimitBytes;
}

function dnsName(host) {
  const name=host.endsWith('.')?host.slice(0,-1):host;
  if(name.length>253) return false;
  const labels=name.split('.');
  return labels.every(label=>/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(label))&&
    !labels.every(label=>/^(?:0x[0-9a-f]+|[0-9]+)$/i.test(label));
}

function checkEndpoint(endpoint,name,{bind=false,ephemeral=false}={}) {
  checkKeys(endpoint,['host','port'],name);
  const {host,port}=endpoint;
  if(!Number.isInteger(port)||port<(ephemeral?0:1)||port>65535) throw Error('Invalid '+name+'.port');
  if(typeof host!=='string'||host.includes('%')||(!isIP(host)&&(bind||!dnsName(host))))
    throw Error('Expected '+name+'.host to be '+(bind?'a bind IP address':'an IP address or DNS hostname'));
  // Normalize IPv6 only for this check, including IPv4-mapped 0.0.0.0.
  const canonical=isIP(host)===6?new URL('http://['+host+']').hostname:host;
  if(!bind&&['[::]','[::ffff:0:0]','0.0.0.0'].includes(canonical))
    throw Error('Cannot advertise an unspecified address at '+name);
}

function checkNetwork(network) {
  if(network?.server!==undefined) {
    checkKeys(network,['server'],'network');
    checkKeys(network.server,['bind','advertise'],'network.server');
    checkEndpoint(network.server.bind,'network.server.bind',{bind:true});
    checkEndpoint(network.server.advertise,'network.server.advertise');
    return;
  }
  checkKeys(network,['windows','linux'],'network');
  checkKeys(network.linux,['bind','advertise'],'network.linux');
  checkEndpoint(network.linux.bind,'network.linux.bind',{bind:true});
  checkEndpoint(network.linux.advertise,'network.linux.advertise');
  if(network.windows!==undefined) {
    checkKeys(network.windows,['bind'],'network.windows');
    checkEndpoint(network.windows.bind,'network.windows.bind',{bind:true,ephemeral:true});
  }
}

// Prompt rows per batch for --rows. The peer's limit wins over a larger request.
export function gpuRows(value='auto',context,most=maxRows) {
  const fits=Math.min(most,largestRows(context));
  return value==='auto'?fits:Math.min(batchRows(Number(value),context),fits);
}

export function siteConfig(config,tokens=full,outputCap=stageCap,{rows,depth=legacyPipeline,draftMode='adaptive',returnHead=false}={}) {
  const context=stageContext(tokens,outputCap);
  const prefillRows=plannedRows(rows,context);
  const deep=gpuDraftSelection(draftMode).draftMode!=='fixed';
  pipelineDepth(depth);
  if(!config||!['windows','linux'].includes(config.site)) throw Error('Expected a windows or linux site');
  const {site,tls,windowsDevice,linuxDevices,network}=config;
  const windows=site==='windows';
  const paths=windows?['dir','tls','head']:['dir','tls'];
  if('linuxHost' in config||'linuxDevice' in config) throw Error('Replace linuxHost and linuxDevice with network and linuxDevices');
  checkKeys(config,['site','profile','network','windowsDevice','linuxDevices','vramLimitBytes','layerCounts','backend','experts','layerFiles','windowsWorkers','chain','alone',...paths],'GPU site');
  for(const name of paths) {
    const value=config[name];
    if(typeof value!=='string'||!value.trim()||/[\x00-\x1f]/.test(value)) throw Error('Missing or invalid '+name+' path');
  }
  if(!Array.isArray(linuxDevices)) throw Error('Expected linuxDevices array');
  if(config.layerFiles!==undefined&&typeof config.layerFiles!=='boolean') throw Error('Expected layerFiles to be true or false');
  if(config.windowsWorkers!==undefined&&(!config.layerFiles||!Array.isArray(config.windowsWorkers))) throw Error('Several coordinator GPUs require one file per layer (layerFiles)');
  if(config.chain!==undefined) checkChain(config);
  const {alone}=config;
  if(alone!==undefined&&(alone!==true||!windows||!config.layerFiles||config.chain||linuxDevices.length||network!==undefined))
    throw Error('A session on one computer needs layer files and has no other GPUs and no network');
  const layers=siteLayers(config),boxes=config.chain?.boxes??[linuxDevices];
  const layout=layers?gpuPlan(tokens,remoteCards(config),config.profile,config.layerCounts,outputCap,prefillRows,draftMode,returnHead,[],undefined,layers):undefined;
  const parts=layers?layerLayout(layout.layerCounts):gpuLayout(linuxDevices.length,config.profile,config.layerCounts);
  const coordinator=coordinatorDevices(config);
  const devices=[...coordinator,...boxes.flat()],boxOf=[coordinator,...boxes].flatMap((b,i)=>b.map(()=>i));
  for(const id of devices) {
    if(typeof id!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(id)||Number(id.slice(6))>=0xffffffff)
      throw Error('Expected an explicit Vulkan device per worker');
  }
  if(new Set(linuxDevices).size!==linuxDevices.length) throw Error('Linux workers require distinct GPUs');
  if(new Set(coordinator).size!==coordinator.length) throw Error('Coordinator workers require distinct GPUs');
  localVramLimits(config);
  siteChoice(config);
  if(!alone) checkNetwork(network);
  const layerCounts=layers?layout.layerCounts:config.layerCounts;
  const owners=parts.map(({segments,blocks},index)=>({
    index,segments,blocks,device:devices[index],...(returnHead&&{returnHead:true}),
    ...(layers&&{box:boxOf[index]}),
    ...(config.chain?.hops&&{hops:[...config.chain.hops]}),
    ...(layerCounts!==undefined?{layerCounts:[...layerCounts]}:{}),
    ...(outputCap!==stageCap&&{outputCap}),
    ...(deep&&{maxDraft:maxGpuDraft}),...(draftMode==='ahead'&&{sendAhead:true}),
    // Keep legacy hello bytes when explicitly using eight rows or falling back.
    ...(prefillRows!==defaultRows&&{rows:prefillRows}),...(depth>legacyPipeline&&{depth}),
    strictGpu:true,chain:true,compact:true,segment:true,context,promptTokens:tokens
  }));

  const box=windows?0:config.chain?.box??1,workers=owners.filter((_,i)=>boxOf[i]===box);
  const role=windows?'coordinator':'linux';
  const source=network?.windows?.bind;
  const endpoint=alone?{timeoutMs}:{
    ca:join(tls,'ca.crt'),cert:join(tls,role+'.crt'),key:join(tls,role+'.key'),timeoutMs,
    ...(network.server?(windows?{...network.server.bind,clientName:'linux.moenet.test'}:
      {...network.server.advertise,servername:'coordinator.moenet.test'}):
      windows?{...network.linux.advertise,servername:'linux.moenet.test'}:
      {...network.linux.bind,clientName:'coordinator.moenet.test'}),
    ...(windows&&source?{localAddress:source.host,localPort:source.port}:{})
  };
  return {workers,endpoint,owners,devices,...(box>1&&{box}),context,profile:gpuModel(config.profile).id};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length>6) throw Error('Usage: node tools/gpu-plan.mjs [prompt-tokens] [linux-gpu-count] ['+gpuProfiles.join('|')+'] [output-tokens]');
  const tokens=process.argv[2]===undefined?full:Number(process.argv[2]);
  const count=process.argv[3]===undefined?1:Number(process.argv[3]);
  const outputCap=process.argv[5]===undefined?stageCap:Number(process.argv[5]);
  console.log(JSON.stringify(gpuPlan(tokens,count,process.argv[4],undefined,outputCap),null,2));
}
