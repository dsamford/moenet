// Offline Flash admission planning. Native dispatch stays gated on an
// independently validated ABI, weights, device kernels and peer capability.
import {chooseLayers,gpuStageCosts} from '../../tools/gpu-plan.mjs';
import {chooseAfterUnload} from '../../tools/gpu-benchmark.mjs';
import {rankGpuSubsets} from './elastic-placement.mjs';
import {maxCards} from './layer-files.mjs';
import {runtimeReserve} from './gpu-cards.mjs';
import {flashId,flashFiles,flashGeometry as g,flashRouted,flashSparse,flashBlocks,
  flashLayerBytes,flashSpineBytes,flashTailBytes} from './flash-model.mjs';

const n=flashRouted.length,GiB=2**30;
const sum=a=>a.reduce((s,v)=>s+v,0);
const sparse=new Set(flashSparse);
const groups=flashRouted.map((_,i)=>flashBlocks(i));

// Explicit assumptions, not a measured peak. A full-attention layer retains
// FP16 K,V and the index key. GDP has rolling convolution history and an
// FP32 matrix state per rollback snapshot. Do not discount unused experts.
function costs({context,rollback,mtp,returnHead,scratchBytes},cards) {
  const kvBytes=context*(2*g.kvHeads*g.headDim+g.indexDim)*2;
  const matrix=g.gdpHeads*g.gdpKey*g.gdpValue;
  const recurrentBytes=4*(rollback+1)*(matrix+(g.convKernel-1)*g.convWidth);
  const attn=groups.map(b=>b.filter(k=>sparse.has(k)).length);
  const recurrent=groups.map((b,i)=>b.length-attn[i]);
  const prefix=values=>values.reduce((a,v)=>{a.push(a.at(-1)+v);return a;},[0]);
  const weights=prefix(flashLayerBytes),attention=prefix(attn),states=prefix(recurrent);
  const reserves=cards.map(d=>runtimeReserve(d.worker)||768*2**20);
  // The subset search repeatedly prices the same intervals. Avoid materializing
  // block lists and detailed breakdowns inside the layer solver's inner loop.
  return (i,start,count,details=false)=>{
    const end=start+count,coordinator=i===0,tail=returnHead?end===n:coordinator;
    const attentionLayers=attention[end]-attention[start]+(coordinator&&mtp?1:0);
    const recurrentLayers=states[end]-states[start]+(coordinator?3:0)+(tail?2:0);
    const weightBytes=weights[end]-weights[start]+
      (coordinator?flashSpineBytes+(mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0):0)+(tail?flashTailBytes:0);
    const stateBytes=attentionLayers*kvBytes+recurrentLayers*recurrentBytes;
    const runtimeBytes=reserves[i],estimatedVramBytes=weightBytes+stateBytes+runtimeBytes+scratchBytes;
    if(!details) return estimatedVramBytes;
    return {firstLayer:start+1,lastLayer:end,blocks:groups.slice(start,end).flat(),tail,coordinator,weightBytes,stateBytes,
      attentionLayers,recurrentLayers,scratchBytes,runtimeBytes,estimatedVramBytes};
  };
}

function assign(options,fixed) {
  const cards=options.devices.map(d=>({...d,budgetBytes:Math.min(d.freeBytes,d.vramLimitBytes??Infinity)}));
  const rates=gpuStageCosts(cards,cards.map(()=>1),true);
  const requirements=costs(options,cards);
  const range=[1,n-cards.length+1];
  const result=fixed?{counts:fixed}:chooseLayers(cards,1,i=>rates[i],
    requirements,range,n);
  const layerCounts=result.counts??result.closest;
  let cursor=0;
  const devices=cards.map((d,i)=>{
    const k=layerCounts[i],budget=requirements(i,cursor,k,true);
    cursor+=k;
    return {...d,...budget,spareBytes:d.budgetBytes-budget.estimatedVramBytes,
      stageMs:d.layerMs===undefined?null:d.layerMs*k};
  });
  const shortage=sum(devices.map(d=>Math.max(0,-d.spareBytes)));
  if(shortage) {
    const error=Error('Insufficient GPU memory for Flash. Closest split for this roster needs '+shortage+' additional bytes.');
    error.closest={layerCounts,devices,shortageBytes:shortage};
    throw error;
  }
  const timed=devices.every(d=>d.stageMs!==null);
  return {devices,layerCounts,windowsRange:range,policy:timed?'all-layer-ms':'equal-stage-speed',
    bottleneckMs:timed?Math.max(...devices.map(d=>d.stageMs)):null,
    linuxBottleneckMs:timed?Math.max(...devices.slice(1).map(d=>d.stageMs)):null};
}

function reprice(plan,options) {
  const prior=options.previous.layerCounts;
  if(!Array.isArray(prior)||prior.length!==plan.devices.length||
     prior.some(c=>!Number.isSafeInteger(c)||c<1)||sum(prior)!==n) return;
  try {return assign({...options,devices:plan.devices},prior);}
  catch(e) {if(!e.closest) throw e;}
}

// Sizing diagnostic only. Each state is a subset of Linux cards and a
// prefix of whole layers. Keep the least free memory a single new card
// would need to serve that prefix. A suffix costs the same regardless of
// how the prefix was reached. Preserve Windows first and the Linux card
// limit. The witness may require a different Linux order on enrollment.
// This never silently reorders a live route or admits a new device.
function extraCard(options) {
  const added=options.devices.length,cards=[...options.devices,{}];
  const size=costs(options,cards),extraBit=1<<(added-1);
  if(added>maxCards) return;
  const states=Array.from({length:1<<added},()=>new Map());
  const budget=cards.map(d=>Math.min(d.freeBytes,d.vramLimitBytes??Infinity));
  for(let end=1;end<n;end++) {
    if(size(0,0,end)>budget[0]) break;
    states[0].set(end,{freeBytes:0,deviceIndex:0,count:end});
  }
  let best;
  for(const [mask,row] of states.entries()) for(const [start,prior] of row) {
    for(let i=1;i<=added;i++) {
      const bit=1<<(i-1);
      if(mask&bit) continue;
      const next=states[mask|bit];
      for(let end=start+1;end<=n;end++) {
        const count=end-start,bytes=size(i,start,count);
        if(i!==added&&bytes>budget[i]) break;
        const freeBytes=i===added?bytes:prior.freeBytes;
        if(freeBytes>=(best?.freeBytes??Infinity)||freeBytes>=(next.get(end)?.freeBytes??Infinity)) continue;
        const step={freeBytes,deviceIndex:i,count,prior};
        if(end<n) next.set(end,step);
        else if((mask|bit)&extraBit) best=step;
      }
    }
  }
  if(!best) return;
  const deviceIndices=[],layerCounts=[];
  for(let step=best;step;step=step.prior) {
    deviceIndices.unshift(step.deviceIndex);
    layerCounts.unshift(step.count);
  }
  return {freeBytes:best.freeBytes,runtimeBytes:768*2**20,addedIndex:added,deviceIndices,layerCounts};
}

// The GPU limit applies to each host. Identical Vulkan ordinals across
// hosts are normal. Keep each host contiguous and in the supplied route
// order so that internal device cuts do not add WAN crossings.
const maxRemotePlan=12; // bound the offline 2^N subset search
function fromSites(sites) {
  if(!Array.isArray(sites)||sites.length<2||sites.length>maxRemotePlan+1)
    throw Error('Expected a coordinator followed by worker sites');
  const seen=new Set();
  return sites.flatMap(({id,devices},i)=>{
    if(typeof id!=='string'||!id.trim()||id.includes('/')||seen.has(id)) throw Error('Missing or duplicate site identity');
    seen.add(id);
    if(!Array.isArray(devices)||devices.length<1||devices.length>(i?maxCards:1))
      throw Error('Expected one coordinator GPU and up to '+maxCards+' GPUs per worker site');
    return devices.map(d=>{
      if(typeof d?.id!=='string'||!d.id.trim()||d.id.includes('/')) throw Error('Missing or invalid site GPU identity');
      return {...d,site:id,deviceId:d.id,id:id+'/'+d.id};
    });
  });
}

function siteRanges(devices) {
  const ranges=[];
  for(const {site,firstLayer,lastLayer,estimatedVramBytes,spareBytes} of devices) {
    if(site!==ranges.at(-1)?.site) ranges.push({site,firstLayer,gpus:0,estimatedVramBytes:0,shortageBytes:0});
    const range=ranges.at(-1);
    range.lastLayer=lastLayer;
    range.gpus++;
    range.estimatedVramBytes+=estimatedVramBytes;
    range.shortageBytes+=Math.max(0,-spareBytes);
  }
  return ranges;
}

// Estimate a future same-host escape hatch for a *single* crowded stage.
// Only the two MXFP4 projection tensors per routed expert can move. Keep
// router, shared expert, KV, snapshots and residuals on the original GPU.
// This is a byte estimate before IPC buffers, never an admissible split.
function expertMove(devices) {
  const overloaded=devices.filter(d=>d.spareBytes<0);
  if(overloaded.length!==1) return;
  const source=overloaded[0],margin=512*2**20;
  const bytesPerExpert=2*g.latent*g.expertWidth*17/32;
  const experts=Math.ceil((margin-source.spareBytes)/(32*bytesPerExpert))*32;
  if(experts>=g.experts) return;
  const bytes=experts*bytesPerExpert;
  const target=devices.find(d=>d.site===source.site&&d.spareBytes>=bytes+margin&&
    source.worker?.backend&&source.worker.backend===d.worker?.backend&&source.worker.arch===d.worker.arch);
  if(!target) return;
  return {executionEnabled:false,from:source.id,to:target.id,layer:source.lastLayer,
    experts,bytes,sourceSpareBytes:source.spareBytes+bytes,targetSpareBytes:target.spareBytes-bytes};
}

// Input uses the registered probe shape. Give a new snapshot on every
// membership or memory change. The plan cannot authorize loading a model.
export function planFlash({devices,sites,context=32768,rollback=7,mtp=true,returnHead=true,scratchBytes=GiB,previous}={}) {
  if(!Number.isSafeInteger(context)||context<1||context>g.context||
    !Number.isSafeInteger(rollback)||rollback<0||rollback>7||
    !Number.isSafeInteger(scratchBytes)||scratchBytes<0||scratchBytes>1024*GiB||
    typeof mtp!=='boolean'||typeof returnHead!=='boolean') throw Error('Invalid Flash budget settings');
  const multi=sites!==undefined;
  if(multi&&devices!==undefined) throw Error('Supply devices or sites, not both');
  if(multi) devices=fromSites(sites);
  const limit=multi?maxRemotePlan:maxCards;
  if(!Array.isArray(devices)||devices.length<2||devices.length>limit+1)
    throw Error('Expected one coordinator and 1 to '+limit+' remote GPUs');
  const ids=new Set();
  for(const [i,d] of devices.entries()) {
    if(typeof d?.id!=='string'||!d.id.trim()||ids.has(d.id)) throw Error('Missing or duplicate GPU identity');
    if(i) ids.add(d.id); // Vulkan ordinals are local to each host.
    if(!Number.isSafeInteger(d.freeBytes)||d.freeBytes<0||
       (d.totalBytes!==undefined&&(!Number.isSafeInteger(d.totalBytes)||d.totalBytes<d.freeBytes))||
       (d.vramLimitBytes!==undefined&&(!Number.isSafeInteger(d.vramLimitBytes)||d.vramLimitBytes<1))||
       (d.layerMs!==undefined&&(!Number.isFinite(d.layerMs)||d.layerMs<=0||d.layerMs>600000)))
      throw Error('Invalid Flash GPU probe for '+d.id);
  }
  const options={devices,context,rollback,mtp,returnHead,scratchBytes,
    previous:previous?.model===flashId&&previous?.fits===true&&Array.isArray(previous.devices)&&
      previous.devices.every(d=>typeof d?.id==='string')?previous:undefined};
  const base={model:flashId,executionEnabled:false,context,rollback,mtp,returnHead,scratchBytes,
    weightBytes:flashSpineBytes+sum(flashLayerBytes)+flashTailBytes+(mtp?flashFiles[3].bytes-flashFiles[3].headerBytes:0),
    availableBytes:sum(devices.map(d=>Math.min(d.freeBytes,d.vramLimitBytes??Infinity)))};
  let closest;
  try {
    const plan=rankGpuSubsets(options,n,o=>{
      try {return chooseAfterUnload(o,assign);}
      catch(e) {
        if(e.closest&&(!closest||e.closest.shortageBytes<closest.shortageBytes)) closest=e.closest;
        throw e;
      }
    },reprice,limit);
    return {...base,fits:true,...plan,...(multi&&{siteRanges:siteRanges(plan.devices)})};
  } catch(e) {
    if(!e.closest||!closest) throw e;
    if(multi) {
      closest.siteRanges=siteRanges(closest.devices);
      closest.expertMove=expertMove(closest.devices);
    }
    return {...base,fits:false,closest,...(!multi&&{extraCard:extraCard(options)})};
  }
}
