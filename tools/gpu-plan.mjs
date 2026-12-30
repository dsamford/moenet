// Offline planning only. This module never opens sockets or loads model weights.
import {isIP} from 'node:net';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {fitsGpuFileLimit,gpuLayout,gpuModel,gpuProfiles,nativeExperts,windowsRange} from '../runtime/wan/gpu-model.mjs';
import {batchRows,defaultRows,largestRows,maxRows,maxGpuDraft} from '../runtime/wan/context.mjs';
import {legacyPipeline,pipelineDepth} from '../runtime/wan/lanes.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {decoderChoice} from '../runtime/wan/gpu-experiment.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {isNative,siteChoice} from '../runtime/wan/gpu-native.mjs';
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

function layerWeights(model) {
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

function gpuBudget(index,{segments,blocks},context,model,weights,prefillRows,maxDraft,returnHead,native,ahead=false) {
  const windows=index===0;
  const first=routed.indexOf(blocks[0]),end=first+blocks.length;
  // Reserve the extra file, recurrent states and context scratch on the
  // final worker. Keep the Windows estimate conservative (full spine).
  const tail=returnHead&&end===routed.length;
  const weightFileBytes=(tail?model.tail.bytes:0)+weights.slice(first,end).reduce((a,b)=>a+b,0)+(windows?model.files[0][0]+model.head.bytes:0);
  // Count the selected physical layers, including dense recurrent blocks.
  // Five more recurrent blocks live on the spine and the head has its own KV.
  const kv=1280*context;
  const attn=blocks.filter(b=>attention.has(b)).length;
  const spine=windows?(returnHead?3:5):0;
  const recurrence=(routed[end]??38)-blocks[0]-attn+(tail?2:0);
  // Nano rs_replay retains one recurrent state plus pending conv/GDN rows.
  // Each additional rollback position costs 141,888 bytes per recurrent layer.
  // Sending ahead, llama.cpp also keeps this state for three earlier batches.
  // A native worker's own window spans batches and needs nothing more.
  const recurrentBytes=(2343168+(maxDraft-3)*141888)*(ahead?4:1);
  // A native worker keeps a snapshot of the update state after each row that
  // can be rolled back, and the convolution inputs of a batch.
  const segmentRecurrentBytes=native?786432*(maxDraft+2)+67584*(maxDraft+prefillRows+4):recurrentBytes;
  const targetStateBytes=attn*kv+recurrence*segmentRecurrentBytes+spine*recurrentBytes;
  const headStateBytes=windows?kv:0;
  const estimatedWeightAndStateBytes=weightFileBytes+targetStateBytes+headStateBytes;
  // Each attention graph can reserve score scratch even when its worker
  // executes multiple contexts sequentially on a shared device.
  const oneScoreMatrixPerGraphBytes=(segments.length+Number(windows)+Number(tail))*context*prefillRows*16*4;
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

function siteBudget(windows,gpus,head) {
  const segments=[...new Set(gpus.flatMap(g=>g.segments))];
  const sum=key=>gpus.reduce((n,g)=>n+g[key],0);
  return {
    gpu:windows?'NVIDIA GeForce RTX 5090':'AMD Radeon AI PRO R9700',
    coordinator:windows,mtp:windows,workers:gpus.map(g=>g.index),gpus,
    routedBlocks:gpus.flatMap(g=>g.routedBlocks),
    files:['manifest.json',...segments.map(i=>'segment-'+i+'.gguf'),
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
function plannedRows(rows,context) {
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

export function gpuPlan(tokens=full,linuxCount=1,profile='iq2',counts,outputCap=stageCap,rows,requested,returnHead=false,native=[],policy) {
  if(typeof returnHead!=='boolean'||(returnHead&&!nativeExperts(profile))) throw Error('Head return requires MXFP4');
  const model=gpuModel(profile);
  const context=stageContext(tokens,outputCap),prefillRows=plannedRows(rows,context);
  const {draftMode,policy:draftPolicy,proposalLimit}=gpuDraftSelection(requested,{policy});
  const maxDraft=draftMode==='fixed'?mtp.width:maxGpuDraft;
  const weights=layerWeights(model);
  const gpus=gpuLayout(linuxCount,profile,counts).map((part,i)=>gpuBudget(i,part,context,model,weights,prefillRows,maxDraft,returnHead,native[i],draftMode==='ahead'));
  const prefillBatches=Math.ceil(tokens/prefillRows);
  // Budget VRAM for the rollback window, but WAN traffic for the selected policy.
  const remaining=outputCap-1;
  const tile=Math.min(proposalLimit+1,remaining);
  const worstRows=tile*(remaining-tile)+tile*(tile+1)/2;
  return {
    kind:'moenet-gpu-plan-v2',profile,modelSha256:model.sha256,strictGpu:true,layout:'direct-v4',codec:'raw',
    promptTokens:tokens,outputCap,context,reservedPositions:tokens+outputCap,
    prefillRows,prefillBatches,draftMode,maxDraft,...(draftPolicy&&{draftPolicy}),proposalLimit,checkpointRows,checkpoints:Math.ceil(tokens/checkpointRows),
    routedLayers:routed.length,layerCounts:gpus.map(g=>g.routedBlocks.length),
    sites:{windows:siteBudget(true,gpus.slice(0,1),model.head),linux:siteBudget(false,gpus.slice(1))},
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
export function gpuStageCosts(cards,counts,shared) {
  const linux=cards.slice(1);
  const timed=linux.every(c=>c.layerMs!==undefined);
  const costs=linux.map((c,i)=>counts[i+1]*(timed?c.layerMs:1));
  if(shared) {
    // When only Linux has timings, estimate Windows at their midpoint.
    // The estimate is used for ranking only.
    const windowsMs=timed?(cards[0].layerMs??linux.reduce((sum,c)=>sum+c.layerMs,0)/linux.length):1;
    costs.unshift(windowsMs*counts[0]);
  }
  return costs;
}

// A single WAN request and response carries the same residual for every
// cut. Search the overlap of the two caches only after both peers opt in.
export function chooseGpuLayout({tokens=full,profile='iq2',devices,outputCap=stageCap,rows,draftMode,returnHead=false,flexible=false,fullCache=false}) {
  if(!Array.isArray(devices)||![2,3].includes(devices.length))
    throw Error('Expected one Windows GPU followed by one or two Linux GPUs');
  const linuxCount=devices.length-1;
  if(typeof flexible!=='boolean'||typeof fullCache!=='boolean') throw Error('Invalid flexible GPU placement mode');
  const [first,last]=windowsRange(linuxCount,profile,flexible,fullCache);
  const shared=first!==last;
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
  if(linuxCount===2&&cards[1].id===cards[2].id) throw Error('Linux workers require distinct GPUs');
  const timed=cards.slice(1).every(c=>c.layerMs!==undefined);
  const allTimed=timed&&cards[0].layerMs!==undefined;
  let best,shortfall=Infinity,shortage;
  for(const layerCounts of candidateSplits(linuxCount,first,last)) {
    const {sites}=gpuPlan(tokens,linuxCount,profile,layerCounts,outputCap,rows,draftMode,returnHead,cards.map(c=>runtimeReserve(c.worker)));
    const budgets=[...sites.windows.gpus,...sites.linux.gpus];
    const placement=cards.map((card,i)=>{
      const {estimatedVramBytes}=budgets[i];
      const stageMs=card.layerMs===undefined?null:card.layerMs*layerCounts[i];
      return {...card,estimatedVramBytes,spareBytes:card.budgetBytes-estimatedVramBytes,stageMs};
    });
    const missing=placement.reduce((n,c)=>n+Math.max(0,-c.spareBytes),0);
    if(missing>0) {
      if(missing<shortfall) {
        shortfall=missing;
        shortage=placement.flatMap((c,i)=>c.spareBytes<0?
          [(i===0?'Windows ':'Linux ')+c.id+' short by '+(-c.spareBytes)+' bytes']:[]).join(', ');
      }
      continue;
    }
    const costs=gpuStageCosts(cards,layerCounts,shared);
    const linuxBottleneckMs=timed?Math.max(...costs.slice(shared?1:0)):null;
    const slowest=Math.max(...costs),total=costs.reduce((a,b)=>a+b,0);
    // First minimize the slowest stage and total work. When Windows can
    // move, prefer a balanced pipeline, then the most spare memory on the
    // tightest card. Keep earlier cuts for reproducibility on exact ties.
    const score=[slowest,total];
    if(shared) score.push(Math.max(...costs)-Math.min(...costs),
      -Math.min(...placement.map(d=>d.spareBytes)));
    if(better(score,best?.score)) best={score,linuxBottleneckMs,layerCounts,devices:placement};
  }
  if(!best) throw Error('Insufficient GPU memory for any cached layer split. Closest split: '+shortage);
  return {layerCounts:best.layerCounts,devices:best.devices,linuxBottleneckMs:best.linuxBottleneckMs,
    policy:shared?(allTimed?'all-layer-ms':timed?'linux-layer-ms-windows-midpoint':'equal-stage-speed'):
      (timed?'linux-layer-ms':'equal-linux-speed'),
    ...(shared&&{windowsRange:[first,last],bottleneckMs:allTimed?best.score[0]:null})};
}

// Only the local site's choice of worker is known before a session.
export function localNatives(config) {
  const chosen=siteChoice(config).map(isNative);
  return config.site==='windows'?chosen:[false,...chosen];
}

// Vulkan ordinals are host-local. Never attach a local limit to the shared
// owner list, where both sites may have a device called Vulkan0.
export function localVramLimits({site,windowsDevice,linuxDevices,vramLimitBytes={}}) {
  checkKeys(vramLimitBytes,site==='windows'?[windowsDevice]:linuxDevices,'vramLimitBytes');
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
  checkKeys(config,['site','profile','network','windowsDevice','linuxDevices','vramLimitBytes','layerCounts','backend','experts',...paths],'GPU site');
  for(const name of paths) {
    const value=config[name];
    if(typeof value!=='string'||!value.trim()||/[\x00-\x1f]/.test(value)) throw Error('Missing or invalid '+name+' path');
  }
  if(!Array.isArray(linuxDevices)) throw Error('Expected linuxDevices array');
  const layout=gpuLayout(linuxDevices.length,config.profile,config.layerCounts);
  const devices=[windowsDevice,...linuxDevices];
  for(const id of devices) {
    if(typeof id!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(id)||Number(id.slice(6))>=0xffffffff)
      throw Error('Expected an explicit Vulkan device per worker');
  }
  if(new Set(linuxDevices).size!==linuxDevices.length) throw Error('Linux workers require distinct GPUs');
  localVramLimits(config);
  siteChoice(config);
  checkNetwork(network);
  const owners=layout.map(({segments,blocks},index)=>({
    index,segments,blocks,device:devices[index],...(returnHead&&{returnHead:true}),
    ...(config.layerCounts!==undefined?{layerCounts:[...config.layerCounts]}:{}),
    ...(outputCap!==stageCap&&{outputCap}),
    ...(deep&&{maxDraft:maxGpuDraft}),...(draftMode==='ahead'&&{sendAhead:true}),
    // Keep legacy hello bytes when explicitly using eight rows or falling back.
    ...(prefillRows!==defaultRows&&{rows:prefillRows}),...(depth>legacyPipeline&&{depth}),
    strictGpu:true,chain:true,compact:true,segment:true,context,promptTokens:tokens
  }));

  const workers=windows?[owners[0]]:owners.slice(1);
  const role=windows?'coordinator':'linux';
  const source=network.windows?.bind;
  const endpoint={
    ca:join(tls,'ca.crt'),cert:join(tls,role+'.crt'),key:join(tls,role+'.key'),timeoutMs,
    ...(network.server?(windows?{...network.server.bind,clientName:'linux.moenet.test'}:
      {...network.server.advertise,servername:'coordinator.moenet.test'}):
      windows?{...network.linux.advertise,servername:'linux.moenet.test'}:
      {...network.linux.bind,clientName:'coordinator.moenet.test'}),
    ...(windows&&source?{localAddress:source.host,localPort:source.port}:{})
  };
  return {workers,endpoint,owners,devices,context,profile:gpuModel(config.profile).id};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length>6) throw Error('Usage: node tools/gpu-plan.mjs [prompt-tokens] [linux-gpu-count] ['+gpuProfiles.join('|')+'] [output-tokens]');
  const tokens=process.argv[2]===undefined?full:Number(process.argv[2]);
  const count=process.argv[3]===undefined?1:Number(process.argv[3]);
  const outputCap=process.argv[5]===undefined?stageCap:Number(process.argv[5]);
  console.log(JSON.stringify(gpuPlan(tokens,count,process.argv[4],undefined,outputCap),null,2));
}
