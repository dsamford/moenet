// Offline planning only. This module never opens sockets or loads model weights.
import {isIP} from 'node:net';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {contextSize} from '../runtime/wan/context.mjs';
import {gpuGroups,gpuModel} from '../runtime/wan/gpu-model.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {maxContext,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {stageCap,stages} from './native-long.mjs';

const full=maxContext-stageCap;
const prefillRows=8,checkpointRows=64,timeoutMs=600000;
function windowFor(tokens) {
  if(tokens!==1000000&&!stages.includes(tokens)) throw Error('Unsupported GPU prompt length');
  return contextSize(2**Math.ceil(Math.log2(tokens+stageCap)));
}

// Each array represents one physical worker, with one context per V4 shard.
// The Windows GPU also runs the coordinator and prediction head.
const blocksFor=segments=>segments.flatMap(i=>routed.slice(7*i,7*i+7));

function gpuBudget(index,segments,context,model) {
  const [spine,...banks]=model.files.map(([bytes])=>bytes);
  const windows=index===0;
  const weightFileBytes=segments.reduce((sum,i)=>sum+banks[i],0)+(windows?spine+mtp.bytes:0);
  // V4 has two attention layers per shard, 7/6/7/7 recurrent layers,
  // five more on the spine and a separate attention cache on the head.
  const kv=1280*context;
  const recurrence=segments.reduce((n,i)=>n+[7,6,7,7][i],windows?5:0);
  const targetStateBytes=segments.length*2*kv+recurrence*2343168;
  const headStateBytes=windows?kv:0;
  const estimatedWeightAndStateBytes=weightFileBytes+targetStateBytes+headStateBytes;
  // Each attention graph can reserve score scratch even when its worker
  // executes multiple contexts sequentially on a shared device.
  const oneScoreMatrixPerGraphBytes=(segments.length+Number(windows))*context*prefillRows*16*4;
  const nominalVramBytes=32*2**30;
  return {
    index,segments,routedBlocks:blocksFor(segments),
    nominalVramBytes,weightFileBytes,targetStateBytes,headStateBytes,estimatedWeightAndStateBytes,
    remainingBeforeScratchBytes:nominalVramBytes-estimatedWeightAndStateBytes,
    oneScoreMatrixPerGraphBytes,estimatedVramBytes:estimatedWeightAndStateBytes+oneScoreMatrixPerGraphBytes
  };
}

function siteBudget(windows,gpus) {
  const segments=gpus.flatMap(g=>g.segments);
  const sum=key=>gpus.reduce((n,g)=>n+g[key],0);
  return {
    gpu:windows?'NVIDIA GeForce RTX 5090':'AMD Radeon AI PRO R9700',
    coordinator:windows,mtp:windows,workers:gpus.map(g=>g.index),gpus,
    routedBlocks:blocksFor(segments),
    files:['manifest.json',...segments.map(i=>'segment-'+i+'.gguf'),
      ...(windows?['spine.gguf','mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf']:[])],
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
function wanTraffic(rows,sweeps) {
  const frameBytes=rows*segmentRowBytes+16*sweeps;
  return {rows,sweeps,windowsToLinuxBytes:frameBytes,linuxToWindowsBytes:frameBytes,totalBytes:2*frameBytes};
}

export function gpuPlan(tokens=full,linuxCount=1,profile='iq2') {
  const model=gpuModel(profile);
  const context=windowFor(tokens);
  const gpus=gpuGroups(linuxCount,profile).map((segments,i)=>gpuBudget(i,segments,context,model));
  const prefillBatches=Math.ceil(tokens/prefillRows);
  // Prefill generates token one. Each subsequent sweep commits one to four.
  const remaining=stageCap-1;
  const worstRows=Array.from({length:remaining},(_,i)=>Math.min(mtp.width+1,remaining-i)).reduce((a,b)=>a+b,0);
  return {
    kind:'moenet-gpu-plan-v2',profile,modelSha256:model.sha256,strictGpu:true,layout:'direct-v4',codec:'raw',
    promptTokens:tokens,outputCap:stageCap,context,reservedPositions:tokens+stageCap,
    prefillRows,prefillBatches,checkpointRows,checkpoints:Math.ceil(tokens/checkpointRows),
    routedLayers:routed.length,
    sites:{windows:siteBudget(true,gpus.slice(0,1)),linux:siteBudget(false,gpus.slice(1))},
    wan:{
      crossingsPerSweep:2,links:['Windows -> Linux','Linux -> Windows'],
      helloBytes:2*helloBytes,
      prefill:wanTraffic(tokens,prefillBatches),
      decodeAllAccepted:wanTraffic(remaining,Math.ceil(remaining/(mtp.width+1))),
      decodeAllRejected:wanTraffic(worstRows,remaining)
    },
    caveats:[
      'Planning estimates only. Full-window allocation, GPU operation coverage and parity require live validation.',
      'Check free memory separately on each GPU. Scratch, driver reservations, repacking and alignment require extra space.',
      'Score illustration assumes one dense FP32 matrix per attention graph, 16 heads and an eight-row batch.',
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

export function siteConfig(config,tokens=full) {
  const context=windowFor(tokens);
  if(!config||!['windows','linux'].includes(config.site)) throw Error('Expected a windows or linux site');
  const {site,tls,windowsDevice,linuxDevices,network}=config;
  const windows=site==='windows';
  const paths=windows?['dir','tls','head']:['dir','tls'];
  if('linuxHost' in config||'linuxDevice' in config) throw Error('Replace linuxHost and linuxDevice with network and linuxDevices');
  checkKeys(config,['site','profile','network','windowsDevice','linuxDevices','vramLimitBytes',...paths],'GPU site');
  for(const name of paths) {
    const value=config[name];
    if(typeof value!=='string'||!value.trim()||/[\x00-\x1f]/.test(value)) throw Error('Missing or invalid '+name+' path');
  }
  if(!Array.isArray(linuxDevices)) throw Error('Expected linuxDevices array');
  const layout=gpuGroups(linuxDevices.length,config.profile);
  const devices=[windowsDevice,...linuxDevices];
  for(const id of devices) {
    if(typeof id!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(id)||Number(id.slice(6))>=0xffffffff)
      throw Error('Expected an explicit Vulkan device per worker');
  }
  if(new Set(linuxDevices).size!==linuxDevices.length) throw Error('Linux workers require distinct GPUs');
  localVramLimits(config);
  checkNetwork(network);
  const owners=layout.map((segments,index)=>({
    index,segments,blocks:blocksFor(segments),device:devices[index],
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
  if(process.argv.length>5) throw Error('Usage: node tools/gpu-plan.mjs [prompt-tokens] [linux-gpu-count] [iq2|mxfp4]');
  const tokens=process.argv[2]===undefined?full:Number(process.argv[2]);
  const count=process.argv[3]===undefined?1:Number(process.argv[3]);
  console.log(JSON.stringify(gpuPlan(tokens,count,process.argv[4]),null,2));
}
