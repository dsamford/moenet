// Offline planning only. This module never opens sockets or loads model weights.
import {isIP} from 'node:net';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {contextSize} from '../runtime/wan/context.mjs';
import {helloBytes} from '../runtime/wan/chain-protocol.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {maxContext,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {stageCap,stages} from './native-long.mjs';

const full=maxContext-stageCap;
const prefillRows=8,checkpointRows=64;
const loopback='127.0.0.1',timeoutMs=600000;
// Pinned V4 files, including each shard's GGUF header. File sizes are
// estimates for placement. An allocator or driver may use a different amount.
const spine=1395221152,banks=[6458591168,6871085728,6458591360,5653284992];

function windowFor(tokens) {
  if(tokens!==1000000&&!stages.includes(tokens)) throw Error('Unsupported GPU prompt length');
  return contextSize(2**Math.ceil(Math.log2(tokens+stageCap)));
}

function siteBudget(windows,context) {
  const workers=windows?[0,1]:[2,3];
  const workerWeightBytes=workers.reduce((sum,i)=>sum+banks[i],0);
  const weightFileBytes=workerWeightBytes+(windows?spine+mtp.bytes:0);
  // Each side owns four attention layers. The coordinator contributes five
  // additional recurrent layers. The Windows MTP head has its own KV state.
  const kv=1280*context;
  const targetStateBytes=4*kv+(windows?18:14)*2343168;
  const headStateBytes=windows?kv:0;
  const estimatedWeightAndStateBytes=weightFileBytes+targetStateBytes+headStateBytes;
  const nominalVramBytes=32*2**30;
  return {
    gpu:windows?'NVIDIA GeForce RTX 5090':'AMD Radeon AI PRO R9700',
    coordinator:windows,mtp:windows,workers,
    routedBlocks:workers.flatMap(i=>routed.slice(7*i,7*i+7)),
    files:['manifest.json',...workers.map(i=>'segment-'+i+'.gguf'),
      ...(windows?['spine.gguf','mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf']:[])],
    nominalVramBytes,weightFileBytes,targetStateBytes,headStateBytes,
    estimatedWeightAndStateBytes,
    remainingBeforeScratchBytes:nominalVramBytes-estimatedWeightAndStateBytes,
    // An illustration, not a prediction of peak live buffers. Two worker
    // graphs per site, plus one prediction head on Windows.
    oneScoreMatrixPerGraphBytes:(windows?3:2)*context*prefillRows*16*4
  };
}

// Every raw WAN frame has a 16-byte header. The telemetry suffix grows
// by 16 bytes per worker. W1 sends two records and W3 sends four.
function wanTraffic(rows,sweeps) {
  const frameBytes=rows*segmentRowBytes+16*sweeps;
  const windowsToLinuxBytes=frameBytes+32*sweeps;
  const linuxToWindowsBytes=frameBytes+64*sweeps;
  return {rows,sweeps,windowsToLinuxBytes,linuxToWindowsBytes,totalBytes:windowsToLinuxBytes+linuxToWindowsBytes};
}

export function gpuPlan(tokens=full) {
  const context=windowFor(tokens);
  const prefillBatches=Math.ceil(tokens/prefillRows);
  // The first generated token comes from prefill. Remaining passes commit
  // at least one row and at most the entire width-three verification batch.
  const remaining=stageCap-1;
  const worstRows=Array.from({length:remaining},(_,i)=>Math.min(mtp.width+1,remaining-i)).reduce((a,b)=>a+b,0);
  return {
    kind:'moenet-gpu-plan-v1',strictGpu:true,layout:'direct-v4',codec:'raw',
    promptTokens:tokens,outputCap:stageCap,context,reservedPositions:tokens+stageCap,
    prefillRows,prefillBatches,checkpointRows,checkpoints:Math.ceil(tokens/checkpointRows),
    routedLayers:routed.length,
    sites:{windows:siteBudget(true,context),linux:siteBudget(false,context)},
    wan:{
      crossingsPerSweep:2,links:['w1 -> w2','w3 -> coordinator'],
      helloBytes:3*helloBytes,
      prefill:wanTraffic(tokens,prefillBatches),
      decodeAllAccepted:wanTraffic(remaining,Math.ceil(remaining/(mtp.width+1))),
      decodeAllRejected:wanTraffic(worstRows,remaining)
    },
    caveats:[
      'Planning estimates only. Full-window allocation, GPU operation coverage and parity require live validation.',
      'VRAM uses file bytes and logical state. Scratch, driver reservations, repacking and alignment require extra space.',
      'Score illustration assumes one dense FP32 matrix per attention graph, 16 heads and an eight-row batch.',
      'WAN counts are raw application bytes. Session hello is separate. TLS, packet overhead and retries are excluded.',
      'GPU-only model compute still uses host orchestration, staging and mutual TLS. Both sites see plaintext activations.'
    ]
  };
}

function privateAddress(host) {
  if(typeof host!=='string') return false;
  if(isIP(host)===6) return /^f[cd][0-9a-f]{2}:/i.test(host)&&!host.includes('%');
  if(isIP(host)!==4) return false;
  const [a,b]=host.split('.').map(Number);
  return a===10||(a===172&&b>=16&&b<=31)||(a===192&&b===168)||(a===100&&b>=64&&b<=127);
}

export function siteConfig(config,tokens=full) {
  const context=windowFor(tokens);
  if(!config||!['windows','linux'].includes(config.site)) throw Error('Expected a windows or linux site');
  const {site,dir,tls,linuxHost,windowsDevice,linuxDevice}=config;
  const windows=site==='windows';
  const paths=windows?['dir','tls','head']:['dir','tls'];
  const fields=new Set(['site','linuxHost','windowsDevice','linuxDevice',...paths]);
  if(Object.keys(config).some(k=>!fields.has(k))) throw Error('Unexpected GPU site option');
  for(const name of paths) {
    const value=config[name];
    if(typeof value!=='string'||!value.trim()||/[\x00-\x1f]/.test(value)) throw Error('Missing or invalid '+name+' path');
  }
  if(!privateAddress(linuxHost)) throw Error('Expected a private Linux IP or overlay address');
  const devices=[windowsDevice,windowsDevice,linuxDevice,linuxDevice];
  for(const id of devices) {
    if(typeof id!=='string'||!/^Vulkan(0|[1-9]\d*)$/.test(id)||Number(id.slice(6))>=0xffffffff)
      throw Error('Expected an explicit Vulkan device per site');
  }

  const name=role=>role+'.moenet.test';
  const credentials=role=>({
    ca:join(tls,'ca.crt'),cert:join(tls,role+'.crt'),key:join(tls,role+'.key')
  });
  const endpoint=i=>({host:i===2?linuxHost:loopback,port:18440+i,servername:name('w'+i)});
  const coordinator={...credentials('coordinator'),timeoutMs};
  const peers=[{...endpoint(0),...coordinator},{host:loopback},{host:linuxHost},
    {host:linuxHost,returnPort:18444,servername:name('w3'),...coordinator}];
  const workers=(windows?[0,1]:[2,3]).map(index=>{
    const {host,port}=endpoint(index);
    return {dir,index,host,port,device:devices[index],threads:2,codec:'raw',strictGpu:true,context,timeoutMs,
      ...credentials('w'+index),clientName:name(index===0?'coordinator':'w'+(index-1)),
      ...(index===3?{returnHost:linuxHost,returnPort:18444,returnClientName:name('coordinator')}:
        {next:endpoint(index+1)})};
  });
  return {workers,peers,devices,context};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  if(process.argv.length>3) throw Error('Usage: node tools/gpu-plan.mjs [prompt-tokens]');
  console.log(JSON.stringify(gpuPlan(process.argv[2]===undefined?full:Number(process.argv[2])),null,2));
}
