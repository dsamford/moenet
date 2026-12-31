// A llama.cpp card (Vulkan worker or decoder) has no generated self-test. Instead
// one real routed block runs on the card and in the CPU reference with the same
// made-up inputs. This finds a driver that computes garbage. It is no proof that
// every operation is right, and the limit leaves room for the rounding of a GPU.
import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {join} from 'node:path';
import {gpuBin} from './gpu-bin.mjs';
import {cardEnvironment,closeSegment,nativeEnvironment} from './gpu-env.mjs';
import {gpuModel,nativeExperts} from './gpu-model.mjs';
import {fileHashes,libraryName,nativeVariables,nativeWorker} from './gpu-native.mjs';
import {layerIndex} from './layer-files.mjs';
import {replySize,routed,segmentRowBytes} from './network.mjs';
import {reader} from './transport.mjs';

// The card's program, the reference and the worker that runs it. Undefined where a
// file is missing. On Windows the engine is in libraries of its own.
export async function blockFiles({platform=process.platform,...where}={}) {
  const names={segment:segmentName(platform),worker:nativeWorker(platform),reference:libraryName('cpu',platform),
    ...(platform==='win32'&&{vulkan:'ggml-vulkan.dll',engine:'llama.dll',ggml:'ggml.dll',base:'ggml-base.dll'})};
  const bin=where.bin??gpuBin(platform);
  if(Object.values(names).some(name=>!existsSync(join(bin,name)))) return undefined;
  return fileHashes(names,where);
}

const segmentName=platform=>'moenet-segment'+(platform==='win32'?'.exe':'');
// The worst of ten blocks was 1.2% on an RTX 4090 and on an R9700.
export const blockLimit=0.05;
// Position and rows. The third step takes back two positions, as a rejected draft does.
export const blockSteps=[[0,8],[8,4],[10,3],[13,1]];

// Pick an assigned file from the pinned layout. Other files in the directory
// can belong to an earlier deployment and may never have been checked.
export function testBlock(dir,profile,{part,layered}) {
  if(!nativeExperts(profile)) return undefined;
  const bank=layered?layerIndex(profile).layers[part]:gpuModel(profile).files[part+1];
  if(!Number.isInteger(part)||part<0||!bank) throw Error('Invalid block-test assignment');
  const {file,block,bytes,sha256}=layered?{...bank,block:bank.blocks[0]}:
    {file:'segment-'+part+'.gguf',block:routed[part*7],bytes:bank[0],sha256:bank[1]};
  return {file:join(dir,file),block,layered,bytes,sha256};
}

// Normal numbers from a fixed seed, the same on every machine.
export function blockInput(rows,seed) {
  let s=seed>>>0;
  const next=()=>{
    s=s+0x6d2b79f5>>>0;
    let t=Math.imul(s^s>>>15,1|s);
    t=t+Math.imul(t^t>>>7,61|t)^t;
    return ((t^t>>>14)>>>0)/4294967296;
  };
  return Float32Array.from({length:rows*segmentRowBytes/4},()=>Math.sqrt(-2*Math.log(1-next()))*Math.cos(2*Math.PI*next()));
}

function frame(seq,block,pos,rows,data) {
  const head=Buffer.alloc(16);
  head.writeUInt32LE(0x3147534d);
  head.writeUInt32LE(seq,4);
  head.writeUInt32LE(block,8);
  head.writeUInt32LE((pos<<16|rows)>>>0,12);
  return Buffer.concat([head,Buffer.from(data.buffer)]);
}

// Runs the steps in one worker process and returns its outputs.
export async function runBlock({exe,args,env,block,limitMs,start=spawn}) {
  const child=start(exe,args,{env,stdio:'pipe',windowsHide:true});
  const exited=new Promise(resolve=>{child.once('close',resolve);child.once('error',resolve);});
  let diag='',timer;
  child.stderr.on('data',b=>{diag=(diag+b).slice(-1000);});
  child.stdin.on('error',()=>{});
  const failed=new Promise((_,reject)=>{
    child.on('error',reject);
    child.once('close',code=>reject(Error('exit '+code+'. '+diag.trim().split(/\r?\n/).slice(-2).join(' '))));
    timer=setTimeout(()=>reject(Error('no result after '+limitMs/1000+' s')),limitMs);
  });
  failed.catch(()=>{});
  const read=reader(child.stdout,true),outputs=[];
  try {
    await Promise.race([failed,(async()=>{
      if((await read(24)).toString('latin1',0,4)!=='RDG3') throw Error('Rebuild the segment worker');
      for(const [i,[pos,rows]] of blockSteps.entries()) {
        const sent=frame(i+1,block,pos,rows,blockInput(rows,pos+1));
        child.stdin.write(sent);
        const reply=await read(replySize(rows));
        if(!reply.subarray(0,16).equals(sent.subarray(0,16))) throw Error('Wrong reply');
        outputs.push(new Float32Array(Uint8Array.from(reply.subarray(16)).buffer));
      }
    })().catch(e=>/EOF/.test(e.message)?failed:Promise.reject(e))]);
    return outputs;
  } finally {
    clearTimeout(timer);
    // The end of its input lets the worker finish and free the card first. A driver that
    // hangs can also keep a killed process from ending, so the wait has a limit.
    await Promise.race([closeSegment(child,exited,2000,false),
      new Promise(resolve=>{timer=setTimeout(resolve,8000);})]);
    clearTimeout(timer);
  }
}

// The worst row: the difference in proportion to what the block added to its input.
export function blockError(outputs,reference) {
  let worst=0;
  const width=segmentRowBytes/4;
  for(const [i,[pos,rows]] of blockSteps.entries()) {
    const input=blockInput(rows,pos+1),a=outputs[i],b=reference[i];
    if(a?.length!==input.length||b?.length!==input.length) throw Error('Incomplete block test');
    for(let r=0;r<rows;r++) {
      let off=0,change=0;
      for(let j=r*width;j<(r+1)*width;j++) {
        off+=(a[j]-b[j])**2;
        change+=(b[j]-input[j])**2;
      }
      const error=Math.sqrt(off/change);
      // An early NaN must survive later good rows and fail the test.
      worst=Math.max(worst,error);
    }
  }
  return worst;
}

export async function blockTest(card,{file,block,layered},{bin=gpuBin(),platform=process.platform,limitMs=300000,run=runBlock,disableHostVisibleVidmem=false}={}) {
  const args=device=>[file,device,'2',String(block)];
  const common={...(layered&&{MOENET_LAYER_FILES:'1'}),MOENET_CONTEXT:'4096',MOENET_COMPACT:'1',MOENET_CHAIN:'1'};
  const segment=join(bin,segmentName(platform));
  const outputs=await run({exe:segment,args:args(card.id),block,limitMs,
    env:{...nativeEnvironment(card.id),...cardEnvironment(card),...common,
      ...(disableHostVisibleVidmem&&{GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM:'1'})}});
  const reference=await run({exe:join(bin,nativeWorker(platform)),args:args('Vulkan0'),block,limitMs,
    env:{...nativeEnvironment('Vulkan0'),...nativeVariables({backend:'cpu',path:'',slots:'0'}),...common}});
  const error=blockError(outputs,reference);
  if(!(error<=blockLimit)) throw Error('block '+block+' differs from the CPU reference by '+(100*error).toFixed(1)+'%, allowed are '+100*blockLimit+'%');
  return error;
}
