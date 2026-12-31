import {randomUUID} from 'node:crypto';
import {mkdirSync} from 'node:fs';
import {join,resolve} from 'node:path';

// The card that the launcher checked. A llama.cpp program opens no other one, even
// if the device numbers changed in between.
export function cardEnvironment({name,deviceId}) {
  if(typeof name!=='string'||!name) throw Error('Missing GPU name');
  return {MOENET_GPU_NAME:name,...(deviceId&&{MOENET_GPU_PCI:deviceId})};
}

export function gpuTimingEnabled(source=process.env) {
  return source.MOENET_GPU_TIMING!=='0';
}

// Local policy on the process launching a segment. Never take paths from a
// route or a peer, or pass the profile to qualification, MTP or the decoder.
export function expertEnvironment({backend},source=process.env,fixedPrompt,modelSha256) {
  if(!['cuda','hip','sycl','metal'].includes(backend)) return {};
  const env={};
  if(source.MOENET_EXPERT_PROFILE) {
    // Use the validated deployment pin, never an inherited environment hint
    // or a hash of a single shard. Standalone tools may have no pin.
    if(modelSha256!==undefined) {
      if(typeof modelSha256!=='string'||!/^[0-9a-f]{64}$/.test(modelSha256))
        throw Error('Invalid expert profile model digest');
      env.MNB_MODEL_SHA256=modelSha256;
    }
    for(const name of ['TIMING','PAIRS']) {
      const key='MOENET_EXPERT_'+name,value=source[key]??'1';
      if(value!=='0'&&value!=='1') throw Error(key+' must be 0 or 1');
      if(value==='0') env['MNB_EXPERT_'+name]='0';
    }
    // Nano binds the prompt length for the lifetime of its resident workers.
    // Flash can reuse a stage for a different length, so it supplies no hint.
    const tokens=source.MOENET_EXPERT_PROMPT_TOKENS??(fixedPrompt===undefined?undefined:String(fixedPrompt));
    if(tokens!==undefined) {
      if(!/^[1-9]\d*$/.test(tokens)||Number(tokens)>1048576)
        throw Error('Invalid MOENET_EXPERT_PROMPT_TOKENS');
      if(fixedPrompt!==undefined&&fixedPrompt!==Number(tokens))
        throw Error('MOENET_EXPERT_PROMPT_TOKENS differs from the fixed Nano prompt length');
      env.MNB_EXPERT_PROMPT_TOKENS=tokens;
    }
    const dir=resolve(source.MOENET_EXPERT_PROFILE);
    try {mkdirSync(dir,{recursive:true,mode:0o700});}
    catch {throw Error('Cannot create private expert profile directory');}
    env.MNB_EXPERT_FILE=join(dir,'expert-'+randomUUID()+'.json');
  }
  return env;
}

// A profiled worker flushes a bounded queue and publishes its last snapshot
// on EOF. Only allow extra time after successful startup. Otherwise a stale
// binary could delay cancellation while the next site waits to acquire a GPU.
export async function closeSegment(child,exited,timeoutMs,profiled) {
  child.stdin.end();
  const timer=setTimeout(()=>child.kill(),profiled?30000:timeoutMs);
  try {
    const code=await exited;
    // Nano closes workers with allSettled(), so a thrown error alone would
    // leave the operator unaware of an incomplete profile. Keep it local.
    if(profiled&&code!==0)
      console.error('Native worker did not exit cleanly. Its expert profile may be incomplete.');
    return code;
  } finally {clearTimeout(timer);}
}

// stderr can arrive behind the binary ready frame. Older segments emit
// MEMORY without confirming their switches. Fail the experiment explicitly.
export function expertConfirmation(env) {
  if(!env.MNB_EXPERT_FILE) return;
  const expected='MOENET_GPU_EXPERT_OPTIONS PROFILE 1 OVERLAP 0';
  const proof=Promise.withResolvers();
  return {
    observe(line) {
      if(/^MOENET_GPU_(EXPERT_OPTIONS|MEMORY) /.test(line)) proof.resolve(line);
    },
    async check(limit) {
      if(await limit(proof.promise,10000)!==expected)
        throw Error('Rebuild the native segment and GPU library to use the requested expert options');
    }
  };
}

// NVIDIA's Linux driver can fill the kernel log with mapping errors when Vulkan
// maps card memory directly. Loading takes as long without that. The Windows
// settings below cover the same switch there.
export function coordinatorEnvironment({name,pciId},source=process.env,platform=process.platform) {
  const key='GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM';
  const nvidia=/^[\da-f]{4}:[\da-f]{4}$/i.test(pciId)?/^10de:/i.test(pciId):/\bnvidia\b/i.test(name);
  return platform==='linux'&&nvidia&&source.MOENET_GPU_VRAM!=='0'&&!Object.hasOwn(source,key)?{[key]:'1'}:{};
}

// An AMD card has few hardware slots for compute queues, and a HIP process opens
// queues on every card it sees. Several workers then fill each other's slots, and some
// starts run at half speed. So a worker sees only its own card and the helper of its
// split. HIP numbers the visible cards from 0. Someone who chose the visible cards
// already keeps that choice. Returns the worker's variables and its new device number.
const hipFilters=['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'];
export function ownCards(env,{backend,index},platform=process.platform) {
  if(backend!=='hip'||platform!=='linux'||hipFilters.some(k=>env[k]!==undefined)) return {env,index};
  const move=env.MNB_HIP_EXPERT_MOVE?.split(',');
  const cards=[...new Set([index,...(move?[Number(move[2])]:[])])].sort((a,b)=>a-b);
  if(!cards.every(i=>Number.isSafeInteger(i)&&i>=0)) throw Error('Invalid HIP device number');
  const seen=i=>cards.indexOf(i);
  if(move) move[2]=seen(Number(move[2]));
  return {index:seen(index),env:{...env,HIP_VISIBLE_DEVICES:cards.join(','),
    MNB_DEVICE:env.MNB_DEVICE.replace(/\d+$/,seen(index)),...(move&&{MNB_HIP_EXPERT_MOVE:move.join(',')})}};
}

export function nativeEnvironment(strictDevice,source=process.env,platform=process.platform) {
  const env={...source};
  const windowsGpu=strictDevice!==undefined&&platform==='win32';
  const preferVram=windowsGpu&&source.MOENET_GPU_VRAM!=='0';
  for(const key of Object.keys(env)) {
    if(/^(MOENET_|MNB_|LLAMA_|GGML_RPC_|GGML_SCHED_DEBUG)/i.test(key)) delete env[key];
    // b13735 checks presence, so "0" would still enable host fallback.
    // A Windows environment can contain any casing of these names.
    if(preferVram&&/^GGML_VK_(ALLOW_SYSMEM_FALLBACK|PREFER_HOST_MEMORY|ENABLE_MEMORY_PRIORITY|DISABLE_HOST_VISIBLE_VIDMEM)$/i.test(key))
      delete env[key];
  }
  Object.assign(env,{OMP_WAIT_POLICY:'PASSIVE',KMP_BLOCKTIME:'0'});
  if(strictDevice!==undefined) env.MOENET_STRICT_GPU=strictDevice;
  if(strictDevice!==undefined&&source.MOENET_GPU_SHADERS==='1') env.MOENET_GPU_SHADERS='1';
  // Off switch for comparisons. b13735 then sets its graph up again on every new row count.
  if(strictDevice!==undefined&&source.MOENET_ROW_GRAPHS==='0') env.MOENET_ROW_GRAPHS='0';
  if(preferVram) {
    env.GGML_VK_ENABLE_MEMORY_PRIORITY='1';
    env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1';
  }
  if(windowsGpu&&gpuTimingEnabled(source)) env.MOENET_GPU_TIMING='1';
  return env;
}
