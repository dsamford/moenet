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

// The Linux kernel moves pages when it compacts memory, whoever caused that. If a page
// belongs to a buffer that AMD's runtime maps for the GPU, the driver first stops all
// queues of that process, and a stop that fails can take the card down until a reboot.
// With these settings the driver owns such buffers and its pages stay in place.
const steadyQueues={HSA_USE_SVM:'0',HSA_USERPTR_FOR_PAGED_MEM:'0'};

// Local policy on the process launching a segment. Never take paths from a
// route or a peer, or pass the profile to qualification, MTP or the decoder.
export function expertEnvironment({backend},source=process.env,fixedPrompt,modelSha256) {
  if(!['hip','cuda','sycl','metal'].includes(backend)) return {};
  const overlap=source.MOENET_EXPERT_OVERLAP??'0';
  if(overlap!=='0'&&overlap!=='1') throw Error('MOENET_EXPERT_OVERLAP must be 0 or 1');
  if(overlap==='1'&&backend!=='cuda'&&backend!=='hip') throw Error('MOENET_EXPERT_OVERLAP requires CUDA or HIP');
  const env=overlap==='1'?{MOENET_EXPERT_OVERLAP:'1'}:{};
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
    // Explicitly marked streams start at 1. An unmarked warm-up must not
    // consume a stream number or be attributed to the first real prompt.
    env.MNB_EXPERT_FRAMES='1';
    // Every selection in order, beside the counts. Local and opt-in like them.
    if(source.MOENET_EXPERT_ROWS==='1') env.MNB_EXPERT_ROWS='1';
  }
  return env;
}

// A profiled worker flushes a bounded queue and publishes its last snapshot
// on EOF. Only allow extra time after successful startup. Otherwise a stale
// binary could delay cancellation while the next site waits to acquire a GPU.
// A native worker answers the first signal after its batch, because a card can
// need an engine reset when its process dies in the middle of one. Only a worker
// that hangs gets the second signal.
export async function closeSegment(child,exited,timeoutMs,profiled,lastMarker) {
  let timer=setTimeout(()=>{
    child.kill();
    timer=setTimeout(()=>child.kill('SIGKILL'),5000);
  },profiled?30000:timeoutMs);
  try {
    // Keep the stop deadline active while the final stream mark drains.
    if(lastMarker) await Promise.race([lastMarker,exited]);
    if(!child.stdin.destroyed) child.stdin.end();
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
export function expertConfirmation(env,stdin,queueMarker) {
  if(!env.MNB_EXPERT_FILE&&!env.MOENET_EXPERT_OVERLAP) return;
  const expected='MOENET_GPU_EXPERT_OPTIONS PROFILE '+Number(!!env.MNB_EXPERT_FILE)+
    ' OVERLAP '+Number(env.MOENET_EXPERT_OVERLAP==='1');
  const proof=Promise.withResolvers();
  const capabilities=Promise.withResolvers();
  // EXS1 is local to an opted-in segment. Writes use the same ordered
  // stdin as model batches and have no reply or effect on batch numbers.
  const valid=n=>Number.isSafeInteger(n)&&n>0&&n<=Math.min(Number(env.MOENET_CONTEXT??1048576),1048576);
  let frames=false,stream=0,end,lastMarker;
  function disable() {
    if(frames) console.error('Could not write the local expert stream marker. Further markers disabled.');
    frames=false;
    return false;
  }
  function send(kind,value,passed) {
    if(!frames||stdin.destroyed||stdin.writableEnded) return false;
    if(passed) return true;
    const frame=Buffer.alloc(16);
    frame.write('EXS1');
    frame.writeUInt32LE(kind,4);
    frame.writeUInt32LE(value,8);
    try {
      // A failed request can close its report before queued prompt frames
      // have reached the worker. EXS1 must never pass those frames.
      const queued=queueMarker?.(frame);
      if(queued) lastMarker=queued.catch(disable);
      else stdin.write(frame);
      return true;
    } catch {return disable();}
  }
  return {
    get lastMarker() {return lastMarker;},
    get framesEnabled() {return frames;},
    observe(line) {
      if(line==='MOENET_GPU_EXPERT_FRAMES 1'&&env.MNB_EXPERT_FILE) frames=true;
      if(line.startsWith('MOENET_GPU_MEMORY ')) capabilities.resolve();
      if(/^MOENET_GPU_(EXPERT_OPTIONS|MEMORY) /.test(line)) proof.resolve(line);
    },
    // `passed`: the worker before hands the marks on, together with its batches.
    begin(recorder,index,promptTokens,passed=false) {
      if(!frames) return false;
      // The previous request may have ended without a shared report.
      end?.();
      const prompt=promptTokens??Number(env.MNB_EXPERT_PROMPT_TOKENS);
      if(!send(1,valid(prompt)?prompt:0,passed)) return false;
      const finish=({status,result,options,finalPosition}={})=>{
        if(end!==finish) return; // delayed/repeated completion of an older request
        end=undefined;
        const n=result?.promptTokens??options?.promptTokens??prompt;
        const position=finalPosition??(valid(n)&&valid(result?.outputTokens)?n+result.outputTokens-1:0);
        // A speculative batch can extend beyond the last committed row.
        // Never guess from its width, an output cap or the last position.
        send(2,status==='ok'&&valid(position)?position:0,passed);
      };
      end=finish;
      stream++;
      try {recorder?.expertSource?.(index,{file:env.MNB_EXPERT_FILE,stream,finish});}
      catch {console.error('Could not register this local expert stream for reporting.');}
      return true;
    },
    finish(details) {end?.(details);},
    async check(limit) {
      if(await limit(proof.promise,10000)!==expected)
        throw Error('Rebuild the native segment and GPU library to use the requested expert options');
      // #39 can announce FRAMES after OPTIONS. Stderr and the ready pipe
      // are independent. MEMORY closes the list on old and new workers.
      if(stdin&&env.MNB_EXPERT_FRAMES==='1'&&!frames) await limit(capabilities.promise,10000);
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

export function nativeEnvironment(strictDevice,source=process.env,platform=process.platform) {
  // Whoever sets one of these decides about both.
  const env={...(platform==='linux'&&!Object.keys(steadyQueues).some(k=>source[k]!==undefined)&&steadyQueues),...source};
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
  // Off switch: Intel workers otherwise touch an idle card every 50 ms for up to 0.9 s after a batch.
  if(strictDevice!==undefined&&source.MOENET_GPU_KEEP_AWAKE==='0') env.MOENET_GPU_KEEP_AWAKE='0';
  if(preferVram) {
    env.GGML_VK_ENABLE_MEMORY_PRIORITY='1';
    env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1';
  }
  if(windowsGpu&&gpuTimingEnabled(source)) env.MOENET_GPU_TIMING='1';
  return env;
}
