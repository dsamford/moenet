import childProcess from 'node:child_process';
import {createInterface} from 'node:readline';
import {endianness,homedir,tmpdir} from 'node:os';
import {join} from 'node:path';
import {batchRows,contextSize,defaultRows,gpuDraftWindow,gpuWarmReserve,maxGpuDraft} from './context.mjs';
import {segmentReady} from './native-profile.mjs';
import {randomBytes, timingSafeEqual} from 'node:crypto';
import {createServer} from 'node:net';
import {fileURLToPath} from 'node:url';
import {header,ledger,shape,profiles,routed,segmentRowBytes,replySize} from './network.mjs';
import {encodeResidual,decodeResidual} from './residual.mjs';
import {gpuBin} from './gpu-bin.mjs';
import {cardEnvironment,closeSegment,expertConfirmation,expertEnvironment,gpuTimingEnabled,nativeEnvironment} from './gpu-env.mjs';
import {confirmNative,nativeVariables,nativeWorker,workerSummary} from './gpu-native.mjs';
import {nanoAllocation,nanoMove,nanoWorkerSource,offersNanoExact,offersNanoSplit} from './nano-split.mjs';
import {ownCards} from './hip-view.mjs';
import {lanes} from './lanes.mjs';
import {echo,handoffStdio,receives,sends,startFrame} from './handoff.mjs';
// Also the Windows program that a WSL worker can start.
const segmentBinary=join(gpuBin('win32'),'moenet-segment.exe');

export const binary=fileURLToPath(new URL('../../.cache/wan-engine/moenet-bank.exe',import.meta.url));
export const engine=fileURLToPath(new URL('../../.cache/wan-engine/llama-server.exe',import.meta.url));

export function reader(stream,segment=false) {
  const it=stream[Symbol.asyncIterator]();
  let buf=Buffer.alloc(0);
  // `early` looks at the first 16 bytes. If it accepts them, only they are
  // returned: the sender replaced this frame with another, shorter kind.
  // `pass` gets the accepted bytes as they arrive, to hand them on at once.
  return async (size,allowEnd=false,onChunk,early,pass)=>{
    if(!Number.isInteger(size)||size<1||size>(segment?16+64*segmentRowBytes:256*1024))
      throw Error('Invalid frame length');
    const result=Buffer.allocUnsafe(size);
    let offset=0,passed=0;
    while(offset<size) {
      if(!buf.length) {
        const next=await it.next();
        if(next.done) {
          if(!offset && allowEnd) return null;
          throw Error('Unexpected EOF in expert channel');
        }
        buf=next.value;
      }
      onChunk?.();
      const n=buf.copy(result,offset,0,Math.min(size-offset,buf.length));
      offset+=n;
      buf=buf.subarray(n);
      if(early&&offset>=16) {
        if(early(result)) {
          buf=Buffer.concat([result.subarray(16,offset),buf]);
          return result.subarray(0,16);
        }
        early=undefined;
      }
      if(pass&&offset>=16) {
        await pass(result.subarray(passed,offset));
        passed=offset;
      }
    }
    return result;
  };
}

function write(stream,buf) {
  return new Promise((resolve,reject)=>stream.write(buf,e=>e?reject(e):resolve()));
}

const littleEndian=endianness()==='LE';
export function checkReply(h,reply,n) {
  if(reply.length!==n || n<16 || n%4 || !reply.subarray(0,16).equals(h)) throw Error('Wrong expert reply or sequence');
}
export function validateReply(h,reply,n) {
  checkReply(h,reply,n);
  // Check every float in place. Replies can be slices of larger pooled buffers.
  if(littleEndian&&reply.byteOffset%4===0) {
    const data=new Float32Array(reply.buffer,reply.byteOffset+16,(n-16)/4);
    for(let i=0;i<data.length;i++) if(!Number.isFinite(data[i])) throw Error('Nonfinite expert reply');
  } else {
    for(let i=16;i<n;i+=4) if(!Number.isFinite(reply.readFloatLE(i))) throw Error('Nonfinite expert reply');
  }
}

async function limited(promise,ms) {
  let timeout;
  try {
    return await Promise.race([promise,new Promise((_,reject)=>{
      timeout=setTimeout(()=>reject(Error('Expert worker timed out')),ms);
    })]);
  } finally {clearTimeout(timeout);}
}

// Windows accepts at most 32,767 characters, including quotes and the program.
const commandLimit=32000;

// A placement names routed layers. Either a GGUF holds one of them, or it is a
// container for seven and two workers can read disjoint slices of one file.
export function workerArguments(owner,model,threads,{interop=false,secondModel,thirdModel,layerFiles}={}) {
  const {device,blocks,segments,layerCounts,index,strictGpu}=owner;
  if(gpuDraftWindow(owner.maxDraft)!==3&&strictGpu!==true) throw Error('Extended rollback needs a strict GPU worker');
  if((owner.box!==undefined)!==(layerFiles!==undefined)||(layerFiles&&(!strictGpu||layerFiles[0]!==model||secondModel!==undefined||thirdModel!==undefined)))
    throw Error('Layer files and worker assignment do not match');
  const files=layerFiles?[...layerFiles]:[model];
  if(secondModel!==undefined||thirdModel!==undefined) files.push(secondModel);
  if(thirdModel!==undefined) files.push(thirdModel);
  if(strictGpu) {
    if(interop||!owner.segment||!owner.compact||!owner.chain||typeof device!=='string'||
       !/^Vulkan(0|[1-9]\d*)$/.test(device)||Number(device.slice(6))>=0xffffffff)
      throw Error('Expected a native Vulkan chain worker');
    if(!Array.isArray(blocks)||!blocks.length) throw Error('Expected routed GPU blocks');
    const start=routed.indexOf(blocks[0]),end=start+blocks.length;
    if(start<0||end>routed.length||routed.slice(start,end).some((b,i)=>b!==blocks[i]))
      throw Error('Expected contiguous routed GPU blocks');
    if(layerCounts!==undefined) {
      if(!Array.isArray(layerCounts)||(layerFiles?layerCounts.length<2:![2,3].includes(layerCounts.length))||!Number.isInteger(index)||index<0||
         Array.from(layerCounts).some(n=>!Number.isSafeInteger(n)||n<1)||layerCounts.reduce((a,b)=>a+b,0)!==routed.length||
         layerCounts[index]!==blocks.length||layerCounts.slice(0,index).reduce((a,b)=>a+b,0)!==start)
        throw Error('GPU worker does not match the explicit layer counts');
    } else if(layerFiles||![7,14].includes(blocks.length)||start%blocks.length) {
      throw Error('Partial GPU shards require explicit layer counts');
    }
    const first=layerFiles?start:Math.floor(start/7),count=layerFiles?blocks.length:Math.ceil(end/7)-first;
    if(files.length!==count||files.some(f=>typeof f!=='string'||!f)||new Set(files).size!==count||
       (segments!==undefined&&(!Array.isArray(segments)||segments.length!==count||files.some((_,i)=>segments[i]!==first+i))))
      throw Error(layerFiles?'Expected one distinct GGUF per routed layer':'Expected one distinct GGUF per overlapping GPU shard');
  } else if(files.length!==1||(owner.segment&&blocks.length!==7)||layerCounts!==undefined) {
    throw Error('Grouped GPU shards require a strict GPU chain');
  }
  const args=[model,device,String(threads),blocks.join(','),...files.slice(1)];
  if(args.reduce((n,a)=>n+a.length+3,1024)>commandLimit)
    throw Error('The paths of the model files are too long for one command. Use a shorter --model-dir');
  return args;
}

// Two cards of the same model differ only in their ordinal, so also name the
// worker and its position among the routed layers, counted from 1.
export function workerName({index,device,blocks,strictGpu=false}) {
  if(!strictGpu||index===undefined) return device+' expert worker';
  const first=routed.indexOf(blocks?.[0])+1;
  if(!first||!Array.isArray(blocks)||blocks.some((b,i)=>routed[first-1+i]!==b))
    return 'GPU worker W'+index+' ('+device+')';
  return 'GPU worker W'+index+' ('+device+', routed layers '+first+'-'+(first+blocks.length-1)+')';
}

function workerFailure(owner,cause,diag='') {
  const detail=diag.trim();
  return Error(workerName(owner)+': '+cause.message+(detail?' '+detail:''),{cause});
}

export function launch(owner,model,threads,options={}) {
  try {return openWorker(owner,model,threads,options);}
  catch(cause) {throw workerFailure(owner,cause);}
}

function openWorker(owner,model,threads,options) {
  const {index,device,blocks,segment=false,compact=false,chain=false,context,strictGpu=false,rows}=owner;
  const {interop=false,demand=false,trace=false,longCheck=false,lab=false,native,view,card,observe}=options;
  const args=workerArguments(owner,model,threads,options);
  const env=nativeEnvironment(strictGpu?device:undefined);
  const binding=options.nanoSplit,{handoff}=options;
  if(handoff&&!native) throw Error('A hand-off requires a native worker');
  if(binding&&(!strictGpu||!options.layerFiles||!offersNanoSplit(native)||index!==binding.index||
     (binding.exact&&(!offersNanoExact(native)||binding.move||binding.placements.some(p=>!blocks.includes(p.block))))||
     (binding.move&&blocks.at(-1)!==binding.block))) throw Error('Invalid Nano split launch');
  const allocation=binding&&nanoAllocation(binding);
  const maxDraft=gpuDraftWindow(owner.maxDraft);
  const returnHead=options.tailPath!==undefined;
  if(returnHead) {
    if(!strictGpu||!chain||!compact||blocks.at(-1)!==37||!options.tailPath)
      throw Error('Head return requires the final strict GPU segment');
    env.MOENET_RETURN_HEAD='1';
    env.MOENET_TAIL_GGUF=options.tailPath;
  }
  if(options.layerFiles) env.MOENET_LAYER_FILES='1';
  if(strictGpu&&maxDraft!==3) env.MOENET_GPU_DRAFTS=String(maxDraft);
  if(owner.sendAhead) {
    if(!strictGpu||maxDraft!==maxGpuDraft) throw Error('Sending ahead needs a strict GPU worker with the deep rollback window');
    env.MOENET_SEND_AHEAD='1';
  }
  // Emit native per-worker segment times on both hosts, including Linux.
  // Keep these diagnostics local and independent of Windows memory policy.
  if(strictGpu&&gpuTimingEnabled()) env.MOENET_GPU_TIMING='1';
  if(strictGpu&&owner.warmPrefix) {
    if(!Number.isSafeInteger(owner.warmPrefix)||owner.warmPrefix<=2048||
       owner.warmPrefix>Math.min(owner.promptTokens,context-gpuWarmReserve(maxDraft)))
      throw Error('Invalid worker warm-up prefix');
    env.MOENET_WARM_PREFIX=String(owner.warmPrefix);
  }
  if(device==='CPU') env.GGML_VK_VISIBLE_DEVICES='';
  if(demand) env.MOENET_DEMAND_MMAP='1';
  if(trace) env.MOENET_TRACE_OPS='1';
  if(compact) env.MOENET_COMPACT='1';
  if(chain) env.MOENET_CHAIN='1';
  env.MOENET_CONTEXT=String(contextSize(context));
  if(strictGpu&&batchRows(rows,context)!==defaultRows) env.MOENET_GPU_ROWS=String(rows);
  if(lab&&(!segment||interop||process.platform!=='linux')) throw Error('Pipeline lab requires a native Linux segment');
  let exe=segment?segmentBinary:binary;
  if(segment&&process.platform==='linux') {
    if(interop) {
      // Explicit WSL interoperability. Only the worker-side network
      // endpoint runs in Linux, the Windows executable does the math.
      env.WSLENV=[env.WSLENV,'MOENET_CONTEXT','MOENET_COMPACT','MOENET_CHAIN','OMP_WAIT_POLICY','KMP_BLOCKTIME']
        .filter(Boolean).join(':');
    } else {
      const bin=lab?join(homedir(),'.cache',device==='CPU'?'moenet-pipeline-lab':'moenet-pipeline-lab-vulkan','build','bin'):
        device==='CPU'?join(homedir(),'.cache','moenet-phase0','build','bin'):gpuBin();
      exe=join(bin,'moenet-segment');
    }
  }
  if(native) {
    if(!strictGpu||interop||lab) throw Error('A native backend requires a strict GPU worker');
    const source=nanoWorkerSource(native,options.nanoSplitHost);
    Object.assign(env,nativeVariables(native),expertEnvironment(native,source,owner.promptTokens,options.modelSha256));
    if(binding?.exact&&binding.env) Object.assign(env,binding.env);
    Object.assign(env,nanoMove(binding));
    // A standalone or legacy launch cannot reliably distinguish its first
    // position-zero batch from a short warm-up. Preserve local counters
    // using the native position-based mode when there is no report.
    if(!options.recorder&&options.expertWarmup===undefined) delete env.MNB_EXPERT_FRAMES;
    exe=join(gpuBin(),nativeWorker());
  }
  else if(card) Object.assign(env,cardEnvironment(card));
  const seen=native?ownCards(env,native,view):{env};
  if(handoff?.receive) seen.env.MOENET_HANDOFF_IN='1';
  if(handoff?.send) seen.env.MOENET_HANDOFF_OUT='1';
  const child=childProcess.spawn(exe,args,{env:seen.env,windowsHide:true,stdio:handoffStdio(handoff)});
  // This side's copy of the bell. It belongs to the next worker.
  const bell=handoff?.send?child.stdio[6]:undefined;
  bell?.on('error',()=>{});
  if(strictGpu&&env.MOENET_GPU_TIMING)
    console.error('MOENET_GPU_WORKER',JSON.stringify({index,device,blocks,segments:owner.segments,pid:child.pid,
      ...(native&&{native:workerSummary(native)})}));
  const opened=Promise.withResolvers();
  const expert=expertConfirmation(env,child.stdin);
  if(strictGpu) createInterface({input:child.stderr}).on('close',()=>opened.resolve()).on('line',line=>{
    expert?.observe(line);
    allocation?.observe(line);
    if(line.startsWith('MOENET_GPU_DEVICE ')) opened.resolve(line);
    if(!/^MOENET_GPU_/.test(line)) return;
    observe?.(line);
    console.error('W'+(index??[3,12,20,29].indexOf(blocks[0])),line);
  });
  let diag='',metadata,traceLog='',profiled=false,nanoMemory;
  const closed=new Promise(resolve=>child.once('close',resolve));
  child.on('error',e=>{diag=e.message;});
  child.stderr.on('data',b=>{diag=(diag+b).slice(-1024);if(trace)traceLog=(traceLog+b).slice(-512*1024);});
  child.stdin.on('error',e=>{diag+=' '+e.message;});
  const read=reader(child.stdout,segment),computeMs=strictGpu?600000:longCheck?300000:60000;
  // Batches written ahead, answered in order. With a hand-off the worker before gives
  // this one its batches, and a reply is only a header if the batch went on to the next.
  let taking=false,next,previous,check=false;
  // Only MSG1 can start at zero. The first such frame can be the
  // decoder warming up. Older peers do not distinguish short
  // warm-ups, so leave an ambiguous first pass unlabelled.
  const opens=frame=>frame.readUInt32LE()===0x3147534d&&(frame.readUInt32LE(12)>>>16)===0&&
    (frame.readUInt32LE(4)>1||(!owner.warmPrefix&&options.expertWarmup===false));
  // Not `closed`, which also waits until its output has been read.
  const silent=Promise.all([new Promise(resolve=>child.once('exit',resolve)),new Promise(resolve=>child.stderr.once('close',resolve))]);
  // The error of a job on this worker. If the process is gone, wait for its last words.
  // It can also have ended only because a neighbour did, which then has the reason.
  // `from` is the neighbour that asks.
  async function failure(cause,from) {
    if(from||cause.code||/EOF/.test(cause.message)) {
      await limited(silent,1000).catch(()=>{});
      if(next&&next!==from&&/the next worker ended/.test(diag)) return next.failure(cause,worker);
      if(taking&&previous&&previous!==from&&child.exitCode===0) return previous.failure(cause,worker);
    }
    const error=workerFailure(owner,cause,diag);
    error.gpuWorker=index;
    return error;
  }
  const worker={
    id:workerName(owner),bell,failure,
    follows(other) {previous=other;},
    pid:child.pid,
    get cacheBytes() {return metadata?.cacheBytes;},
    get nanoMemory() {return nanoMemory;},
    get cpuProfile() {return metadata?.cpuProfile;},
    get ops() {return traceLog.split(/\r?\n/).filter(s=>s.startsWith('MOENET_OP '));},
    async ready() {
      try {
        const b=await limited(read(8),strictGpu?600000:180000);
        if(segment) {
          if(b.toString('latin1',0,4)!==(strictGpu?'RDG3':'RDY2')) throw Error('Rebuild the native segment worker');
          const extra=await limited(read(16),10000);
          metadata=segmentReady(Buffer.concat([b,extra]),{blocks,context,device,strictGpu,rows,maxDraft,returnHead,sendAhead:owner.sendAhead,native,
            handoff:(handoff?.receive?receives:0)|(handoff?.send?sends:0)});
          // Standard error can lag briefly behind the ready frame.
          if(native) confirmNative(await limited(opened.promise,10000),device,{...native,index:seen.index});
          if(expert) await expert.check(limited);
          if(allocation) nanoMemory=await allocation.check(limited);
          profiled=Boolean(env.MNB_EXPERT_FILE);
          return;
        }
        if(b.toString('hex',0,4)!=='52445931'||b.readUInt32LE(4)!==blocks.length)
          throw Error('Invalid worker readiness frame');
      } catch(cause) {throw workerFailure(owner,cause,diag);}
    },
    get canMark() {return profiled&&expert?.framesEnabled===true;},
    get canReceive() {return Boolean(metadata?.handoff&receives);},
    get canSend() {return Boolean(metadata?.handoff&sends);},
    // Whether batches come from the worker before instead of from submit().
    get takes() {return taking;},
    // Once, after every worker is ready and before the first batch.
    async join(receive,to,compare) {
      taking=receive;next=to;check=compare;
      next?.follows(worker);
      const flags=(taking?receives:0)|(next?sends:0);
      if(flags) await limited(write(child.stdin,startFrame(flags|(check?echo:0))),10000);
    },
    // The first batch of a request follows. A worker that gets its batches from the
    // one before gets the mark of the stream from there as well.
    stream(passed) {
      const marked=profiled&&expert.begin(options.recorder,index,owner.promptTokens,passed);
      if(passed||marked) next?.stream(true);
    },
    // Writes one batch, also while the worker still computes the ones before.
    async submit(frame) {
      try {
        if(opens(frame)) worker.stream(false);
        await limited(write(child.stdin,frame),computeMs);
      } catch(cause) {throw await failure(cause);}
    },
    // The reply to the oldest batch without one. `frame` is that batch, or its header.
    async receive(frame,n) {
      try {
        const head=frame.subarray(0,16);
        const given=taking&&check?await limited(read(16+(frame.readUInt32LE(12)&0xffff)*segmentRowBytes),computeMs):undefined;
        if(given&&!given.equals(frame)) throw Error('Hand-off changed a batch');
        const size=next&&!check?16:n,reply=await limited(read(size),computeMs);
        // A native worker refuses values that are not finite before it answers.
        (native?checkReply:validateReply)(head,reply,size);
        return reply;
      } catch(cause) {throw await failure(cause);}
    },
    async compute(frame,n) {
      await worker.submit(frame);
      return worker.receive(frame,n);
    },
    async close() {
      expert?.finish();
      // Nobody waits for replies any more, but with batches on their way some still
      // come. Unread output would keep the worker from ending, so throw it away.
      child.stdout.removeAllListeners('readable');
      child.stdout.resume();
      await closeSegment(child,closed,2000,profiled);
    }
  };
  return worker;
}

export async function startCluster(owners,model,threads,connect=null,peerClock=null,route=null) {
  if(route?.returnHead&&!(route.depth>1)) throw Error('Head return requires a pipelined GPU route');
  const segments=owners.some(o=>o.segment===true);
  const compact=owners.some(o=>o.compact===true);
  const compressed=!route && owners.some(o=>o.codec!==undefined);
  const makeMetrics=profile=>route?route.begin(profile):ledger(owners,profile);
  let coordinatorCodecMs=0,peerStart=0;
  if((compact&&owners.some(o=>!o.compact||!o.segment))||(compressed&&!connect))
    throw Error('Compact or compressed segments require compatible peers');
  const key=randomBytes(16).toString('hex');
  // Strict GPU sites use local IPC, including the native decoder bridge.
  // Keep the authentication token independent of the visible pipe name.
  const pipe=route?.localPipe?join(process.platform==='win32'?'\\\\.\\pipe':tmpdir(),
    'moenet-'+randomBytes(16).toString('hex')):undefined;
  // llama.cpp may run backend probes before the health endpoint becomes ready.
  // Service those with the actual workers and account for them outside timing.
  let metrics=makeMetrics(profiles.loopback),err=null,claimed=false,seq=0,closing=false;
  let startup=true, startupCalls=0;
  const workers=[], sockets=new Set();
  async function handle(socket) {
    const read=reader(socket,segments);
    const hello=await limited(read(32),5000);
    if(claimed || !timingSafeEqual(hello,Buffer.from(key))) return;
    claimed=true;
    if(route?.depth>1) return pipelined(socket,read);
    for (;;) {
      const raw=await read(16,true);
      if(!raw) return;
      const info=header(raw,++seq);
      if(!metrics) throw Error('Unexpected expert call outside the request');
      if(startup) startupCalls++;
      const request=Buffer.concat([raw,await read(info.upBytes-16)]);
      if(route) {
        const reply=await route.compute(request,info);
        validateReply(raw,reply,info.downBytes);
        await write(socket,reply);
        continue;
      }
      const encodeStart=compressed?performance.now():0;
      const wire=compressed?encodeResidual(request):request;
      if(compressed) coordinatorCodecMs+=performance.now()-encodeStart;
      const {worker,upMs,downMs}=metrics.admit(info,compressed?wire.length:undefined);
      const upWait=await shape(upMs);
      const t=performance.now();
      const response=await workers[worker].compute(wire,info.downBytes);
      const service=performance.now()-t;
      const downWait=await shape(compressed?metrics.reply(response.length):downMs);
      const decodeStart=compressed?performance.now():0;
      const reply=compressed?decodeResidual(response):response;
      if(compressed) coordinatorCodecMs+=performance.now()-decodeStart;
      if(compressed) validateReply(raw,reply,info.downBytes);
      metrics.record(upWait+downWait,service);
      await write(socket,reply);
    }
  }
  // The decoder may submit up to route.depth batches before it reads a reply.
  // Keep reading while earlier replies are pending, and return them in order.
  async function pipelined(socket,read) {
    const flow=lanes(),reply=flow.lane();
    let active=0;
    for(;;) {
      const raw=await flow.guard(read(16,true));
      if(!raw) {
        if(active) throw Error('Decoder left with batches in flight');
        return;
      }
      const info=header(raw,++seq);
      if(!metrics) throw Error('Unexpected expert call outside the request');
      if(startup) startupCalls++;
      if(++active>route.depth) throw Error('Decoder exceeded the pipeline depth');
      const request=Buffer.concat([raw,await flow.guard(read(info.upBytes-16))]);
      const result=route.compute(request,info);
      result.catch(flow.fail);
      reply(async()=>{
        const frame=await result;
        (route.verified?checkReply:validateReply)(raw,frame,route.returnHead?replySize(info.rows,true):info.downBytes);
        // The decoder may submit its next batch as soon as this arrives.
        active--;
        await write(socket,frame);
      });
    }
  }
  const hub=createServer(socket=>{
    sockets.add(socket);
    if(!pipe) socket.setNoDelay(true);
    socket.on('error',()=>{});
    socket.on('close',()=>sockets.delete(socket));
    handle(socket).catch(e=>{if(!closing) err??=e;}).finally(()=>socket.destroy());
  });
  async function close() {
    closing=true;
    for(const s of sockets) s.destroy();
    if(hub.listening) await new Promise(resolve=>hub.close(resolve));
    await Promise.all(workers.map(w=>w.close()));
  }
  try {
    if(!route) for(const owner of owners) {
      const w=connect?await connect(owner,workers.length):launch(owner,model,threads);
      workers.push(w);
      await w.ready();
    }
    await new Promise((resolve,reject)=>{
      hub.once('error',reject);
      if(pipe) hub.listen(pipe,resolve);
      else hub.listen(0,'127.0.0.1',resolve);
    });
    const mask=Array.from({length:40},(_,i)=>owners.some(w=>w.blocks.includes(i))?'1':'0').join('');
    return {
      bridge:{...(pipe?{pipe}:{port:hub.address().port}),key,mask,...(segments?{segments:true}:{}),...(compact?{compact:true}:{}),
        ...(owners[0]?.chain?{chain:true}:{})},
      ...(route?.depth?{depth:route.depth}:{}),
      get startupCalls(){return startupCalls;},
      begin(profile) {
        if(err) throw err;
        if(!startup && metrics) throw Error('Overlapping requests');
        startup=false;
        coordinatorCodecMs=0;
        if(compressed&&peerClock) peerStart=peerClock();
        metrics=makeMetrics(profile);
      },
      end(row) {
        if(err) throw err;
        const report=metrics.finish(row);
        if(compressed) {
          report.coordinatorCodecMs=coordinatorCodecMs;
          if(peerClock) report.peerCodecMs=peerClock()-peerStart;
        }
        metrics=null;
        return report;
      },
      get error(){return err;},
      close
    };
  } catch(e) {await close();throw e;}
}
