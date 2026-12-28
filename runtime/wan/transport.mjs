import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {homedir,tmpdir} from 'node:os';
import {join} from 'node:path';
import {contextSize} from './context.mjs';
import {segmentReady} from './native-profile.mjs';
import {randomBytes, timingSafeEqual} from 'node:crypto';
import {createServer} from 'node:net';
import {fileURLToPath} from 'node:url';
import {header,ledger,shape,profiles,segmentRowBytes} from './network.mjs';
import {encodeResidual,decodeResidual} from './residual.mjs';
import {gpuBin} from './gpu-bin.mjs';
import {nativeEnvironment} from './gpu-env.mjs';
import {lanes} from './lanes.mjs';
const segmentBinary=join(gpuBin('win32'),'moenet-segment.exe');

export const binary=fileURLToPath(new URL('../../.cache/wan-engine/moenet-bank.exe',import.meta.url));
export const engine=fileURLToPath(new URL('../../.cache/wan-engine/llama-server.exe',import.meta.url));

export function reader(stream,segment=false) {
  const it=stream[Symbol.asyncIterator]();
  let buf=Buffer.alloc(0);
  return async (size,allowEnd=false,onChunk)=>{
    if(!Number.isInteger(size)||size<1||size>(segment?16+64*segmentRowBytes:256*1024))
      throw Error('Invalid frame length');
    const result=Buffer.allocUnsafe(size);
    let offset=0;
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
    }
    return result;
  };
}

function write(stream,buf) {
  return new Promise((resolve,reject)=>stream.write(buf,e=>e?reject(e):resolve()));
}

export function validateReply(h,reply,n) {
  if(reply.length!==n || !reply.subarray(0,16).equals(h)) throw Error('Wrong expert reply or sequence');
  for(let i=16;i<n;i+=4) if(!Number.isFinite(reply.readFloatLE(i))) throw Error('Nonfinite expert reply');
}

async function limited(promise,ms) {
  let timeout;
  try {
    return await Promise.race([promise,new Promise((_,reject)=>{
      timeout=setTimeout(()=>reject(Error('Expert worker timed out')),ms);
    })]);
  } finally {clearTimeout(timeout);}
}

export function launch({index,device,blocks,segment=false,compact=false,chain=false,context,strictGpu=false},model,threads,{interop=false,demand=false,trace=false,longCheck=false,secondModel,lab=false}={}) {
  if((segment&&blocks.length===14)||secondModel!==undefined) {
    if(!strictGpu||!chain||!compact||!segment||blocks.length!==14||
       typeof secondModel!=='string'||!secondModel||secondModel===model)
      throw Error('Expected two distinct grouped GPU shards');
  }
  if(strictGpu) {
    if(interop||!segment||!compact||!chain||!/^Vulkan(0|[1-9]\d*)$/.test(device))
      throw Error('Expected a native Vulkan chain worker');
  }
  const env=nativeEnvironment(strictGpu?device:undefined);
  if(device==='CPU') env.GGML_VK_VISIBLE_DEVICES='';
  if(demand) env.MOENET_DEMAND_MMAP='1';
  if(trace) env.MOENET_TRACE_OPS='1';
  if(compact) env.MOENET_COMPACT='1';
  if(chain) env.MOENET_CHAIN='1';
  env.MOENET_CONTEXT=String(contextSize(context));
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
  const child=spawn(exe,[model,device,String(threads),blocks.join(','),...(secondModel?[secondModel]:[])],{env,windowsHide:true,stdio:'pipe'});
  if(strictGpu) createInterface({input:child.stderr}).on('line',line=>{
    if(/^MOENET_GPU_/.test(line)) console.error('W'+(index??[3,12,20,29].indexOf(blocks[0])),line);
  });
  let diag='',metadata,traceLog='';
  const closed=new Promise(resolve=>child.once('close',resolve));
  child.on('error',e=>{diag=e.message;});
  child.stderr.on('data',b=>{diag=(diag+b).slice(-1024);if(trace)traceLog=(traceLog+b).slice(-512*1024);});
  child.stdin.on('error',e=>{diag+=' '+e.message;});
  const read=reader(child.stdout,segment);
  async function safe(p,timeout) {
    try{return await limited(p,timeout);}
    catch(e) {throw Error(device+' expert worker: '+e.message+' '+diag.trim());}
  }
  return {
    pid:child.pid,
    get cacheBytes() {return metadata?.cacheBytes;},
    get cpuProfile() {return metadata?.cpuProfile;},
    get ops() {return traceLog.split(/\r?\n/).filter(s=>s.startsWith('MOENET_OP '));},
    async ready() {
      const b=await safe(read(8),strictGpu?600000:180000);
      if(segment) {
        if(b.toString('latin1',0,4)!==(strictGpu?'RDG3':'RDY2')) throw Error('Rebuild the native segment worker');
        const extra=await safe(read(16),10000);
        metadata=segmentReady(Buffer.concat([b,extra]),{blocks,context,device,strictGpu});
        return;
      }
      if(b.toString('hex',0,4)!=='52445931'||b.readUInt32LE(4)!==blocks.length)
        throw Error('Invalid worker readiness frame');
    },
    async compute(frame,n) {
      const reply=await safe(write(child.stdin,frame).then(()=>read(n)),strictGpu?600000:longCheck?300000:60000);
      validateReply(frame.subarray(0,16),reply,n);
      return reply;
    },
    async close() {
      child.stdin.end();
      const timer=setTimeout(()=>child.kill(),2000);
      try {await closed;} finally {clearTimeout(timer);}
    }
  };
}

export async function startCluster(owners,model,threads,connect=null,peerClock=null,route=null) {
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
        validateReply(raw,frame,info.downBytes);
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
