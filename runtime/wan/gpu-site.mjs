// One bidirectional TLS session between two site supervisors. The native
// workers own no listeners, addresses or credentials. They receive frames
// only over the anonymous stdin/stdout pipes inherited from their parent.
import {createHash} from 'node:crypto';
import {stat} from 'node:fs/promises';
import {freemem} from 'node:os';
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {boxOwners,gpuHello,verifyGpuHello,helloBytes,layerSession,validateGroups} from './chain-protocol.mjs';
import {isLayerIndex,partFiles} from './layer-files.mjs';
import {listenChain,dialChain} from './chain-tls.mjs';
import {digest,validateLayout} from './layout.mjs';
import {header,finishLedger,replySize,segmentRowBytes} from './network.mjs';
import {lanes,legacyPipeline,pipelineDepth} from './lanes.mjs';
import {defaultRows,gpuDraftWindow} from './context.mjs';
import {limit,send} from './peer.mjs';
import {gpuModel} from './gpu-model.mjs';
import {launch,reader,validateReply} from './transport.mjs';
import {gpuTimingEnabled} from './gpu-env.mjs';

// The hello includes a fresh nonce. Both operators can match their local
// logs after the run without sending timing data or changing frame sizes.
const timingId=hello=>createHash('sha256').update(hello).digest('hex').slice(0,32);
const milliseconds=n=>Number(n.toFixed(3));

async function localWorkers(manifest,site,dir,windows,open) {
  validateGroups(site.owners,site.profile);
  // The protocol can describe more boxes. This transport connects two.
  if(layerSession(site.owners)&&site.owners.at(-1).box!==1) throw Error('Expected GPU workers on two boxes');
  const local=boxOwners(site.owners,windows?0:1);
  if(!isDeepStrictEqual(local,site.workers)) throw Error('Wrong GPU workers for this site');
  const layers=isLayerIndex(manifest);
  if(layers!==layerSession(site.owners)) throw Error('Layer files and worker assignment do not match');
  if(!layers) {
    validateLayout(manifest,Number.MAX_SAFE_INTEGER,gpuModel(site.profile).sha256);
    if(!manifest.chain||manifest.banks.some(b=>b.codec!==undefined))
      throw Error('Expected an undeployed V4 manifest');
  }
  // Two local workers can reference the same immutable GGUF. Validate each
  // distinct artifact once, even when the split falls inside that file.
  const paths=[],verified=new Map();
  for(const owner of local) {
    const files=[];
    for(const part of owner.segments) {
      if(!verified.has(part)) {
        const bank=partFiles(manifest)[part],path=join(dir,bank.file),info=await stat(path);
        const wrong=()=>Error(layers?'Wrong layer file '+bank.file:'Wrong GPU shard '+part);
        if(!info.isFile()||info.size!==bank.bytes) throw wrong();
        // Only a local supervisor can supply a verifier. The ordinary
        // on-disk path always hashes the file against the pinned manifest.
        const ok=site.verifyShard===undefined?
          await digest(path)===bank.sha256:await site.verifyShard(part,path,bank);
        if(ok!==true) throw wrong();
        verified.set(part,path);
      }
      files.push(verified.get(part));
    }
    paths.push(files);
  }

  let tailPath;
  if(!windows&&local.at(-1).returnHead) {
    const {tail}=gpuModel(site.profile);
    tailPath=join(dir,tail.file);
    if((await stat(tailPath)).size!==tail.bytes||
      (site.verifyShard?await site.verifyShard('tail',tailPath,tail):await digest(tailPath)===tail.sha256)!==true)
      throw Error('Wrong MXFP4 output stage');
  }
  const workers=[];
  let closing;
  return {
    async start() {
      // Shard verification and the peer handshake may take long enough for
      // local VRAM availability to change. Check before loading any worker.
      await site.beforeLaunch?.();
      if(closing) throw Error('GPU site stopped');
      const timing=gpuTimingEnabled(),started=[];
      // Start in pipeline order, but let the two GPUs load concurrently.
      // Demand mapping avoids two simultaneous whole-file prefetches.
      for(const [i,owner] of local.entries()) {
        const [model,secondModel,thirdModel]=paths[i];
        const more=layers?{layerFiles:paths[i]}:{secondModel,thirdModel};
        if(timing) started.push({ms:performance.now(),freeBytes:freemem()});
        workers.push(open(owner,model,2,{...more,demand:local.length>1,...(site.natives?.[owner.device]&&{native:site.natives[owner.device]}),...(tailPath&&owner===local.at(-1)&&{tailPath})}));
      }
      await Promise.all(workers.map(async(worker,i)=>{
        await worker.ready();
        if(closing) throw Error('GPU site stopped');
        if(timing) console.error('MOENET_GPU_LOAD',JSON.stringify({
          index:local[i].index,device:local[i].device,layers:local[i].blocks.length,
          loadMs:Number((performance.now()-started[i].ms).toFixed(3)),
          hostFreeBytesBefore:started[i].freeBytes,hostFreeBytesAfter:freemem()
        }));
      }));
      // Long loads can race a cache replacement. Recheck before acknowledging.
      await site.afterLaunch?.();
      if(closing) throw Error('GPU site stopped');
    },
    // One queue per GPU, so a second local GPU can serve the previous frame
    // while the first computes the next one. Order is the same on each.
    pipeline(flow) {
      const queues=workers.map(()=>flow.lane());
      return (frame,onStart,trace)=>{
        let result=Promise.resolve(frame);
        for(const [i,worker] of workers.entries()) {
          const input=result;
          result=queues[i](async()=>{
            const request=await input;
            if(i===0) onStart?.();
            // Each IPC span can begin inside a shared GGUF file.
            request.writeUInt32LE(local[i].blocks[0],8);
            const size=tailPath&&i===workers.length-1?replySize((request.length-16)/segmentRowBytes,true):request.length;
            if(!trace) return worker.compute(request,size);
            // Charge each queue only after its input is available. A
            // downstream lane may have been reserved before then.
            const started=performance.now();
            const output=await worker.compute(request,size);
            const end=performance.now();
            trace.workers.push({index:local[i].index,queueMs:milliseconds(started-trace.ready),
              serviceMs:milliseconds(end-started)});
            trace.ready=end;
            return output;
          });
        }
        return result;
      };
    },
    close() {
      return closing??=Promise.allSettled(workers.map(async w=>w.close()));
    }
  };
}

function inspect(raw,sequence,owner) {
  const info=header(raw,sequence,owner.blocks[0]);
  if(!info.segment||info.block!==owner.blocks[0]||info.rows>(owner.rows??defaultRows)||
     (info.position>=owner.promptTokens&&info.rows>gpuDraftWindow(owner.maxDraft)+1)||
     info.position+info.rows>owner.context||(sequence===1&&info.position!==0))
    throw Error('Unexpected GPU segment, position or batch');
  return info;
}

// A negotiated boundary marker occupies one header, never a native frame.
// Bind it to the last completed sequence so ordinary MSG1/MSG2 sequence
// numbers continue unchanged when the current placement is retained.
const rebalanceTag=Buffer.from('MNR1').readUInt32LE();
function boundary(sequence) {
  const b=Buffer.alloc(16);
  b.writeUInt32LE(rebalanceTag);
  b.writeUInt32LE(sequence,4);
  return b;
}

async function decide(channel,timeout) {
  const reload=await limit(channel.rebalance(),timeout);
  if(typeof reload!=='boolean') throw Error('Invalid GPU rebalance decision');
  return reload;
}

// A registered worker reuses the authenticated site stream. A reply is sent
// only after all local workers complete the same position and sequence.
export async function startGpuListener(manifest,site,dir,open=launch,channel) {
  const pool=await localWorkers(manifest,site,dir,false,open);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const listener=channel?null:await listenChain(endpoint);
  const flow=lanes();
  let socket,reload=false;
  async function close() {
    // Closing the socket alone leaves a full queue waiting for its oldest reply.
    flow.fail(Error('GPU site listener closed'));
    if(!reload) socket?.destroy();
    await Promise.all([listener?.close(),pool.close()]);
  }
  async function session() {
    try {
      socket=channel?.socket??await listener.accept();
      const read=channel?.read??reader(socket,true);
      const hello=await limit(read(helloBytes),timeout);
      verifyGpuHello(hello,manifest,owners);
      const timing=gpuTimingEnabled();
      const detailed=timing&&process.env.MOENET_GPU_REMOTE_TIMING==='1';
      if(timing) console.error('MOENET_GPU_TIMING_ID',timingId(hello));
      await limit(pool.start(),timeout);
      await limit(send(socket,hello),timeout);
      // Receive, compute and reply overlap, each strictly in frame order. The
      // coordinator chooses how many frames are in flight. Reading stops at
      // the agreed depth, which leaves any excess to TCP flow control.
      const depth=owners[0].depth??legacyPipeline;
      const compute=pool.pipeline(flow),reply=flow.lane();
      const pending=[];
      const next=job=>limit(flow.guard(job),timeout);
      let seq=0,checked=0;
      for(;;) {
        const header=read(16,true);
        // The idle deadline starts once every earlier reply has been sent.
        await flow.guard(Promise.race([header,Promise.all(pending)]));
        const raw=await next(header);
        if(!raw) return await next(Promise.all(pending));
        if(raw.readUInt32LE()===rebalanceTag) {
          if(typeof channel?.rebalance!=='function'||seq===checked||!raw.equals(boundary(seq)))
            throw Error('Unexpected GPU rebalance marker');
          await next(Promise.all(pending));
          pending.length=0;
          checked=seq;
          reload=await decide(channel,timeout);
          if(reload) return {reload:true};
          continue;
        }
        const info=inspect(raw,++seq,boxOwners(owners,1)[0]);
        if(checked&&seq===checked+1&&info.position!==0) throw Error('GPU request must restart at zero');
        const frame=Buffer.concat([raw,await next(read(info.upBytes-16))]);
        const number=seq,arrived=detailed?performance.now():0;
        const trace=detailed?{ready:arrived,workers:[]}:undefined;
        const result=compute(frame,undefined,trace);
        pending.push(reply(async()=>{
          const response=await limit(result,timeout);
          if(response.length!==replySize(info.rows,owners[0].returnHead)) throw Error('Wrong GPU return length');
          response.writeUInt32LE(owners[0].blocks[0],8);
          // Stop before send. Its callback can overlap the return path.
          const sending=detailed?performance.now():0;
          await limit(send(socket,response),timeout);
          if(trace) console.error('MOENET_GPU_REMOTE',JSON.stringify({
            seq:number,pos:info.position,rows:info.rows,workers:trace.workers,
            replyQueueMs:milliseconds(sending-trace.ready),remoteMs:milliseconds(sending-arrived)
          }));
        }));
        if(pending.length===depth) await next(pending.shift());
      }
    } finally {await close();}
  }
  const done=session();
  done.catch(()=>{});
  return {port:listener?.port,done,close};
}

// Delivery counts are diagnostics from trusted hosts. No per-GPU
// timing or extra telemetry is sent across the WAN.
function record(owners,profile) {
  if(profile.rttMs!==0||profile.upMbps!==null||profile.downMbps!==null||profile.paths||profile.surge)
    throw Error('GPU sites require an unshaped connection');
  const workers=owners.map(({device,blocks})=>({device,blocks,calls:0,rows:0}));
  const report={profile,workers,groupPositions:[],groupRows:[],calls:0,expertCalls:0,
    upBytes:0,downBytes:0,prefillCalls:0,decodeCalls:0};
  let finished=false;
  return {
    get finished(){return finished;},
    reply({rows,position,upBytes,downBytes}) {
      report.groupRows.push(rows);
      report.groupPositions.push(position);
      report.calls++;
      report.upBytes+=upBytes;
      report.downBytes+=downBytes;
      for(const w of workers) {
        w.calls++;
        w.rows+=rows;
        report.expertCalls+=w.blocks.length;
      }
    },
    finish(row) {
      const result=finishLedger(report,row,1,true);
      finished=true;
      return result;
    }
  };
}

// With depth 1 each frame finishes before the next is admitted. A larger depth
// overlaps the local GPU, both directions of the link and the remote site. The
// legacy hello covers depths up to 8. Deeper queues require an exact match.
export async function connectGpuSite(manifest,site,dir,open=launch,channel,depth=1) {
  pipelineDepth(depth);
  if(site.owners?.[0]?.returnHead&&depth<=1) throw Error('Head return requires pipelined GPU execution');
  const advertised=site.owners?.[0]?.depth??legacyPipeline;
  if((depth>legacyPipeline||advertised>legacyPipeline)&&depth!==advertised)
    throw Error('GPU pipeline depth does not match the site handshake');
  const pool=await localWorkers(manifest,site,dir,true,open);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const hello=gpuHello(manifest,owners);
  const [remote]=boxOwners(owners,1);
  let socket,read,recorder,active=0,seq=0,checking=false,reload=false;
  const flow=lanes();
  async function close() {
    flow.fail(Error('GPU site connection closed'));
    if(!reload) socket?.destroy();
    await pool.close();
  }
  try {
    socket=channel?.socket??await dialChain(endpoint);
    read=channel?.read??reader(socket,true);
    await limit(send(socket,hello),timeout);
    const [ack]=await limit(Promise.all([read(helloBytes),pool.start()]),timeout);
    if(!ack.equals(hello)) throw Error('Wrong GPU deployment or session');
  } catch(e) {await close();throw e;}
  const local=pool.pipeline(flow),uplink=flow.lane(),downlink=flow.lane();

  // Local application timestamps. A TLS write callback does not mean the
  // peer received a packet, and a chunk can contain multiple TLS records.
  const timing=gpuTimingEnabled();
  const session=timing?timingId(hello):undefined;
  let previous;
  async function exchange(frame) {
    const started=timing?performance.now():0;
    const raw=Buffer.from(frame.subarray(0,16));
    const info=inspect(raw,++seq,owners[0]);
    info.downBytes=replySize(info.rows,owners[0].returnHead);
    if(frame.length!==info.upBytes) throw Error('Wrong GPU frame length');
    const number=seq,inFlight=active;
    // Enter every stage now, before the first await, so that all of them see
    // the frames in the same order. Keep the decoder's header for the reply.
    let begun=started,dispatched=0,flushed=0;
    const computed=local(Buffer.from(frame),timing?()=>{begun=performance.now();}:undefined);
    if(timing) computed.then(()=>{dispatched=performance.now();},()=>{});
    const sent=uplink(async()=>{
      const request=await computed;
      request.writeUInt32LE(remote.blocks[0],8);
      await send(socket,request);
      if(timing) flushed=performance.now();
      return request.length;
    });
    return downlink(async()=>{
      // A reply can overtake the local write callback, never the request.
      const bytes=await sent;
      let first,last,maxGap=0;
      const reply=await read(info.downBytes,false,timing?()=>{
        const now=performance.now();
        first??=now;
        if(last!==undefined) maxGap=Math.max(maxGap,now-last);
        last=now;
      }:undefined);
      const received=timing?performance.now():0;
      validateReply(raw,reply,info.downBytes);
      recorder.reply(info);
      if(timing) {
        const end=performance.now();
        const ms=n=>Number(n.toFixed(3));
        // Each interval has one definition at every depth. Batches in flight
        // overlap, so only cycleMs adds up to the elapsed time.
        console.error('MOENET_GPU_EXCHANGE',JSON.stringify({
          seq:number,pos:info.position,rows:info.rows,bytes,replyBytes:reply.length,
          gapMs:previous===undefined?null:ms(started-previous),workerMs:ms(dispatched-started),
          writeMs:ms(flushed-dispatched),replyMs:ms(received-flushed),
          tailMs:first===undefined?null:ms(received-first),maxGapMs:ms(maxGap),checkMs:ms(end-received),
          ...(depth>1?{depth,inFlight,queueMs:ms(begun-started),
            cycleMs:previous===undefined?null:ms(end-previous)}:{})
        }));
        previous=end;
      }
      return reply;
    });
  }
  return {
    localPipe:true,returnHead:owners[0].returnHead===true,
    depth,
    async rebalance() {
      if(typeof channel?.rebalance!=='function') throw Error('GPU rebalancing was not negotiated');
      if(checking||reload||flow.error||active||!recorder?.finished)
        throw Error('GPU rebalancing requires a completed request');
      checking=true;
      try {
        await limit(send(socket,boundary(seq)),timeout);
        reload=await decide(channel,timeout);
        recorder=undefined;
        return reload;
      } catch(e) {
        await close();
        throw e;
      } finally {checking=false;}
    },
    begin(profile) {
      if(checking||reload||flow.error||active) throw Error('GPU request still active or route unavailable');
      previous=undefined;
      if(timing) console.error('MOENET_GPU_TIMING_ID',session);
      recorder=record(owners,profile);
      return recorder;
    },
    async compute(frame) {
      if(checking||reload||flow.error||!recorder||recorder.finished||active>=depth)
        throw Error('Unexpected concurrent GPU frame');
      active++;
      try {return await limit(exchange(frame),timeout);}
      catch(e) {
        const error=flow.fail(e);
        await close();
        throw error;
      }
      finally {active--;}
    },
    close
  };
}
