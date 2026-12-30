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
import {blame,frames,isReportFrame,measureLink,packPart,packParts,readBody,readPart,readReportHeader,reportFrame} from './run-report.mjs';
import {phaseFormats,linkMeter,openHeader,wireSize} from './link-format.mjs';
import {tcpCounters,tcpSince} from './run-sampler.mjs';

// The hello includes a fresh nonce. Both operators can match their local
// logs after the run. Registered sites can also exchange a run report between
// requests. No timing ever travels inside or alongside a model frame.
const timingId=hello=>createHash('sha256').update(hello).digest('hex').slice(0,32);
const milliseconds=n=>Number(n.toFixed(3));

// Runs a job of one local GPU worker and names that worker if it fails.
async function blamed(worker,job) {
  try {return await job();}
  catch(e) {throw blame(e,worker);}
}

async function localWorkers(manifest,site,dir,windows,open,recorder) {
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
  const workers=[],ended=[];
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
        started.push({ms:performance.now(),freeBytes:freemem()});
        // No await between two launches, or close() could miss a worker.
        try {workers.push(open(owner,model,2,{...more,demand:local.length>1,...(site.natives?.[owner.device]&&{native:site.natives[owner.device]}),...(site.cards?.[owner.device]&&{card:site.cards[owner.device]}),...(tailPath&&owner===local.at(-1)&&{tailPath}),
          ...(recorder&&{observe:line=>recorder.line(owner.index,line)})}));}
        catch(e) {throw blame(e,owner.index);}
        recorder?.process(workers.at(-1).pid);
      }
      await Promise.all(workers.map(async(worker,i)=>{
        await blamed(local[i].index,()=>worker.ready());
        if(closing) throw Error('GPU site stopped');
        recorder?.gpu(local[i].index,{loadMs:milliseconds(performance.now()-started[i].ms)});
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
            const compute=()=>blamed(local[i].index,()=>worker.compute(request,size));
            if(!trace) return compute();
            // Charge each queue only after its input is available. A
            // downstream lane may have been reserved before then.
            const started=performance.now();
            const output=await compute();
            const end=performance.now();
            trace.workers.push({index:local[i].index,queueMs:milliseconds(started-trace.ready),
              serviceMs:milliseconds(end-started),
              // Since this worker finished the batch before.
              ...(ended[i]!==undefined&&{idleMs:milliseconds(started-ended[i])})});
            ended[i]=end;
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
  const recorder=channel?.recorder,shared=recorder&&channel.report?.peer===true;
  // Coordinators predating link negotiation can only echo the TCP counters.
  // Send the common schema so the worker can still verify its entire part.
  const legacyLinkReport=shared&&channel.legacyLinkReport===true;
  const pool=await localWorkers(manifest,site,dir,false,open,recorder);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const listener=channel?null:await listenChain(endpoint);
  const flow=lanes();
  let socket,reload=false,stopped=false;
  async function close() {
    // Closing the socket alone leaves a full queue waiting for its oldest reply.
    flow.fail(Error('GPU site listener closed'));
    if(!reload) socket?.destroy();
    await Promise.all([listener?.close(),pool.close()]);
  }
  async function session() {
    // The read under way, so that a failing site can stay in step with the
    // stream while it hands over its part of the report.
    let reading,tcpBefore;
    const meter=linkMeter();
    // Linux ss counts packets sent by the worker (site 1). Every request gets a
    // new baseline, after warm-up and between resident requests. ss takes tens
    // of milliseconds, so it runs beside the first batch, whose reply waits for
    // it. This site sends nothing before that, so the counts are the same.
    const sampleTcp=()=>(channel.tcpCounters??tcpCounters)(socket);
    async function tcpEnd() {
      const before=await tcpBefore,now=before?await sampleTcp():null;
      const tcp=tcpSince(now,before);
      if(!legacyLinkReport||tcp) recorder.link(1,0,{...(!legacyLinkReport&&meter.fields()),...(tcp&&{tcp})});
      tcpBefore=null;
    }
    async function tcpStart() {
      // Older coordinators may omit the report exchange between two requests.
      if(recorder.whole) await tcpEnd();
      await recorder.restart();
      recorder.links.delete('1>0');
      if(channel.link&&!legacyLinkReport) recorder.link(1,0,linkFields(channel.link));
      meter.reset();
      tcpBefore=sampleTcp();
    }
    try {
      socket=channel?.socket??await listener.accept();
      const stream=channel?.read??reader(socket,true);
      const read=shared?(size,end,early)=>{
        const promise=stream(size,end,undefined,early);
        reading={size,promise};
        return promise;
      }:stream;
      const hello=await limit(read(helloBytes,false,shared?isReportFrame:undefined),timeout);
      if(shared&&isReportFrame(hello)) {
        if(readReportHeader(hello).kind===frames.ask) await answerReport(recorder,socket,read);
        throw Error('The coordinator stopped before the run');
      }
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
      let seq=0,checked=0,reported=0;
      for(;;) {
        const header=read(16,true);
        // The idle deadline starts once every earlier reply has been sent.
        await flow.guard(Promise.race([header,Promise.all(pending)]));
        const raw=await next(header);
        if(!raw) {
          await next(Promise.all(pending));
          // An older coordinator says nothing at the end of a request, so for it
          // a lost connection looks like a normal end.
          if(recorder?.open) {
            const error=shared?Error('The connection ended before the report'):undefined;
            await tcpEnd();
            await recorder.conclude(shared?'failed':'ended',{error});
            if(error) throw error;
          }
          return;
        }
        if(shared&&isReportFrame(raw)) {
          const {kind,value,length}=readReportHeader(raw);
          await next(Promise.all(pending));
          pending.length=0;
          if(length) await next(readBody(read,length));
          if(kind===frames.ping) await limit(send(socket,reportFrame(frames.pong,Buffer.alloc(value))),timeout);
          else {
            if(kind!==frames.ask||seq===reported) throw Error('Unexpected run report frame');
            reported=seq;
            await tcpEnd();
            await flow.guard(answerReport(recorder,socket,read));
          }
          continue;
        }
        if(raw.readUInt32LE()===rebalanceTag) {
          if(typeof channel?.rebalance!=='function'||seq===checked||!raw.equals(boundary(seq)))
            throw Error('Unexpected GPU rebalance marker');
          await next(Promise.all(pending));
          pending.length=0;
          if(recorder?.open) {
            await tcpEnd();
            await recorder.conclude('ended');
          }
          checked=seq;
          reload=await decide(channel,timeout);
          if(reload) return {reload:true};
          continue;
        }
        const {format,head}=openHeader(raw),info=inspect(head,++seq,boxOwners(owners,1)[0]);
        if(checked&&seq===checked+1&&info.position!==0) throw Error('GPU request must restart at zero');
        let baseline;
        if(recorder&&info.position===0) {
          await tcpStart();
          baseline=tcpBefore;
        }
        const body=await next(read(wireSize(info.rows,false,format)-16));
        const traced=detailed||recorder;
        const number=seq,arrived=traced?performance.now():0;
        const frame=meter.unpack(head,body,format);
        const trace=traced?{ready:arrived,workers:[]}:undefined;
        const result=compute(frame,undefined,trace);
        pending.push(reply(async()=>{
          const response=await limit(result,timeout);
          if(response.length!==replySize(info.rows,owners[0].returnHead)) throw Error('Wrong GPU return length');
          response.writeUInt32LE(owners[0].blocks[0],8);
          const wire=meter.pack(response,format,owners[0].returnHead);
          await baseline;
          // Stop before send. Its callback can overlap the return path.
          const sending=traced?performance.now():0;
          recorder?.batch({seq:number,pos:info.position,rows:info.rows,at:arrived,workers:trace.workers,
            heldMs:sending-arrived,replyQueueMs:sending-trace.ready});
          await limit(send(socket,wire),timeout);
          if(detailed) console.error('MOENET_GPU_REMOTE',JSON.stringify({
            seq:number,pos:info.position,rows:info.rows,workers:trace.workers,
            replyQueueMs:milliseconds(sending-trace.ready),remoteMs:milliseconds(sending-arrived)
          }));
        }));
        if(pending.length===depth) await next(pending.shift());
      }
    } catch(error) {
      if(recorder?.open) {
        await tcpEnd();
        const part=await recorder.conclude(stopped?'stopped':'failed',{error});
        // Best effort, briefly. The run has already failed on this site.
        if(shared&&reading) await limit(offerReport(recorder,part,socket,reading,channel.read),5000).catch(()=>{});
      }
      throw error;
    } finally {await close();}
  }
  const done=session();
  done.catch(()=>{});
  // Stops like a failure, so the other site still gets this site's part.
  function halt() {
    stopped=true;
    flow.fail(Error('GPU site stopped'));
  }
  return {port:listener?.port,done,close,halt};
}

// How the two sites classified their connection, for the report.
const linkFields=({class:kind,reason,by,own})=>({network:{class:kind,reason,by,own:own.class,ownReason:own.reason}});

// The coordinator asks once, after its last reply. This site answers with its
// part and receives every site's part back.
const reportMs=15000;
async function answerReport(recorder,socket,read) {
  const part=await recorder.conclude('ok');
  await limit(send(socket,reportFrame(frames.part,packPart(part))),reportMs);
  const {kind,length}=readReportHeader(await limit(read(16),reportMs));
  if(kind!==frames.reports) throw Error('Expected the combined run report');
  await recorder.combine(await limit(readBody(read,length),reportMs));
}

// The coordinator's half. `held` is a part that arrived unasked. The stream must
// be idle, and is unusable after an error.
async function takePart({kind,length},read) {
  if(kind!==frames.part) throw Error('Unexpected run report frame');
  const body=await limit(readBody(read,length),reportMs);
  // Unreadable contents are the other site's problem. The stream is in step.
  try {return {part:readPart(body,1)};}
  catch {return {missing:'invalid'};}
}
async function collectReport(recorder,socket,read,held) {
  let stored=false;
  try {
    if(!held) {
      await limit(send(socket,reportFrame(frames.ask)),reportMs);
      held=await takePart(readReportHeader(await limit(read(16),reportMs)),read);
    }
    const {part,missing}=held;
    const body=packParts([recorder.part(),...(part?[part]:[])],missing?[{site:1,reason:missing}]:[]);
    await recorder.combine(body);
    stored=true;
    await limit(send(socket,reportFrame(frames.reports,body)),reportMs);
    return {stored};
  } catch(error) {return {stored,error};}
}
const reasonFor=error=>/deadline/.test(error.message)?'timeout':'connection-lost';

// For a site that fails before its route exists. The other one may still be
// loading, so this waits only briefly.
export async function shareFailure(recorder,part,{socket,read,report}) {
  if(!report.peer) return recorder.lacking('not-offered');
  const job=recorder.role==='coordinator'?collectReport(recorder,socket,read).then(({stored,error})=>stored?null:recorder.lacking(reasonFor(error))):
    offerReport(recorder,part,socket,{size:0,promise:Promise.resolve(true)},read);
  await limit(job,5000).catch(()=>recorder.lacking('timeout'));
}

// A failed site sends its part unasked, then reads past model frames that were
// already on their way until the combined report or the end of the stream.
async function offerReport(recorder,part,socket,reading,read) {
  await send(socket,reportFrame(frames.part,packPart(part)));
  for(let next=reading;;next={size:16,promise:read(16,true)}) {
    const raw=await next.promise;
    if(!raw) return;
    if(next.size!==16) continue;
    if(raw.toString('latin1',0,4)==='MNG1') {
      await read(helloBytes-16);
      continue;
    }
    if(!isReportFrame(raw)) {
      const {format,head}=openHeader(raw);
      await read(wireSize(header(head,head.readUInt32LE(4),head.readUInt32LE(8)).rows,false,format)-16);
      continue;
    }
    const {kind,length}=readReportHeader(raw);
    const body=await readBody(read,length);
    if(kind===frames.reports) return await recorder.combine(body);
  }
}

// Delivery counts are diagnostics from trusted hosts. Timing crosses the WAN
// only in the run report, between two requests of sites that both offered it.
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
  const recorder=channel?.recorder,shared=recorder&&channel.report?.peer===true;
  const pool=await localWorkers(manifest,site,dir,true,open,recorder);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs;
  const hello=gpuHello(manifest,owners);
  const [remote]=boxOwners(owners,1);
  let socket,read,ledger,peerPart,halted=false,active=0,seq=0,checking=false,reload=false;
  let tcpBefore,format=phaseFormats(channel?.linkFormat);
  const meter=linkMeter();
  const sampleTcp=()=> (channel?.tcpCounters??tcpCounters)(socket);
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
    const [ack]=await limit(Promise.all([read(helloBytes,false,undefined,shared?isReportFrame:undefined),pool.start()]),timeout);
    if(shared&&isReportFrame(ack)) {
      peerPart=await takePart(readReportHeader(ack),read);
      throw Error('The other GPU site failed');
    }
    if(!ack.equals(hello)) throw Error('Wrong GPU deployment or session');
    if(recorder&&channel.link) recorder.link(0,1,linkFields(channel.link));
    if(shared) await linkTimes('start',{bytes:(owners[0].rows??defaultRows)*segmentRowBytes});
  } catch(e) {
    if(peerPart) {
      await recorder.conclude('failed',{error:e});
      await limit(collectReport(recorder,socket,read,peerPart),5000).catch(()=>{});
    }
    await close();
    throw e;
  }
  const local=pool.pipeline(flow),uplink=flow.lane(),downlink=flow.lane();

  // Local application timestamps. A TLS write callback does not mean the
  // peer received a packet, and a chunk can contain multiple TLS records.
  const timing=gpuTimingEnabled();
  const session=timing?timingId(hello):undefined;
  let previous;
  async function exchange(frame) {
    const timed=timing||recorder;
    const started=timed?performance.now():0;
    const raw=Buffer.from(frame.subarray(0,16));
    const info=inspect(raw,++seq,owners[0]);
    info.downBytes=replySize(info.rows,owners[0].returnHead);
    if(frame.length!==info.upBytes) throw Error('Wrong GPU frame length');
    const number=seq,inFlight=active,tail=owners[0].returnHead;
    // Capture the phase per frame before concurrent sends and replies.
    const wireFormat=info.position<owners[0].promptTokens?format.prefill:format.decode;
    // Enter every stage now, before the first await, so that all of them see
    // the frames in the same order. Keep the decoder's header for the reply.
    let begun=started,dispatched=0,flushed=0;
    const trace=recorder?{ready:started,workers:[]}:undefined;
    const computed=local(Buffer.from(frame),timed?()=>{begun=performance.now();}:undefined,trace);
    if(timed) computed.then(()=>{dispatched=performance.now();},()=>{});
    const sent=uplink(async()=>{
      const request=await computed;
      // On a Linux coordinator the baseline runs alongside the first local
      // block. Never let its first network write race that snapshot.
      if(tcpBefore&&info.position===0) await tcpBefore;
      request.writeUInt32LE(remote.blocks[0],8);
      const wire=meter.pack(request,wireFormat);
      await send(socket,wire);
      if(timed) flushed=performance.now();
      return wire.length;
    });
    return downlink(async()=>{
      // A reply can overtake the local write callback, never the request.
      const bytes=await sent;
      // A wrong format can mean a shorter frame. Reject it at the header
      // instead of waiting for bytes a resident worker will never send.
      function replyHeader(bytes) {
        const {format:returned,head}=openHeader(bytes.subarray(0,16));
        if(returned!==wireFormat) throw Error('Wrong link format in a reply');
        if(!head.equals(raw)) throw Error('Wrong expert reply or sequence');
        return head;
      }
      let first,last,maxGap=0,checked;
      const answer=await read(wireSize(info.rows,tail,wireFormat),false,timed?()=>{
        const now=performance.now();
        first??=now;
        if(last!==undefined) maxGap=Math.max(maxGap,now-last);
        last=now;
      }:undefined,bytes=>{
        if(shared&&isReportFrame(bytes)) return true;
        checked=replyHeader(bytes);
        return false;
      });
      if(shared&&isReportFrame(answer)) {
        peerPart=await takePart(readReportHeader(answer),read);
        throw Error('The other GPU site failed');
      }
      const received=timed?performance.now():0;
      const reply=meter.unpack(checked??replyHeader(answer),answer.subarray(16),wireFormat,tail);
      validateReply(raw,reply,info.downBytes);
      ledger.reply({...info,upBytes:bytes,downBytes:answer.length});
      if(timed) {
        const end=performance.now();
        const ms=milliseconds;
        // Each interval has one definition at every depth. Batches in flight
        // overlap, so only cycleMs adds up to the elapsed time.
        const times={
          gapMs:previous===undefined?null:ms(started-previous),workerMs:ms(dispatched-started),
          writeMs:ms(flushed-dispatched),replyMs:ms(received-flushed),
          tailMs:first===undefined?null:ms(received-first),maxGapMs:ms(maxGap),checkMs:ms(end-received),
          ...(depth>1?{depth,inFlight,queueMs:ms(begun-started),
            cycleMs:previous===undefined?null:ms(end-previous)}:{})
        };
        if(timing) console.error('MOENET_GPU_EXCHANGE',JSON.stringify({
          seq:number,pos:info.position,rows:info.rows,bytes,replyBytes:answer.length,...times}));
        recorder?.batch({seq:number,pos:info.position,rows:info.rows,at:started,workers:trace.workers,
          ...times,localMs:times.workerMs,inFlight});
        previous=end;
      }
      return reply;
    });
  }
  // The run report's own frames. They need an idle route.
  async function ask(kind,body,value) {
    await limit(send(socket,reportFrame(kind,body,value)),reportMs);
    return readReportHeader(await limit(read(16),reportMs));
  }
  async function linkTimes(when,counts) {
    const {rttMs,...rest}=await measureLink(async(up,down)=>{
      const {kind,length}=await ask(frames.ping,Buffer.alloc(up),down);
      if(kind!==frames.pong||length!==down) throw Error('Wrong run report answer');
      await limit(readBody(read,length),reportMs);
    },counts);
    const tcp=when==='end'&&tcpBefore?tcpSince(await sampleTcp(),await tcpBefore):null;
    recorder.link(0,1,{...(when==='start'?rest:{tcp}),rttMs:{[when]:rttMs}});
  }
  return {
    // Frames already sent still finish. No new one is accepted.
    halt() {halted=true;},
    // Collects the other site's part after the last reply, then hands every
    // part to both sites. Returns why one is missing, or null.
    async report(recorder,ms=2*reportMs) {
      recorder.link(0,1,meter.fields());
      if(!shared) return 'not-offered';
      const until=performance.now()+ms;
      checking=true;
      try {
        while(active&&!flow.error&&performance.now()<until) await new Promise(r=>setTimeout(r,10));
        if(!peerPart) {
          if(flow.error||active) return 'connection-lost';
          await limit(linkTimes('end',{small:3}),ms);
        }
        const {stored,error}=await limit(collectReport(recorder,socket,read,peerPart),Math.max(1000,until-performance.now()));
        peerPart=undefined;
        // Bytes may be missing or left over, so the stream cannot be reused.
        if(error) flow.fail(error);
        return stored?null:reasonFor(error);
      } catch(error) {
        flow.fail(error);
        return reasonFor(error);
      } finally {checking=false;}
    },
    localPipe:true,returnHead:owners[0].returnHead===true,
    depth,
    async rebalance() {
      if(typeof channel?.rebalance!=='function') throw Error('GPU rebalancing was not negotiated');
      if(checking||reload||flow.error||active||!ledger?.finished)
        throw Error('GPU rebalancing requires a completed request');
      checking=true;
      try {
        await limit(send(socket,boundary(seq)),timeout);
        reload=await decide(channel,timeout);
        ledger=undefined;
        return reload;
      } catch(e) {
        await close();
        throw e;
      } finally {checking=false;}
    },
    // The format of the next request. Every frame names its own.
    useFormat(name) {
      if(active) throw Error('GPU request still active or route unavailable');
      format=phaseFormats(name);
    },
    begin(profile) {
      if(checking||reload||flow.error||active) throw Error('GPU request still active or route unavailable');
      previous=undefined;
      if(timing) console.error('MOENET_GPU_TIMING_ID',session);
      ledger=record(owners,profile);
      meter.reset();
      recorder?.begin();
      tcpBefore=shared&&(process.platform==='linux'||channel?.tcpCounters)?sampleTcp():null;
      if(shared) recorder.link(0,1,{tcp:null,rttMs:{end:null}});
      return ledger;
    },
    async compute(frame) {
      if(halted) throw Error('GPU run stopped');
      if(checking||reload||flow.error||!ledger||ledger.finished||active>=depth)
        throw Error('Unexpected concurrent GPU frame');
      active++;
      try {return await limit(exchange(frame),timeout);}
      catch(e) {
        const error=flow.fail(e);
        // A failed site waits for the combined report. The caller closes the route.
        if(!peerPart) await close();
        throw error;
      }
      finally {active--;}
    },
    close
  };
}
