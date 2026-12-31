// One bidirectional TLS session between two site supervisors. The native
// workers own no listeners, addresses or credentials. They receive frames
// only over the anonymous stdin/stdout pipes inherited from their parent.
import {createHash} from 'node:crypto';
import {stat} from 'node:fs/promises';
import {freemem} from 'node:os';
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {boxOwners,gpuHello,verifyGpuHello,helloBytes,lastBox,layerSession,validateGroups} from './chain-protocol.mjs';
import {isLayerIndex,partFiles} from './layer-files.mjs';
import {listenChain,dialChain} from './chain-tls.mjs';
import {digest,validateLayout} from './layout.mjs';
import {heartbeat} from './heartbeat.mjs';
import {header,finishLedger,replySize,segmentRowBytes} from './network.mjs';
import {lanes,legacyPipeline,pipelineDepth} from './lanes.mjs';
import {siteRelay} from './site-relay.mjs';
import {defaultRows,gpuDraftWindow} from './context.mjs';
import {limit,send} from './peer.mjs';
import {gpuModel} from './gpu-model.mjs';
import {launch,reader,validateReply} from './transport.mjs';
import {gpuTimingEnabled} from './gpu-env.mjs';
import {handoffMode,joinStages,Neighbours} from './handoff.mjs';
import {hipHelpers,hipView} from './hip-view.mjs';
import {confirmNanoAllocations,nanoMove,offersNanoSplit} from './nano-split.mjs';
import {askReport,blame,frames,isBeat,isReportFrame,measureLink,packPart,packParts,readBody,readPart,readReportHeader,reportFrame} from './run-report.mjs';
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

async function localWorkers(manifest,site,dir,box,open,recorder,expertWarmup) {
  validateGroups(site.owners,site.profile);
  const local=boxOwners(site.owners,box);
  if(!local.length||!isDeepStrictEqual(local,site.workers)) throw Error('Wrong GPU workers for this site');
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
  if(box===lastBox(site.owners)&&local.at(-1).returnHead) {
    const {tail}=gpuModel(site.profile);
    tailPath=join(dir,tail.file);
    if((await stat(tailPath)).size!==tail.bytes||
      (site.verifyShard?await site.verifyShard('tail',tailPath,tail):await digest(tailPath)===tail.sha256)!==true)
      throw Error('Wrong MXFP4 output stage');
  }
  const workers=[],ended=[];
  let closing,neighbours;
  return {
    async start() {
      // Shard verification and the peer handshake may take long enough for
      // local VRAM availability to change. Check before loading any worker.
      await site.beforeLaunch?.();
      // A worker sees only its own HIP cards. Prove which ones these are before it loads.
      const views=await Promise.all(local.map(async o=>{
        const native=site.natives?.[o.device],split=site.nanoSplits?.get(o.device);
        return native&&open===launch?blamed(o.index,()=>hipView(native,hipHelpers(nanoMove(split),split?.placements))):undefined;
      }));
      if(closing) throw Error('GPU site stopped');
      const timing=gpuTimingEnabled(),started=[];
      const nanoSplitHost=layers&&local.filter(w=>offersNanoSplit(site.natives?.[w.device])).length>=2;
      // Two native workers side by side hand their batches on through shared memory.
      const native=o=>o!==undefined&&open===launch&&site.natives?.[o.device]!==undefined;
      const mode=local.some((o,i)=>native(o)&&native(local[i+1]))?handoffMode():'pipe';
      neighbours=new Neighbours(mode,(local[0].rows??defaultRows)*segmentRowBytes,local.map(o=>o.blocks[0]));
      // Start in pipeline order, but let the two GPUs load concurrently.
      // Demand mapping avoids two simultaneous whole-file prefetches.
      for(const [i,owner] of local.entries()) {
        const [model,secondModel,thirdModel]=paths[i];
        const more=layers?{layerFiles:paths[i]}:{secondModel,thirdModel};
        started.push({ms:performance.now(),freeBytes:freemem()});
        // No await between two launches, or close() could miss a worker.
        try {workers.push(neighbours.launch(i,handoff=>open(owner,model,2,{...more,...(handoff&&native(owner)&&{handoff}),demand:local.length>1,...(site.natives?.[owner.device]&&{native:site.natives[owner.device],view:views[i]}),...(site.cards?.[owner.device]&&{card:site.cards[owner.device]}),...(tailPath&&owner===local.at(-1)&&{tailPath}),
          ...(nanoSplitHost&&{nanoSplitHost:true}),
          ...(site.nanoSplits?.has(owner.device)&&{nanoSplit:site.nanoSplits.get(owner.device)}),
          ...(recorder&&{observe:line=>recorder.line(owner.index,line)}),
          ...(process.env.MOENET_EXPERT_PROFILE&&{recorder,expertWarmup,modelSha256:manifest.modelSha256})})));}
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
      confirmNanoAllocations(site,local,workers,recorder);
      if(closing) throw Error('GPU site stopped');
      if(local.length>1&&workers.every(w=>w.join)) {
        const paths=await joinStages(workers,mode);
        for(const [i,path] of paths.entries()) if(path) recorder?.gpu(local[i].index,{handoff:path});
      }
      // Long loads can race a cache replacement. Recheck before acknowledging.
      await site.afterLaunch?.();
      if(closing) throw Error('GPU site stopped');
    },
    // One queue per GPU, so a second local GPU can serve the previous frame
    // while the first computes the next one. Order is the same on each. A worker
    // gets each frame as soon as its input is there, also while it still computes.
    // Replies are matched in order.
    pipeline(flow) {
      const queues=workers.map(()=>({send:flow.lane(),reply:flow.lane()}));
      return (frame,onStart,trace)=>{
        const rows=frame.readUInt32LE(12)&0xffff;
        let result=Promise.resolve(frame);
        for(const [i,worker] of workers.entries()) {
          const input=result,run=job=>blamed(local[i].index,job);
          const size=replySize(rows,Boolean(tailPath)&&i===workers.length-1);
          let started;
          const sent=queues[i].send(async()=>{
            const request=await input;
            started=performance.now();
            // Each IPC span can begin inside a shared GGUF file.
            request.writeUInt32LE(local[i].blocks[0],8);
            // Not if the worker before has handed the frame over already.
            if(worker.submit&&!worker.takes) await run(()=>worker.submit(request));
            return request;
          });
          result=queues[i].reply(async()=>{
            const request=await sent;
            const output=await run(()=>worker.submit?worker.receive(request,size):worker.compute(request,size));
            const end=performance.now(),before=ended[i];
            ended[i]=end;
            // The worker serves one frame at a time, so this one also waited in its pipe.
            if(before>started) started=before;
            if(i===0) onStart?.(started);
            // Charge each queue only after its input is available. A
            // downstream lane may have been reserved before then.
            if(trace) {
              trace.workers.push({index:local[i].index,queueMs:milliseconds(started-trace.ready),
                serviceMs:milliseconds(end-started),
                // Since this worker finished the batch before.
                ...(before!==undefined&&{idleMs:milliseconds(started-before)})});
              trace.ready=end;
            }
            return output;
          });
        }
        return result;
      };
    },
    close() {
      if(!closing) neighbours?.close();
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

// How often each side of a longer chain shows that it is still there.
const beat=reportFrame(frames.beat);
// A machine of a longer chain that has to stop because of another one.
export const ended=()=>Error('The other GPU site failed');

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
  // This machine's place in the chain. Only the last one owns the final layers
  // and the short reply.
  const box=site.box??1,last=box===lastBox(site.owners);
  const pool=await localWorkers(manifest,site,dir,box,open,recorder,channel?.warmup);
  const {endpoint,owners}=site;
  const timeout=endpoint.timeoutMs,tail=last&&owners[0].returnHead===true;
  const mine=boxOwners(owners,box)[0];
  // A reply carries the header that its next reader expects: the next machine's
  // first block, or the decoder's own header at the end of the chain.
  const answers=last?owners[0].blocks[0]:boxOwners(owners,box+1)[0].blocks[0];
  const framed=shared||channel?.beat===true;
  // Direct connections to the machines before and after this one. Without them
  // frames come from and go to the coordinator.
  const {before:source,after:target}=channel?.neighbours??{};
  let life,ended=false;
  const listener=channel?null:await listenChain(endpoint);
  const flow=lanes();
  let socket,reload=false,stopped=false;
  async function close() {
    // Closing the socket alone leaves a full queue waiting for its oldest reply.
    flow.fail(Error('GPU site listener closed'));
    life?.stop();
    ended=true;
    if(!reload) for(const s of [socket,source?.socket,target?.socket]) s?.destroy();
    await Promise.all([listener?.close(),pool.close()]);
  }
  async function session() {
    // The read under way, so that a failing site can stay in step with the
    // stream while it hands over its part of the report.
    let reading,tcpBefore,targetBefore;
    const meter=linkMeter(),inward=source?linkMeter():meter,onward=target?linkMeter():meter;
    // Linux ss counts packets sent by this worker. Every request gets a
    // new baseline, after warm-up and between resident requests. ss takes tens
    // of milliseconds, so it runs beside the first batch, whose reply waits for
    // it. This site sends nothing before that, so the counts are the same.
    const sampleTcp=()=>(channel.tcpCounters??tcpCounters)(socket);
    async function tcpEnd() {
      const before=await tcpBefore,now=before?await sampleTcp():null;
      const tcp=tcpSince(now,before);
      if(!legacyLinkReport||tcp) recorder.link(box,0,{...(!legacyLinkReport&&meter.fields()),...(tcp&&{tcp})});
      tcpBefore=null;
      if(source) recorder.link(box,box-1,{path:'direct',...inward.fields()});
      if(target) {
        const start=await targetBefore,end=start?await (channel.tcpCounters??tcpCounters)(target.socket):null,tcp=tcpSince(end,start);
        recorder.link(box,box+1,{path:'direct',...onward.fields(),...(tcp&&{tcp})});
      }
    }
    async function tcpStart() {
      // Older coordinators may omit the report exchange between two requests.
      if(recorder.whole) await tcpEnd();
      await recorder.restart();
      recorder.links.delete(box+'>0');
      if(channel.link&&!legacyLinkReport) recorder.link(box,0,linkFields(channel.link));
      for(const m of new Set([meter,inward,onward])) m.reset();
      tcpBefore=sampleTcp();
      const direct=l=>({path:'direct',rttMs:{start:{n:1,p50:Number(l.rttMs.toFixed(3))}}});
      if(source) recorder.link(box,box-1,direct(source));
      if(target) {
        recorder.link(box,box+1,direct(target));
        targetBefore=(channel.tcpCounters??tcpCounters)(target.socket);
      } else if(channel.relayed) recorder.link(box,box+1,{path:'relay',fallback:channel.relayed});
    }
    try {
      socket=channel?.socket??await listener.accept();
      const stream=channel?.read??reader(socket,true);
      const read=framed?(size,end,early)=>{
        const promise=stream(size,end,undefined,early);
        reading={size,promise};
        return promise;
      }:stream;
      const hello=await limit(read(helloBytes,false,framed?isReportFrame:undefined),timeout);
      if(framed&&isReportFrame(hello)) {
        const {kind,value}=readReportHeader(hello);
        if(shared&&kind===frames.ask) await answerReport(recorder,socket,read,value);
        throw Error('The coordinator stopped before the run');
      }
      verifyGpuHello(hello,manifest,owners,box);
      const listen=()=>{
        channel?.started?.();
        if(channel?.beat) life=heartbeat(socket,beat,channel.beating);
      };
      listen();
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
      // Frames come in on `input` and results leave on `output`. Everything else
      // belongs to the coordinator's connection. Without direct links all three
      // are that one connection, and each header tells what follows it.
      const input={read:source?.read??read},output={send:wire=>send(target?.socket??socket,wire)};
      if(target) target.drain().then(()=>{throw Error('GPU machine link lost');}).catch(neighbourLost);
      // Handles what the coordinator sends besides frames. Returns the end of
      // this session, if it is one.
      async function control(raw) {
        if(isReportFrame(raw)) {
          const {kind,value,length,finalPosition}=readReportHeader(raw);
          if(!shared&&kind!==frames.ping) throw Error('Unexpected run report frame');
          if(kind===frames.ask&&value===1&&channel.beat) {
            await flow.guard(answerReport(recorder,socket,read,value,()=>tcpEnd()));
            return {};
          }
          await next(Promise.all(pending));
          pending.length=0;
          if(length) await next(readBody(read,length));
          if(kind===frames.ping) await limit(send(socket,reportFrame(frames.pong,Buffer.alloc(value))),timeout);
          else {
            if(kind!==frames.ask||seq===reported) throw Error('Unexpected run report frame');
            reported=seq;
            await tcpEnd();
            await flow.guard(answerReport(recorder,socket,read,0,undefined,finalPosition));
          }
          return;
        }
        if(typeof channel?.rebalance!=='function'||seq===checked||!raw.equals(boundary(seq)))
          throw Error('Unexpected GPU rebalance marker');
        await next(Promise.all(pending));
        pending.length=0;
        if(recorder?.open) {
          await tcpEnd();
          await recorder.conclude('ended');
        }
        checked=seq;
        // Control messages follow, which have another form.
        life?.stop();
        reload=await decide(channel,timeout);
        if(reload) return {reload:true};
        listen();
      }
      async function take(raw) {
        const {format,head}=openHeader(raw),info=inspect(head,++seq,mine);
        if(checked&&seq===checked+1&&info.position!==0) throw Error('GPU request must restart at zero');
        let baseline;
        if(recorder&&info.position===0) {
          await tcpStart();
          baseline=tcpBefore;
        }
        const body=await next(input.read(wireSize(info.rows,false,format)-16));
        const traced=detailed||recorder;
        const number=seq,arrived=traced?performance.now():0;
        const frame=inward.unpack(head,body,format);
        const trace=traced?{ready:arrived,workers:[]}:undefined;
        const result=compute(frame,undefined,trace);
        pending.push(reply(async()=>{
          const response=await limit(result,timeout);
          if(response.length!==replySize(info.rows,tail)) throw Error('Wrong GPU return length');
          response.writeUInt32LE(answers,8);
          // A machine with a neighbour is told how each of its own links packs.
          const wire=onward.pack(response,channel?.onward?phaseFormats(channel.onward)[info.position<owners[0].promptTokens?'prefill':'decode']:format,tail);
          await baseline;
          // Stop before send. Its callback can overlap the return path.
          const sending=traced?performance.now():0;
          recorder?.batch({seq:number,pos:info.position,rows:info.rows,at:arrived,workers:trace.workers,
            heldMs:sending-arrived,replyQueueMs:sending-trace.ready});
          await limit(output.send(wire),timeout);
          if(detailed) console.error('MOENET_GPU_REMOTE',JSON.stringify({
            seq:number,pos:info.position,rows:info.rows,workers:trace.workers,
            replyQueueMs:milliseconds(sending-trace.ready),remoteMs:milliseconds(sending-arrived)
          }));
        }));
        if(pending.length===depth) await next(pending.shift());
      }
      // The neighbour closes first when a session ends, or when it fails. The
      // coordinator then says which of the two it was, so give it a moment.
      function neighbourLost(error) {
        const timer=setTimeout(()=>{if(!ended) flow.fail(error);},channel.graceMs??3000);
        timer.unref();
      }
      // With a neighbour before this machine, its frames come beside the
      // coordinator's control stream. The coordinator sends the next request only
      // after this site has answered everything on that stream.
      async function follow() {
        for(;;) {
          let raw;
          try {raw=await source.header();} catch { /* Lost, as at the end. */ }
          if(ended||flow.error) return;
          if(!raw) return neighbourLost(Error('GPU machine link lost'));
          source.taken();
          if(!isBeat(raw)) await take(raw);
        }
      }
      if(source) follow().catch(e=>flow.fail(e));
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
        if(channel?.beat&&isBeat(raw)) continue;
        if(((shared||channel?.beat)&&isReportFrame(raw))||raw.readUInt32LE()===rebalanceTag) {
          const end=await control(raw);
          if(!end) continue;
          return end.reload?end:undefined;
        }
        if(source) throw Error('Unexpected frame from the coordinator');
        await take(raw);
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
export const linkFields=({class:kind,reason,by,own})=>({network:{class:kind,reason,by,own:own?.class,ownReason:own?.reason}});

// The coordinator asks once, after its last reply. This site answers with its
// part and receives every site's part back.
export const reportMs=15000;
export async function answerReport(recorder,socket,read,cut=0,before,finalPosition) {
  // With `cut` another machine ended the run, maybe before this one took part.
  if(cut&&!recorder.open) recorder.begin();
  else await before?.();
  const part=await (cut?recorder.conclude('stopped',{error:ended()}):recorder.conclude('ok',{finalPosition}));
  await limit(send(socket,reportFrame(frames.part,packPart(part))),reportMs);
  const {kind,length}=await limit(nextReport(read),reportMs);
  if(kind!==frames.reports) throw Error('Expected the combined run report');
  await recorder.combine(await limit(readBody(read,length),reportMs));
}

// The next header of the report exchange, past any sign of life.
async function nextReport(read) {
  for(;;) {
    const raw=await read(16);
    if(!isBeat(raw)) return readReportHeader(raw);
  }
}

// The coordinator's half. `held` is a part that arrived unasked. The stream must
// be idle, and is unusable after an error.
export async function takePart({kind,length},read,site=1) {
  if(kind!==frames.part) throw Error('Unexpected run report frame');
  const body=await limit(readBody(read,length),reportMs);
  // Unreadable contents are the other site's problem. The stream is in step.
  try {return {part:readPart(body,site)};}
  catch {return {missing:'invalid'};}
}
async function collectReport(recorder,socket,read,held,expertFrames=false) {
  let stored=false;
  try {
    if(!held) {
      await limit(send(socket,askReport(expertFrames?recorder.part():null,expertFrames)),reportMs);
      held=await takePart(readReportHeader(await limit(read(16),reportMs)),read);
    }
    const {part,missing}=held;
    const body=packParts([recorder.part(),...(part?[part]:[])],missing?[{site:1,reason:missing}]:[]);
    await recorder.combine(body,part?[part]:[]);
    stored=true;
    await limit(send(socket,reportFrame(frames.reports,body)),reportMs);
    return {stored};
  } catch(error) {return {stored,error};}
}

// The same for a longer chain. Every machine is asked at once, and one that is
// lost does not keep the others from getting the report.
export async function gatherReports(recorder,peers,{cut=false,ms}) {
  const answers=await Promise.all(peers.map(async peer=>{
    if(!peer.shared) return {missing:'not-offered'};
    try {
      if(peer.part) return peer.part;
      if(peer.socket.destroyed) return {missing:'connection-lost',lost:true};
      return await limit(peer.collect(cut),ms);
    } catch(error) {return {missing:reasonFor(error),lost:true,error};}
  }));
  const parts=answers.flatMap(a=>a.part?[a.part]:[]);
  const missing=answers.flatMap((a,i)=>a.part?[]:[{site:peers[i].site,reason:a.missing}]);
  const body=packParts([recorder.part(),...parts],missing);
  await recorder.combine(body,parts);
  await Promise.all(peers.map(async(peer,i)=>{
    if(!peer.shared||answers[i].lost) return;
    await limit(send(peer.socket,reportFrame(frames.reports,body)),ms).catch(error=>{answers[i].error=error;});
  }));
  return answers.find(a=>a.error)?.error??(answers.some(a=>a.lost)?Error('GPU site connection lost'):undefined);
}
export const reasonFor=error=>/deadline/.test(error.message)?'timeout':'connection-lost';

// For a site that fails before its route exists. The other one may still be
// loading, so this waits only briefly.
export async function shareFailure(recorder,part,{socket,read,report,peers}) {
  if(peers?.length>1) {
    const all=peers.map((conn,i)=>remoteSite(conn,i+1));
    return limit(gatherReports(recorder,all,{cut:true,ms:4000}),9000).catch(()=>recorder.lacking('timeout'));
  }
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
    if(/^MNG[12]$/.test(raw.toString('latin1',0,4))) {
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
  const recorder=channel?.recorder;
  // Without another machine the last local worker answers the decoder.
  const {endpoint,owners}=site,boxes=lastBox(owners),chain=boxes>1,alone=boxes===0;
  // One machine shares its fields with the channel, as it always did.
  const conns=channel?.peers??(alone?[]:[{...channel,report:channel?.report?.peer===true}]);
  if(conns.length!==boxes) throw Error('Expected one connection per GPU machine');
  const pool=await localWorkers(manifest,site,dir,0,open,recorder,recorder?.options?.warmup);
  const timeout=endpoint.timeoutMs;
  const hello=gpuHello(manifest,owners);
  const direct=i=>owners[0].hops?.[i]==='direct';
  let peers=[],ledger,halted=false,active=0,seq=0,checking=false,reload=false;
  const flow=lanes();
  const reporting=()=>peers.some(p=>p.part);
  async function close() {
    flow.fail(Error('GPU site connection closed'));
    for(const p of peers) {
      p.life?.stop();
      if(!reload) p.socket.destroy();
    }
    await pool.close();
  }
  try {
    if(!alone&&!conns[0].socket) {
      const socket=await dialChain(endpoint);
      conns[0]={...conns[0],socket,read:reader(socket,true)};
    }
    peers=conns.map((conn,i)=>remoteSite(conn,i+1,{recorder,first:boxOwners(owners,i+1)[0].blocks[0],tail:i+1===boxes&&owners[0].returnHead===true}));
    const hellos=peers.map(p=>chain?gpuHello(manifest,owners,p.site,hello.subarray(8,24)):hello);
    if(chain) for(const p of peers) p.socket.once('close',()=>flow.fail(Error('GPU site connection lost')));
    // Every machine loads at the same time.
    await Promise.all(peers.map((p,i)=>limit(send(p.socket,hellos[i]),timeout)));
    for(const p of peers) p.listen();
    const acks=Promise.all([...peers.map(p=>p.receive(helloBytes)),pool.start()]);
    const got=await limit(chain?flow.guard(acks):acks,timeout);
    if(hellos.some((h,i)=>!got[i].equals(h))) throw Error('Wrong GPU deployment or session');
    for(const p of peers) {
      if(recorder&&p.link) recorder.link(0,p.site,linkFields(p.link));
      if(p.shared) await p.linkTimes('start',{bytes:(owners[0].rows??defaultRows)*segmentRowBytes});
    }
  } catch(e) {
    if(recorder&&(chain||reporting())) {
      await recorder.conclude('failed',{error:e});
      flow.fail(e);
      await limit(chain?gatherReports(recorder,peers,{cut:true,ms:4000}):collectReport(recorder,peers[0].socket,peers[0].read,peers[0].part),chain?9000:5000).catch(()=>{});
    }
    await close();
    throw e;
  }
  const local=pool.pipeline(flow);
  const relay=alone?finished:siteRelay(flow,peers);
  // The reply carries the header of its last worker. The decoder expects its own.
  async function finished(computed,{raw}) {
    const reply=await computed;
    raw.copy(reply);
    return {reply,received:timed?performance.now():0,maxGap:0,bytes:0};
  }

  // Local application timestamps. A TLS write callback does not mean the
  // peer received a packet, and a chunk can contain multiple TLS records.
  const timing=gpuTimingEnabled();
  const session=timing?timingId(hello):undefined;
  const timed=timing||recorder;
  let previous;
  async function exchange(frame) {
    const started=timed?performance.now():0;
    const raw=Buffer.from(frame.subarray(0,16));
    const info=inspect(raw,++seq,owners[0]);
    info.downBytes=replySize(info.rows,owners[0].returnHead);
    if(frame.length!==info.upBytes) throw Error('Wrong GPU frame length');
    const number=seq,inFlight=active;
    // Capture the phase per frame before concurrent sends and replies.
    const phase=info.position<owners[0].promptTokens?'prefill':'decode';
    // Enter every stage now, before the first await, so that all of them see
    // the frames in the same order. Keep the decoder's header for the reply.
    let begun=started,dispatched=0,flushed=0,sentBytes=0,receivedBytes=0;
    const trace=recorder?{ready:started,workers:[]}:undefined;
    const computed=local(Buffer.from(frame),timed?at=>{begun=at;}:undefined,trace);
    if(timed) computed.then(()=>{
      dispatched=performance.now();
      if(alone) flushed=dispatched;
    },()=>{});
    // Sends a whole batch to one machine.
    const submit=(peer,batch)=>peer.uplink(async()=>{
      const request=await batch;
      // On a Linux coordinator the baseline runs alongside the first local
      // block. Never let its first network write race that snapshot.
      if(peer.tcpBefore&&info.position===0) await peer.tcpBefore;
      request.writeUInt32LE(peer.first,8);
      const wire=peer.meter.pack(request,peer.format[phase]);
      await send(peer.socket,wire);
      if(timed&&peer===peers[0]) flushed=performance.now();
      sentBytes+=wire.length;
    });
    // Takes one machine's reply. A machine before the last one addresses it to
    // the next. With one format on both links the bytes go on as they arrive.
    const collect=(peer,next,sent)=>peer.downlink(async()=>{
      // A reply can overtake the local write callback, never the request.
      await sent;
      const tail=!next&&owners[0].returnHead,wireFormat=peer.format[phase];
      const wanted=Buffer.from(raw);
      if(next) wanted.writeUInt32LE(next.first,8);
      const size=wireSize(info.rows,tail,wireFormat);
      const direct=next&&next.format[phase]===wireFormat&&!channel?.wholeFrames;
      if(direct&&info.position===0) await next.tcpBefore;
      // A wrong format can mean a shorter frame. Reject it at the header
      // instead of waiting for bytes a resident worker will never send.
      function replyHeader(bytes) {
        const {format:returned,head}=openHeader(bytes.subarray(0,16));
        if(returned!==wireFormat) throw Error('Wrong link format in a reply');
        if(!head.equals(wanted)) throw Error('Wrong expert reply or sequence');
        return head;
      }
      let first,last,maxGap=0,checked;
      const answer=await peer.receive(size,{
        onChunk:timed&&!next?()=>{
          const now=performance.now();
          first??=now;
          if(last!==undefined) maxGap=Math.max(maxGap,now-last);
          last=now;
        }:undefined,
        check:bytes=>{checked=replyHeader(bytes);},
        pass:direct?next.forward(size):undefined
      });
      receivedBytes+=answer.length;
      if(direct) {
        await next.flushed;
        sentBytes+=answer.length;
        peer.meter.count(wireFormat,{receivedBytes:answer.length});
        next.meter.count(wireFormat,{sentBytes:answer.length});
        return;
      }
      const received=timed?performance.now():0;
      const reply=peer.meter.unpack(checked??replyHeader(answer),answer.subarray(16),wireFormat,tail);
      validateReply(wanted,reply,replySize(info.rows,tail));
      return {reply,received,first,maxGap,bytes:answer.length};
    });
    const {reply,received,first,maxGap,bytes:replyBytes}=await relay(computed,{raw,submit,collect,direct,
      passthrough:(peer,next)=>next.format[phase]===peer.format[phase]&&!channel?.wholeFrames});
    ledger.reply({...info,upBytes:sentBytes,downBytes:receivedBytes});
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
        seq:number,pos:info.position,rows:info.rows,bytes:alone?0:wireSize(info.rows,false,peers[0].format[phase]),replyBytes,...times}));
      recorder?.batch({seq:number,pos:info.position,rows:info.rows,at:started,workers:trace.workers,
        ...times,localMs:times.workerMs,inFlight});
      previous=end;
    }
    return reply;
  }
  return {
    // Frames already sent still finish. No new one is accepted.
    halt() {halted=true;},
    // Collects the other sites' parts after the last reply, then hands every
    // part to all sites. Returns why one is missing, or null.
    async report(recorder,ms=2*reportMs) {
      for(const p of peers) recorder.link(0,p.site,p.meter.fields());
      if(!peers.some(p=>p.shared)) return 'not-offered';
      const until=performance.now()+ms;
      checking=true;
      try {
        while(active&&!flow.error&&performance.now()<until) await new Promise(r=>setTimeout(r,10));
        if(chain) {
          const cut=Boolean(flow.error||active||halted||reporting());
          if(!cut) for(const p of peers) if(p.shared) await limit(p.linkTimes('end',{small:3}),ms).catch(e=>{flow.fail(e);});
          const error=await gatherReports(recorder,peers,{cut:cut||Boolean(flow.error),ms:Math.max(1000,(until-performance.now())/2)});
          // One lost machine or one stream out of step ends the session.
          if(error||cut) flow.fail(error??Error('GPU run stopped'));
          return null;
        }
        const [peer]=peers;
        if(!peer.part) {
          if(flow.error||active) return 'connection-lost';
          await limit(peer.linkTimes('end',{small:3}),ms);
        }
        const {stored,error}=await limit(collectReport(recorder,peer.socket,peer.read,peer.part,peer.expertFrames),Math.max(1000,until-performance.now()));
        peer.part=undefined;
        // Bytes may be missing or left over, so the stream cannot be reused.
        if(error) flow.fail(error);
        return stored?null:reasonFor(error);
      } catch(error) {
        flow.fail(error);
        return reasonFor(error);
      } finally {checking=false;}
    },
    localPipe:true,returnHead:owners[0].returnHead===true,
    // Every value was checked when it arrived here or by the worker that computed it.
    verified:true,
    depth,
    async rebalance() {
      if(typeof channel?.rebalance!=='function') throw Error('GPU rebalancing was not negotiated');
      if(checking||reload||flow.error||active||!ledger?.finished)
        throw Error('GPU rebalancing requires a completed request');
      checking=true;
      try {
        await Promise.all(peers.map((p,i)=>direct(i)&&limit(p.settle(),timeout)));
        for(const p of peers) p.life?.stop();
        await Promise.all(peers.map(p=>limit(send(p.socket,boundary(seq)),timeout)));
        reload=await decide(channel,timeout);
        ledger=undefined;
        if(!reload) {
          for(const p of peers) p.listen();
          // The next request reaches this machine through its neighbour, maybe
          // sooner than the decision. Wait until it has taken the decision in.
          await Promise.all(peers.map((p,i)=>direct(i-1)&&limit(p.settle(true),timeout)));
        }
        return reload;
      } catch(e) {
        await close();
        throw e;
      } finally {checking=false;}
    },
    // The format of the next request, or one per machine. Every frame names its own.
    useFormat(names) {
      if(active) throw Error('GPU request still active or route unavailable');
      const list=Array.isArray(names)?names:peers.map(()=>names);
      if(list.length!==peers.length) throw Error('Expected one link format per GPU machine');
      for(const [i,p] of peers.entries()) p.format=phaseFormats(list[i]);
    },
    begin(profile) {
      if(checking||reload||flow.error||active) throw Error('GPU request still active or route unavailable');
      previous=undefined;
      if(timing) console.error('MOENET_GPU_TIMING_ID',session);
      ledger=record(owners,profile);
      for(const p of peers) p.meter.reset();
      for(const [i,p] of peers.entries()) if(direct(i)) p.watch(e=>flow.fail(e));
      recorder?.begin();
      for(const p of peers) {
        p.tcpBefore=p.shared&&(process.platform==='linux'||p.tcpCounters)?p.sampleTcp():null;
        if(p.shared) recorder.link(0,p.site,{tcp:null,rttMs:{end:null}});
      }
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
        // A failed site waits for the combined report, and so do the other
        // machines of a chain. The caller closes the route.
        if(!reporting()&&!(chain&&recorder)) await close();
        throw error;
      }
      finally {active--;}
    },
    close
  };
}

// The coordinator's end of one connection. A machine before the last one sends
// its reply to the next through here.
const relayQueue=256*1024;
function remoteSite(conn,site,{recorder,first,tail=false}={}) {
  const {socket,read,link,tcpCounters:counters,beating}=conn;
  const shared=conn.report===true,framed=shared||conn.beat===true;
  const meter=linkMeter();
  // The read under way, and the bytes that a started frame still needs.
  let reading,owed=0,frozen=false,held;
  // The next header, also when `watch` already waits for it.
  const head=()=>{const promise=held??read(16);held=undefined;return promise;};
  const peer={
    site,socket,read,link,first,shared,meter,expertFrames:conn.expertFrames===true,tcpCounters:counters,format:phaseFormats(conn.linkFormat),
    flushed:Promise.resolve(),
    sampleTcp:()=>(counters??tcpCounters)(socket),
    listen() {if(conn.beat) peer.life=heartbeat(socket,beat,{...beating,idle:()=>owed===0});},
    // One frame of a known size, past any sign of life. A failed site sends its
    // part of the report instead.
    async receive(size,{onChunk,check,pass}={}) {
      for(;;) {
        const promise=read(size,false,onChunk,framed||check?bytes=>{
          if(framed&&isReportFrame(bytes)) return true;
          check?.(bytes);
          return false;
        }:undefined,pass);
        reading={size,promise};
        const bytes=await promise;
        reading=undefined;
        if(!framed||!isReportFrame(bytes)) return bytes;
        if(conn.beat&&isBeat(bytes)) continue;
        peer.part=await takePart(readReportHeader(bytes),read,site);
        throw Error('The other GPU site failed');
      }
    },
    // Hands on a frame of `size` bytes in pieces. It waits while the socket holds
    // more than a small queue, so a slow link also slows the machine before it.
    forward(size) {
      let failed=false;
      return async piece=>{
        if(frozen||failed) return;
        if(owed===0) owed=size;
        const written=send(socket,piece);
        owed-=piece.length;
        // A downstream write failure belongs to this link. Always drain the
        // upstream frame so its healthy sender can still exchange the report.
        // The caller awaits flushed after the read and propagates that failure.
        peer.flushed=Promise.all([peer.flushed,written]).then(()=>{});
        const settled=peer.flushed.catch(()=>{failed=true;});
        if(socket.writableLength>relayQueue) await settled;
      };
    },
    // The run report's own frames. They need an idle route.
    async ask(kind,body,value) {
      await limit(send(socket,reportFrame(kind,body,value)),reportMs);
      return limit(nextReport(head),reportMs);
    },
    // A machine that answers to its neighbour says nothing here during a request,
    // unless it fails.
    watch(failed) {
      const waiting=held??=read(16);
      waiting.then(async raw=>{
        if(held!==waiting) return;
        held=undefined;
        if(isBeat(raw)) return peer.watch(failed);
        if(framed&&isReportFrame(raw)) peer.part=await takePart(readReportHeader(raw),read,site);
        throw Error('The other GPU site failed');
      }).catch(e=>{if(held!==waiting) failed(e);});
      waiting.catch(failed);
    },
    // Both directions of the control stream are empty afterwards.
    async settle(always=false) {
      if(!always&&!held) return;
      const {kind,length}=await peer.ask(frames.ping);
      if(kind!==frames.pong||length) throw Error('Wrong run report answer');
    },
    async linkTimes(when,counts) {
      const {rttMs,...rest}=await measureLink(async(up,down)=>{
        const {kind,length}=await peer.ask(frames.ping,Buffer.alloc(up),down);
        if(kind!==frames.pong||length!==down) throw Error('Wrong run report answer');
        await limit(readBody(read,length),reportMs);
      },counts);
      const tcp=when==='end'&&peer.tcpBefore?tcpSince(await peer.sampleTcp(),await peer.tcpBefore):null;
      recorder.link(0,site,{...(when==='start'?rest:{tcp}),rttMs:{[when]:rttMs}});
    },
    // This machine's part of the report. After a failure elsewhere (`cut`) its
    // stream can hold replies that nobody wants, and half a request that it
    // still waits for. Fill that up: the run is over, so its result is dropped.
    async collect(cut) {
      if(cut) {
        frozen=true;
        if(owed) await send(socket,Buffer.alloc(owed));
        owed=0;
      }
      await send(socket,askReport(conn.expertFrames&&!cut?recorder?.part():null,conn.expertFrames,cut&&conn.beat===true));
      for(;;) {
        const {size,promise}=reading??{size:16,promise:head()};
        reading=undefined;
        const raw=await promise;
        if(isReportFrame(raw)) {
          const head=readReportHeader(raw);
          if(head.kind===frames.beat) continue;
          if(head.kind===frames.pong) await readBody(read,head.length);
          else return takePart(head,read,site);
        } else if(!cut) throw Error('Expected a run report frame');
        else if(size===16) {
          if(/^MNG[12]$/.test(raw.toString('latin1',0,4))) await read(helloBytes-16);
          else {
            const {format,head}=openHeader(raw);
            // Only the last machine sends the short form.
            const {rows}=header(head,head.readUInt32LE(4),head.readUInt32LE(8));
            await read(wireSize(rows,tail,format)-16);
          }
        }
      }
    }
  };
  return peer;
}
