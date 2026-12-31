// The run report of a Flash request between enrolled sites. The recorder, the
// parts, their checks and the frames are Nano's. This is only the Flash session's
// side of it: what to record, and how to exchange it after success or failure.
import {performance} from 'node:perf_hooks';
import {publicMoves} from './private-experts.mjs';
import {askReport,frames,maxEcho,measureLink,packPart,publicError,readBody,readReportHeader,reportFrame,reportRounds,round} from './run-report.mjs';
import {answerReport,ended,gatherReports,linkFields,reasonFor,reportMs,takePart} from './gpu-site.mjs';
import {RunSampler,sampledCards,tcpCounters,tcpSince} from './run-sampler.mjs';
import {farewell,isFarewell} from './flash-enrolled.mjs';
import {limit,send} from './peer.mjs';
import {flashCodec} from './flash-codec.mjs';
import {measureFlashEdge} from './flash-edge-report.mjs';

// After a failure the other site can hang too, so nobody waits long for it.
const failedMs=5000,closingMs=60000;
const cardIndex=(plan,id)=>plan.devices.findIndex(d=>d.id===id);

// A physical helper can serve several independent owners. Each process
// reports a single allocation per recipient, even across multiple layers.
export function incomingFlashMemory(stages,id) {
  let weights=0,scratch=0;
  for(const {memory} of stages) for(const peer of memory.peers??(memory.peer?[memory.peer]:[])) {
    if(peer.device!==id) continue;
    weights+=peer.weights;
    scratch+=peer.scratch;
  }
  return {weights,scratch};
}

// Everything about this site that doesn't change between requests.
export function describeFlash(recorder,{config,plan,session,manifest,local,workers,gpus,stages,loadMs,handovers=[]}) {
  recorder.set({profile:'flash-mxfp4',context:session.context,rows:session.rows,pipeline:session.pipeline,draftMode:'fixed',
    policy:'fixed-'+session.mtpDepth,maxDraft:session.rollback,returnMode:'head',layerCounts:plan.layerCounts,
    ...(config.coordinator&&{outputCap:config.outputTokens})});
  recorder.software={modelSha256:session.manifestSha256,headSha256:manifest.mtp?.sha256};
  const cards=local.map((d,i)=>{
    const index=cardIndex(plan,d.id),w=workers.find(w=>w.id===d.deviceId),g=gpus.find(g=>g.id===d.deviceId);
    const {memory,pid}=stages[i],{peer}=memory,move=plan.expertMoves.find(m=>m.from===d.id);
    // The sender reports the move. As in flashAllocations, charge its
    // separate expert buffers to the card that physically holds them.
    const incoming=incomingFlashMemory(stages,d.id);
    recorder.gpu(index,{device:d.deviceId,name:g.name,backend:w.backend,path:w.path,experts:w.experts,arch:w.arch,driver:w.driver,
      firstLayer:d.firstLayer,lastLayer:d.lastLayer,layers:d.lastLayer-d.firstLayer+1,totalBytes:g.totalBytes,freeAtLaunchBytes:g.freeBytes,
      handoff:handovers[i],
      weightBytes:memory.weights+incoming.weights+(memory.border?.weights??0),stateBytes:memory.cache,
      scratchBytes:memory.scratch+incoming.scratch+(memory.border?.scratch??0),loadMs:loadMs[i],
      // A border layer stands here too, with a card of another machine.
      splits:publicMoves([...plan.expertMoves,...plan.borders??[]].filter(m=>m.from===d.id)).map(m=>({...m,to:cardIndex(plan,m.to)})),
      ...(peer&&{moved:{to:cardIndex(plan,peer.device),layer:move.layer,firstExpert:move.firstExpert,weightBytes:peer.weights,scratchBytes:peer.scratch}})});
    recorder.process(pid);
    return {index,deviceId:g.deviceId,name:g.name};
  });
  recorder.attach(new RunSampler({cards:sampledCards(cards)}));
}

// The decoder and draft model share the coordinator's first card.
export function describeDecoder(recorder,decoder,{coordinator}) {
  recorder.process(decoder.pid);
  recorder.software.decoderSha256=decoder.sha256;
  recorder.set({warmup:decoder.warmup,warmPrefix:decoder.warmupPrefix});
  recorder.gpu(0,{decoderBytes:coordinator});
}

async function ping(path,up=0,down=0) {
  await limit(send(path.socket,reportFrame(frames.ping,Buffer.alloc(up),down)),reportMs);
  const {kind,length}=readReportHeader(await limit(path.control(),reportMs));
  if(kind!==frames.pong||length!==down) throw Error('Wrong run report answer');
  await limit(readBody(path.raw,length),reportMs);
}

// Workers are waiting for FLH2 through the heartbeat-aware enrollment reader,
// which also answers report pings. Keep this one reader until the last pong:
// a worker whose input is direct will stop reading its control path during decode.
// Probe in series so the coordinator's uplink is not shared between samples.
export async function probeFlashPaths(paths,session,hops,formatOf,promptTokens) {
  for(const [i,path] of paths.entries()) {
    // Even with two direct neighbours a profiled stage needs the prompt
    // boundary. Its enrolled reader is still waiting for FLH1/FLH2.
    if(path.shared&&path.expertPrompt&&Number.isSafeInteger(promptTokens)&&promptTokens>0&&promptTokens<session.context)
      await limit(send(path.socket,reportFrame(frames.expertPrompt,undefined,promptTokens)),reportMs);
    if(!path.shared||!path.startupProbe) continue;
    if(hops?.[i-1]?.mode==='direct'&&hops?.[i]?.mode==='direct') continue;
    const bytes=Math.min(flashCodec.wireSize(session.rows,false,formatOf(path)),maxEcho);
    try {
      path.startup=await limit(measureLink((up,down)=>ping(path,up,down),{small:5,large:2,bytes}),reportMs);
      if(!(path.startup.upMbps>0&&path.startup.downMbps>0)) throw Error('Invalid Flash startup bandwidth');
    } catch(error) {
      // A pending pong cannot be mistaken for a handshake on a reused stream.
      path.socket.destroy();
      throw error;
    }
  }
}

function recordStartup(recorder,from,to,sample) {
  if(!sample) return;
  const {upMbps,downMbps,batchBytes,rttMs}=sample;
  recorder.link(from,to,{startup:{upMbps,downMbps,batchBytes},rttMs:{start:rttMs.start??rttMs}});
}

// Every site calls this when its handshakes are over, before the first frame. The
// coordinator has one path to each worker, a worker only the one to the coordinator.
export async function beginReport(paths,recorder,links,{index,sites,rows,formats,sockets=tcpCounters}) {
  Object.assign(links,{recorder,control:paths[0]});
  recorder.peer=paths.some(p=>p.shared);
  recorder.links.clear();
  // The enrolled socket remains the control channel even when all activations
  // take the peer link. Report each physical direction at its actual endpoint.
  if(index&&index+1<sites&&!links.after) recorder.link(index,index+1,{path:'relay'});
  // Standby links have only their setup RTT. They never receive bulk
  // probes or model frames, and their loss cannot abort the running chain.
  if(index) for(const {other,rttMs} of paths[0].standby??[])
    recorder.link(index,other,{path:'direct',standby:true,rttMs:{start:{n:1,p50:round(rttMs)}},sentBytes:0,receivedBytes:0});
  const direct=[],finish=[];
  await Promise.all(['before','after'].map(async direction=>{
    const peer=links[direction];
    if(!peer) return;
    const to=direction==='before'?index-1:index+1;
    const outgoing=direction==='after';
    recorder.link(index,to,{path:'direct',format:peer.format,
      ...(peer.network&&linkFields(peer.network)),
      ...(Number.isFinite(peer.rttMs)&&{rttMs:{start:peer.start??{n:1,p50:round(peer.rttMs)}}})});
    recordStartup(recorder,index,to,peer.startup);
    if(peer.measure) {
      // A separate closing sample is taken after the last activation.
      finish.push(async()=>{
        const {counts}=links.traffic[direction];
        if(counts.sentBytes||counts.receivedBytes)
          recorder.link(index,to,await measureFlashEdge(peer,{outgoing,rows,end:true,timeout:reportMs-5000}));
      });
    }
    const start=await sockets(peer.socket);
    direct.push(async()=>{
      const meter=links.traffic?.[direction],counts=meter?.counts;
      const tcp=start?tcpSince(await sockets(peer.socket),start):null;
      // Activation byte counts retain their original meaning. Share only
      // rounded border totals, never per-batch sizes, products or set IDs.
      const border=meter?.border,phases=border?.shared().map(({phase,batches,bytes})=>({phase,batches,bytes}));
      recorder.link(index,to,{sentBytes:counts?.sentBytes,receivedBytes:counts?.receivedBytes,
        ...(phases?.length&&{border:{layer:border.border.layer,side:border.side,phases,timing:links.borderTiming?.(border.side)}}),
        packMs:round(meter?.packMs??0),unpackMs:round(meter?.unpackMs??0),...(tcp&&{tcp})});
    });
  }));
  if(finish.length) links.finishEdges=()=>Promise.allSettled(finish.map(measure=>measure()));
  await Promise.all(paths.map(async(path,i)=>{
    const to=index?0:i+1,format=formats[i];
    recorder.link(index,to,linkFields(path.link));
    let before=null;
    if(index) before=await sockets(path.socket);
    else if(path.shared) {
      // Older and control-only paths keep the five classification pings.
      const {setupRtt,rttMs}=path.link;
      if(setupRtt||Number.isFinite(rttMs))
        recorder.link(index,to,{rttMs:{start:setupRtt??{n:1,p50:round(rttMs)}}});
      recordStartup(recorder,index,to,path.startup);
      path.probeBytes=Math.min(flashCodec.wireSize(rows,false,format),maxEcho);
    }
    path.measured=async()=>{
      if(index) await Promise.all(direct.map(measure=>measure()));
      const {counts,packMs=0,unpackMs=0}=links.traffic?.[i]??{};
      const tcp=before?tcpSince(await sockets(path.socket),before):null;
      recorder.link(index,to,{format,sentBytes:counts?.sentBytes,receivedBytes:counts?.receivedBytes,
        packMs:Number(packMs.toFixed(3)),unpackMs:Number(unpackMs.toFixed(3)),...(tcp&&{tcp})});
      return counts;
    };
  }));
  recorder.begin();
}

// Asks every worker for its part and gives all parts to each of them, as Nano does.
function collect(paths,recorder,cut,ms) {
  for(const p of paths) p.freeze();
  return gatherReports(recorder,paths.map(path=>({
    // A worker that failed has sent its part unasked.
    site:path.site,shared:path.shared,socket:path.socket,part:path.part,
    async collect() {
      await send(path.socket,askReport(path.expertFrames&&!cut?recorder.part():null,path.expertFrames,cut));
      return takePart(readReportHeader(await path.control()),path.raw,path.site);
    }
  })),{cut,ms});
}

// The coordinator after a complete request. A report never fails the request.
export async function shareReport(paths,recorder,{report,times,coordinator,short}) {
  try {
    const counts=await Promise.all(paths.map(p=>p.measured()));
    const bytes=key=>counts.every(c=>Number.isSafeInteger(c?.[key]))?counts.reduce((n,c)=>n+c[key],0):null;
    recorder.set({promptTokens:report.promptTokens});
    await recorder.conclude(short?'failed':'ok',{...(short&&{error:Error(short),at:'output'}),
      rounds:reportRounds(report.steps),result:{promptTokens:report.promptTokens,outputTokens:report.generatedTokens,
      stop:report.stop,firstTokenMs:report.firstTokenMs,wallMs:report.wallMs,hashMs:report.hashMs,
      ...Object.fromEntries(Object.entries(times).map(([k,v])=>[k,round(v)])),
      warmupMs:coordinator?.warmupMs,checkpoints:report.prefixes?.length,upBytes:bytes('sentBytes'),downBytes:bytes('receivedBytes')}});
    if(!recorder.waiting) return;
    await Promise.all(paths.filter(p=>p.shared).map(async path=>{
      path.freeze();
      // Without an answer here, collect() notes the reason for this site.
      // A middle worker can be using only its direct data links. A control
      // channel still reports latency but has no bulk traffic to benchmark.
      const meter=counts[path.site-1];
      const bytes=meter?.sentBytes||meter?.receivedBytes?path.probeBytes:0;
      const end=await limit(measureLink((up,down)=>ping(path,up,down),{small:3,large:2,bytes}),reportMs).catch(()=>{});
      if(end) recorder.link(0,path.site,{...end,rttMs:{end:end.rttMs}});
    }));
    await limit(collect(paths,recorder,false,reportMs),2*reportMs);
  } catch(error) {await missing(recorder,error);}
}
const missing=async(recorder,error)=>{
  if(recorder.waiting) await recorder.lacking(reasonFor(error));
};

// What each site calls the end of a request that failed.
async function conclude(paths,recorder,error,at) {
  // A lost link also ends the decoder, whose own message would hide the reason.
  const lost=paths.find(p=>p.signal.aborted);
  if(paths.some(p=>p.part)) error=ended();
  else if(lost&&!error.farewell&&!/^GPU run stopped/.test(error.message)) error=lost.signal.reason;
  await Promise.all(paths.map(p=>p.measured?.()));
  return recorder.conclude(publicError(error).reason==='stopped'?'stopped':'failed',{error,at});
}

// The coordinator after a failure, before it says why it closes the connection.
export async function shareFailure(paths,recorder,error) {
  if(!recorder.open) return;
  const at=recorder.options.promptTokens===undefined&&recorder.batches.length?'prompt':undefined;
  await conclude(paths,recorder,error,at);
  if(!recorder.waiting) return;
  try {await limit(collect(paths,recorder,true,failedMs-1000),failedMs);} catch(e) {await missing(recorder,e);}
}

// A request that failed before the worker took part in it.
export async function failedAlone(recorder,error) {
  recorder.peer=false;
  await recorder.conclude('failed',{error});
}

// The worker after its last reply. The coordinator asks when its decoder is closed.
export async function answerFlash(path,recorder,finishEdges) {
  const {measured}=path;
  if(!path.shared) {
    await measured();
    await recorder.conclude('ok');
    return;
  }
  path.reporting=true;
  try {
    const raw=await limit(path.read(16,true),closingMs);
    if(!raw) throw Error('The connection ended before the report');
    const {kind,finalPosition}=readReportHeader(raw);
    if(kind!==frames.ask) throw Error('Unexpected run report frame');
    // The coordinator asks all sites concurrently after its last RTT sample.
    // Running peer probes earlier would count that wait as coordinator latency.
    await answerReport(recorder,path.socket,path.raw,0,async()=>{
      await finishEdges?.();
      await measured();
    },finalPosition);
  } catch(error) {
    if(error.cut) await answerCut(path,recorder);
    else if(recorder.open) await conclude([path],recorder,error);
    await missing(recorder,error);
  }
}

async function answerCut(path,recorder) {
  path.freeze();
  await limit(answerReport(recorder,path.socket,path.raw,1,path.measured),failedMs).catch(e=>missing(recorder,e));
  // The reason follows.
  const raw=await limit(path.control(),failedMs).catch(()=>{});
  return raw&&isFarewell(raw)?farewell(raw):undefined;
}

// The worker after a failure on either site. Returns what to tell the operator.
export async function reportFailure(path,recorder,error) {
  if(!recorder.open) return error;
  path.reporting=true;
  if(error.cut) return await answerCut(path,recorder)??error;
  const part=await conclude([path],recorder,error);
  if(!recorder.waiting) return error;
  try {
    if(path.socket.destroyed||path.signal.aborted) throw error;
    path.freeze();
    await limit((async()=>{
      await send(path.socket,reportFrame(frames.part,packPart(part)));
      for(;;) {
        const {kind,length}=readReportHeader(await path.control());
        const body=await readBody(path.raw,length);
        if(kind===frames.reports) return recorder.combine(body);
      }
    })(),failedMs);
  } catch(e) {await missing(recorder,e);}
  return error;
}
