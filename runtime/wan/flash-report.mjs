// The run report of a Flash request between two enrolled sites. The recorder, the
// parts, their checks and the frames are Nano's. This is only the Flash session's
// side of it: what to record, and how to exchange it after success or failure.
import {performance} from 'node:perf_hooks';
import {frames,maxEcho,measureLink,packPart,publicError,readBody,readReportHeader,reportFrame,reportRounds,round} from './run-report.mjs';
import {answerReport,collectReport,ended,linkFields,reasonFor,reportMs,takePart} from './gpu-site.mjs';
import {RunSampler,sampledCards,tcpCounters,tcpSince} from './run-sampler.mjs';
import {farewell,isFarewell} from './flash-enrolled.mjs';
import {limit,send} from './peer.mjs';

// After a failure the other site can hang too, so nobody waits long for it.
const failedMs=5000,closingMs=60000;
const cardIndex=(plan,id)=>plan.devices.findIndex(d=>d.id===id);

// Everything about this site that doesn't change between requests.
export function describeFlash(recorder,{config,plan,session,manifest,local,workers,gpus,stages,loadMs,paths=[]}) {
  recorder.set({profile:'flash-mxfp4',context:session.context,rows:session.rows,pipeline:session.pipeline,draftMode:'fixed',
    policy:'fixed-'+session.mtpDepth,maxDraft:session.rollback,returnMode:'head',layerCounts:plan.layerCounts,
    ...(config.coordinator&&{outputCap:config.outputTokens})});
  recorder.software={modelSha256:session.manifestSha256,headSha256:manifest.mtp?.sha256};
  const cards=local.map((d,i)=>{
    const index=cardIndex(plan,d.id),w=workers.find(w=>w.id===d.deviceId),g=gpus.find(g=>g.id===d.deviceId);
    const {memory,pid}=stages[i],{peer}=memory,move=plan.expertMoves.find(m=>m.from===d.id);
    recorder.gpu(index,{device:d.deviceId,name:g.name,backend:w.backend,path:w.path,experts:w.experts,arch:w.arch,driver:w.driver,
      firstLayer:d.firstLayer,lastLayer:d.lastLayer,layers:d.lastLayer-d.firstLayer+1,totalBytes:g.totalBytes,freeAtLaunchBytes:g.freeBytes,
      handoff:paths[i],
      weightBytes:memory.weights,stateBytes:memory.cache,scratchBytes:memory.scratch,loadMs:loadMs[i],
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

// Both sites call this when the handshake is over, before the first frame.
export async function beginReport(path,recorder,links,{coordinator,batchBytes,sockets=tcpCounters}) {
  Object.assign(links,{recorder,control:path});
  const [from,to]=coordinator?[0,1]:[1,0];
  recorder.peer=path.shared;
  recorder.links.clear();
  recorder.link(from,to,linkFields(path.link));
  let before=null;
  if(!coordinator) before=await sockets(path.socket);
  else if(path.shared) {
    // The exchange stays out of the request: the decoder waits until it is done.
    const {rttMs,...rest}=await measureLink((up,down)=>ping(path,up,down),{small:5,large:2,bytes:Math.min(batchBytes,maxEcho)});
    recorder.link(from,to,{...rest,rttMs:{start:rttMs}});
  }
  recorder.begin();
  path.request={links,from,to,format:links.format,
    async measured() {
      const {packMs=0,unpackMs=0,...bytes}=links.traffic??{};
      const tcp=before?tcpSince(await sockets(path.socket),before):null;
      recorder.link(from,to,{format:links.format,...bytes,packMs:Number(packMs.toFixed(3)),unpackMs:Number(unpackMs.toFixed(3)),...(tcp&&{tcp})});
    }};
}

async function collect(path,recorder,cut) {
  path.freeze();
  // A worker that failed has sent its part unasked.
  let held=path.part&&await path.part;
  if(!held) {
    await send(path.socket,reportFrame(frames.ask,undefined,Number(cut)));
    held=await takePart(readReportHeader(await path.control()),path.raw);
  }
  const {stored,error}=await collectReport(recorder,path.socket,path.raw,held);
  if(!stored) throw error;
}

// The coordinator after a complete request. A report never fails the request.
export async function shareReport(path,recorder,{report,times,coordinator}) {
  try {
    await path.request.measured();
    recorder.set({promptTokens:report.promptTokens});
    await recorder.conclude('ok',{rounds:reportRounds(report.steps),result:{promptTokens:report.promptTokens,outputTokens:report.generatedTokens,
      stop:report.stop,firstTokenMs:report.firstTokenMs,wallMs:report.wallMs,hashMs:report.hashMs,
      ...Object.fromEntries(Object.entries(times).map(([k,v])=>[k,round(v)])),
      warmupMs:coordinator?.warmupMs,checkpoints:report.prefixes?.length,upBytes:path.request.links.traffic.sentBytes,downBytes:path.request.links.traffic.receivedBytes}});
    if(!path.shared) return;
    path.freeze();
    const {rttMs}=await limit(measureLink(()=>ping(path),{small:3}),reportMs);
    recorder.link(0,1,{rttMs:{end:rttMs}});
    await limit(collect(path,recorder,false),2*reportMs);
  } catch(error) {await missing(recorder,error);}
}
const missing=async(recorder,error)=>{
  if(recorder.waiting) await recorder.lacking(reasonFor(error));
};

// What each site calls the end of a request that failed.
async function conclude(path,recorder,error,at) {
  // A lost link also ends the decoder, whose own message would hide the reason.
  if(path.part) error=ended();
  else if(path.signal.aborted&&!error.farewell&&!/^GPU run stopped/.test(error.message)) error=path.signal.reason;
  await path.request?.measured();
  return recorder.conclude(publicError(error).reason==='stopped'?'stopped':'failed',{error,at});
}

// The coordinator after a failure, before it says why it closes the connection.
export async function shareFailure(path,recorder,error) {
  if(!recorder.open) return;
  const at=recorder.options.promptTokens===undefined&&recorder.batches.length?'prompt':undefined;
  await conclude(path,recorder,error,at);
  if(!recorder.waiting) return;
  try {await limit(collect(path,recorder,true),failedMs);} catch(e) {await missing(recorder,e);}
}

// A request that failed before the worker took part in it.
export async function failedAlone(recorder,error) {
  recorder.peer=false;
  await recorder.conclude('failed',{error});
}

// The worker after its last reply. The coordinator asks when its decoder is closed.
export async function answerFlash(path,recorder) {
  const {measured}=path.request;
  if(!path.shared) {
    await measured();
    await recorder.conclude('ok');
    return;
  }
  path.reporting=true;
  try {
    const raw=await limit(path.read(16,true),closingMs);
    if(!raw) throw Error('The connection ended before the report');
    if(readReportHeader(raw).kind!==frames.ask) throw Error('Unexpected run report frame');
    await answerReport(recorder,path.socket,path.raw,0,measured);
  } catch(error) {
    if(error.cut) await answerCut(path,recorder);
    else if(recorder.open) await conclude(path,recorder,error);
    await missing(recorder,error);
  }
}

async function answerCut(path,recorder) {
  path.freeze();
  await limit(answerReport(recorder,path.socket,path.raw,1,path.request.measured),failedMs).catch(e=>missing(recorder,e));
  // The reason follows.
  const raw=await limit(path.control(),failedMs).catch(()=>{});
  return raw&&isFarewell(raw)?farewell(raw):undefined;
}

// The worker after a failure on either site. Returns what to tell the operator.
export async function reportFailure(path,recorder,error) {
  if(!recorder.open) return error;
  path.reporting=true;
  if(error.cut) return await answerCut(path,recorder)??error;
  const part=await conclude(path,recorder,error);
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
