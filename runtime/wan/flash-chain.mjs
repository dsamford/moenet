// One authenticated, ordered route per request. The placement and TLS names
// are local policy. No commands, paths or model data arrive in the handshake.
import {createHash,randomBytes} from 'node:crypto';
import {batchRows,contextSize,gpuDraftWindow} from './context.mjs';
import {lanes,pipelineDepth,maxPipeline,stageLane} from './lanes.mjs';
import {siteRelay} from './site-relay.mjs';
import {maxBoxes} from './layer-files.mjs';
import {linkFormat,openHeader} from './link-format.mjs';
import {reader,validateReply} from './transport.mjs';
import {limit,send} from './peer.mjs';
import {isBeat,blame} from './run-report.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashAlpn} from './flash-enrolled.mjs';
import {clock,hopTrace,hopTracing} from './flash-hops.mjs';
import {flashGeometry,flashId,flashRevision,flashMaxRemote} from './flash-model.mjs';
import {expertRanges} from './flash-experts.mjs';
import {borderMeter,receive as receiveBorder,seal,sendMessage,sessionBorders,siteBorders} from './border.mjs';

const hash=value=>createHash('sha256').update(value).digest();
const digest=/^[a-f0-9]{64}$/;
const count=36;

// `formats` names one format per class of link, {wan,lan}. The class is measured
// when the sites connect, so the fingerprint covers both.
export function flashSession(plan,{manifestSha256,rows=8,pipeline=5,prefill,format='float32',formats,epoch,relay=false}={}) {
  if(plan?.model!==flashId||!plan.fits||!plan.returnHead||!plan.mtp||
     !digest.test(manifestSha256)||typeof manifestSha256!=='string'||
     !Number.isSafeInteger(epoch)||epoch<1||pipelineDepth(pipeline,rows)<2)
    throw Error('Expected a feasible Flash MTP plan, manifest, pipeline and route epoch');
  const context=contextSize(plan.context),rollback=gpuDraftWindow(plan.rollback);
  batchRows(rows,context);
  if((pipeline>maxPipeline&&prefill!==1)||(prefill!==undefined&&prefill!==1))
    throw Error('Unnegotiated Flash prefill window');
  if(formats!==undefined) format={wan:linkFormat(formats?.wan),lan:linkFormat(formats?.lan)};
  else linkFormat(format);
  if(plan.devices.length>flashMaxRemote+1) throw Error('Too many remote Flash GPUs');
  const owners=new Map(),sites=[];
  for(const d of plan.devices) {
    if(!Number.isSafeInteger(d.spareBytes)||d.spareBytes<0||
       !/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/.test(d.site)||!/^Vulkan(0|[1-9]\d{0,4})$/.test(d.deviceId))
      throw Error('Invalid Flash GPU identity or budget');
    if(sites.at(-1)?.id!==d.site) {
      if(owners.has(d.site)) throw Error('A worker site must be contiguous');
      owners.set(d.site,true);
      sites.push({id:d.site,cards:[]});
    }
    const cards=sites.at(-1).cards;
    const pooled=plan.expertMoves?.some(m=>m.pool===1&&(m.from===d.id||m.to===d.id))||
      plan.borders?.some(b=>b.from===d.id||b.to===d.id);
    cards.push({id:d.id,first:d.firstLayer,last:d.lastLayer,backend:d.worker?.backend??null,
      arch:d.worker?.arch??null,pci:d.pci??null,...(pooled&&{expertPoolV1:true,path:d.worker.path})});
  }
  if(sites.length<2||sites[0].cards.length!==1) throw Error('Expected coordinator and worker sites');
  if(typeof relay!=='boolean'||(relay&&sites.length>maxBoxes+1)) throw Error('Invalid Flash relay or too many machines');
  if(!relay&&formats!==undefined&&sites.length>2) throw Error('Only a route of two sites can measure its link. Set one "format" for a longer chain');
  // Validate every split, coverage and site-qualified device before committing.
  // Bind the actual logical IDs in exact mode. A helper's cardinality alone
  // does not distinguish two different fixed sets of equally many experts.
  const ranges=Array.from({length:count},(_,i)=>expertRanges(plan,i+1).map(r=>
    [r.device,r.set!==undefined?r.set:r.ids??r.firstExpert,r.experts]));
  const borders=sessionBorders(plan.borders,sites,format);
  if(borders&&!relay) throw Error('A border layer requires enrolled workers');
  const route={version:1,model:flashId,revision:flashRevision,manifestSha256,epoch,context,
    rows,pipeline,...(prefill===1&&{prefill}),format,rollback,mtpDepth:flashGeometry.mtpDepth,sites,ranges,...(relay&&{relay:true}),...(borders&&{borders})};
  return {...route,fingerprint:hash(JSON.stringify(route)).toString('hex')};
}

export function flashLinkSession(session,kind) {
  return typeof session.format==='string'?session:{...session,format:linkFormat(session.format[kind])};
}

// A fresh nonce traverses all sites before the coordinator sees an ACK.
// The authenticated peer at each end must agree on the edge ordinal too.
const flashProtocols=['moenet-chain/1',flashAlpn];
export async function flashHandshake(session,index,up,down,timeout=600000,read=socket=>reader(socket,true),destination) {
  const {fingerprint,...identity}=session;
  if(fingerprint!==hash(JSON.stringify(identity)).toString('hex')) throw Error('Modified Flash session');
  // Relay spokes each authenticate their own ordinal and nonce. Legacy chains
  // still carry a single nonce through every intermediate worker.
  const relay=session.relay===true,edge=relay?destination:index+1;
  if(!session.sites[index]||Boolean(up)!==(index!==0)||Boolean(down)!==(relay?index===0:index+1<session.sites.length)||
     (relay&&(!Number.isInteger(edge)||edge<1||!session.sites[edge]||(index&&edge!==index))))
    throw Error('Incorrect Flash chain endpoints');
  for(const socket of [up,down].filter(Boolean)) {
    if(!socket.authorized||!flashProtocols.includes(socket.alpnProtocol)||(relay&&socket.alpnProtocol!==flashAlpn)||socket.getProtocol()!=='TLSv1.3')
      throw Error('Flash links require authenticated chain TLS');
  }
  const readUp=up&&read(up),readDown=down&&read(down);
  const msg=(tag,edge,nonce)=>Buffer.concat([Buffer.from(tag+(relay?'2':'1')),Buffer.from([edge]),
    Buffer.from(session.fingerprint,'hex'),nonce]);
  try {
    let nonce=randomBytes(16);
    if(up) {
      const hello=await limit(readUp(53),timeout);
      nonce=hello.subarray(37);
      if(!hello.equals(msg('FLH',index,nonce))) throw Error('Flash route or manifest mismatch');
    }
    if(down) {
      await limit(send(down,msg('FLH',edge,nonce)),timeout);
      const ack=await limit(readDown(53),timeout);
      if(!ack.equals(msg('FLA',edge,nonce))) throw Error('Flash downstream route mismatch');
    }
    if(up) await limit(send(up,msg('FLA',index,nonce)),timeout);
    return {readUp,readDown,up,down};
  } catch(e) {up?.destroy(); down?.destroy(); throw e;}
}

// Canonical MSG1/MSG2 windows, strict sequence and MTP rollback to the
// accepted prefix of the last verification batch. No gaps or mid-run reset.
export function flashCursor(session) {
  let sequence=0,end=0,last=0;
  return h=>{
    if(!Buffer.isBuffer(h)||h.length!==16) throw Error('Invalid Flash frame');
    const magic=h.readUInt32LE(),wide=magic===0x3247534d,packed=h.readUInt32LE(12);
    const pos=wide?packed>>>6:packed>>>16,rows=wide?(packed&63)+1:packed&65535;
    if((!wide&&magic!==0x3147534d)||wide!==(pos>=65536)||h.readUInt32LE(8)!==3||
       h.readUInt32LE(4)!==sequence+1||rows<1||rows>session.rows||pos+rows>session.context||
       pos>end||pos<end-session.rollback||(sequence&&pos<=last))
      throw Error('Invalid Flash sequence, window or rollback');
    sequence++; last=pos; end=pos+rows;
    return {seq:sequence,pos,rows};
  };
}

function stop(seq) {
  const b=Buffer.alloc(16);
  b.write('FLE1');b.writeUInt32LE(seq,4);
  return b;
}

// The enrolled links already filter their own heartbeats. Direct links run
// Nano's peer heartbeat in both directions, including while waiting for drain.
// A heartbeat is a header, never a prefix to a frame body.
async function peerHeader(link) {
  let raw;
  do raw=await link.read(16); while(raw&&isBeat(raw));
  if(!raw) throw Error('Closed Flash peer link');
  return raw;
}

// Half-closing the native request stream must not cancel pending replies.
export const flashPipeReader=pipe=>reader({
  [Symbol.asyncIterator]:()=>pipe.iterator({destroyOnReturn:false})
},true);

// Each GPU has an independent in-order lane. The coordinator can have several
// prompt frames in flight. Only the final site normalizes the return stream.
// Intermediate sites relay the encoded reply unchanged to avoid rounding twice.
export async function serveFlashHop(session,index,links,stages,{pipe,timeout=600000}={}) {
  const {up,down,readUp,readDown,leave,relays,before,after,control,recorder}=links,source=up??pipe;
  const queues=lanes(),cursor=flashCursor(session),reply=queues.lane();
  const input=before?.read??readUp??flashPipeReader(pipe),pending=new Set();
  const inputFormat=before?.format??(up?session.format:'float32');
  // A direct hop changes only the input or output of a worker, never its
  // place in the route. Only the logical tail returns one stream.
  const last=session.relay?index===session.sites.length-1:!down;
  const peers=relays??(down?[{socket:down,read:readDown,format:session.format}]:[]);
  const relay=peers.length&&siteRelay(queues,peers);
  const meter=(site,format)=>({site,format,sentBytes:0,receivedBytes:0});
  const counters=peers.map((peer,i)=>peer.wire={...meter(index+i+1,peer.format),
    ...(peer.direct&&{direct:true,directFormat:peer.directFormat})});
  const direct={};
  if(before) direct.before=meter(index-1,before.format);
  if(after) direct.after=meter(index+1,after.format);
  // The layer that this site shares with the one before, and with the one after it. Its message
  // follows the frame on their direct link and is counted apart, here only.
  const shared=siteBorders(session,index),model='flash',request=1;
  const borders={...(shared.second&&{second:borderMeter(shared.second,'second',index-1)}),
    ...(shared.first&&{first:borderMeter(shared.first,'first',index+1)})};
  // A raw text prompt may only be tokenized after the handshake. In that
  // case there is no reliable boundary, even with expert profiling on.
  const phase=info=>links.promptTokens>0?(info.pos>=links.promptTokens?'decode':'prefill'):'unknown';
  const hops=links.hops??(hopTracing()?hopTrace():undefined);
  linkFormat(session.format);
  let frames=0,sent=0,received=0;
  // sent/received include the decoder pipe for compatibility. Count only
  // activation frames on the network here, after packing, with their 16-byte
  // headers. Excludes handshake, heartbeat, drain and TLS/TCP overhead.
  const upstream={sentBytes:0,receivedBytes:0},downstream={sentBytes:0,receivedBytes:0};
  const sentTo=direct.after??upstream,receivedFrom=direct.before??upstream;
  // A spoke with no data in one or both directions still carries control
  // messages. Losing it or a direct socket must wake outstanding reads on
  // other links. Never replay an uncertain operation against a live KV cache.
  const watched=before||after||peers.some(p=>p.direct)?
    [up,before?.socket,after?.socket,...peers.map(p=>p.socket)].filter(Boolean):[];
  const lost=()=>queues.fail(Error('Flash peer or coordinator link lost'));
  let aborted=false;
  // For the run report. Every interval is measured on this site's own clock and has
  // the meaning that it has for Nano. One meter per connection to another site.
  const now=()=>performance.now(),first=session.sites.slice(0,index).reduce((n,s)=>n+s.cards.length,0),stageEnd=[];
  const meters=links.traffic=(up?[upstream]:counters).map(counts=>({counts,packMs:0,unpackMs:0}));
  if(before) meters.before={counts:direct.before,packMs:0,unpackMs:0};
  if(after) meters.after={counts:direct.after,packMs:0,unpackMs:0};
  if(before&&borders.second) meters.before.border=borders.second;
  if(after&&borders.first) meters.after.border=borders.first;
  let previous;
  const packed=(key,format,meter,job)=>{
    const start=now(),out=job();
    if(format!=='float32') meter[key]+=now()-start;
    return out;
  };
  const abort=error=>{
    if(aborted) return;
    aborted=true;
    queues.fail(error);
    // Leave the enrollment socket open for the failure report.
    if(!up||!control?.shared) source.destroy();
    before?.socket.destroy();
    after?.socket.destroy();
    if(leave) leave(error);else for(const p of peers) p.socket.destroy();
  };
  if(control) control.abort=abort;
  // Which part of the coordinator failed, for the reason that the worker gets.
  const from=(part,job)=>job.catch(e=>{e.part??=part;throw e;});
  const wait=p=>limit(queues.guard(p),timeout);
  // A direct sender has no activation reply. Keep reading the idle direction
  // for heartbeats, coordinator release and connection loss. Apply the drain
  // deadline only once the data has finished, not to the whole generation.
  const watchStop=read=>{
    const end=read().then(raw=>{
      if(!raw||raw.toString('ascii',0,4)!=='FLE1') throw Error('Unexpected frame before Flash drain');
      return raw;
    });
    end.catch(e=>queues.fail(e));
    return end;
  };
  function exchange(output,head,info,trace) {
    const meter=peer=>meters[up?0:peers.indexOf(peer)];
    const submit=(peer,batch,previous)=>peer.uplink(async()=>{
      const result=await batch;
      const dispatched=trace.ready;
      const request=previous?.format===peer.format?result:packed('packMs',peer.format,meter(peer),()=>flashCodec.packFrame(result,info.rows,false,peer.format));
      await wait(send(peer.socket,request));
      if(peer===peers[0]) Object.assign(trace,{dispatched,flushed:now()});
      sent+=request.length;
      downstream.sentBytes+=request.length;
      peer.wire.sentBytes+=request.length;
    });
    const collect=(peer,next,written)=>peer.downlink(async()=>{
      await written;
      const header=await wait(peer.read(16)),answering=now(),ack=openHeader(header);
      if(!ack.head.equals(head)||ack.format!==peer.format) throw Error('Wrong Flash reply or order');
      const tail=!next;
      const n=flashCodec.wireSize(info.rows,tail,peer.format);
      const data=await wait(peer.read(n-16)),complete=now();
      received+=n;
      downstream.receivedBytes+=n;
      peer.wire.receivedBytes+=n;
      // Preserve packed frames across equal links. A private chain also
      // passes the tail reply upstream without quantizing a second time.
      if(up||next?.format===peer.format) return {reply:Buffer.concat([header,data])};
      const result=packed('unpackMs',peer.format,meter(peer),()=>flashCodec.unpackFrame(ack.head,data,info.rows,tail,peer.format));
      validateReply(head,result,flashCodec.wireSize(info.rows,tail,'float32'));
      if(tail) {
        const finished=now(),{arrived,dispatched,flushed}=trace;
        // With several sites `replyMs` is the whole way through all of them.
        recorder?.batch({seq:info.seq,pos:info.pos,rows:info.rows,at:arrived,workers:trace.workers,inFlight:trace.inFlight,
          queueMs:trace.begun-arrived,localMs:dispatched-arrived,writeMs:flushed-dispatched,replyMs:complete-flushed,
          tailMs:complete-answering,checkMs:finished-complete,
          ...(previous!==undefined&&{gapMs:arrived-previous,cycleMs:finished-previous})});
        previous=finished;
      }
      return {reply:result};
    });
    // For direct A -> B there is no reply to collect from A and no frame to
    // submit to B. B's reply still matches the original decoder header.
    return relay(output,{submit,collect,direct:i=>peers[i].direct});
  }
  const local=stages.map((stage,i)=>{
    const run=stageLane(queues,session.prefill===1&&stage.joining===true);
    return (previous,info,trace)=>run(async()=>{
      const frame=await previous;
      const expected=Buffer.from(frame.subarray(0,16));
      const start=now();
      // A link can fail before a worker finishes. Check its reply even then,
      // so a damaged stage cannot stay resident for the next request.
      const job=stage.forward(frame,info).then(result=>{
        const tail=last&&i===stages.length-1;
        try {
          // Shared stages return only a header. Both native workers check the values.
          if(stage.handsOn&&i===stages.length-1) throw Error('The last Flash stage cannot hand on');
          validateReply(expected,result,stage.handsOn?16:flashCodec.wireSize(info.rows,tail,'float32'));
        } catch(e) {
          e.part='stage';
          stage.invalidate?.(blame(e,first+i));
          throw e;
        }
        return result;
      });
      const result=await from('stage',wait(job)).catch(e=>{throw blame(e,first+i);});
      const end=now();
      trace.workers.push({index:first+i,queueMs:start-trace.ready,serviceMs:end-start,
        ...(stageEnd[i]!==undefined&&{idleMs:start-stageEnd[i]})});
      if(!i) trace.begun=start;
      trace.ready=stageEnd[i]=end;
      return result;
    },info.rows===16);
  });
  try {
    if(session.relay&&(index===0?(up||down||peers.length!==session.sites.length-1):(!up||peers.length)))
      throw Error('Incorrect Flash relay endpoints');
    if((before&&(!session.relay||index<2))||(after&&(!session.relay||!index||last))||
       peers.some((p,i)=>p.direct&&(!session.relay||i===peers.length-1)))
      throw Error('Incorrect direct Flash endpoints');
    if((shared.second&&!before)||(shared.first&&!after)) throw Error('A border layer has no direct link. Nothing was sent');
    for(const peer of [before,after]) if(peer&&(!peer.format||!peer.socket||typeof peer.read!=='function'))
      throw Error('Incomplete direct Flash link');
    if(before) linkFormat(before.format);
    if(after) linkFormat(after.format);
    for(const socket of watched) {
      if(socket.destroyed||socket.readableEnded) throw Error('Closed Flash peer link');
      socket.once('end',lost);
      socket.once('close',lost);
    }
    const cards=session.sites[index].cards;
    if(stages.length!==cards.length||stages.some((s,i)=>s.id!==cards[i].id))
      throw Error('Incorrect local Flash stage order');
    const controlEnd=before&&watchStop(()=>readUp(16));
    const outputs=after?[after]:peers,acks=new Map();
    for(const p of outputs) {
      if(p===after) acks.set(p,watchStop(()=>peerHeader(p)));
      else if(p.direct) acks.set(p,watchStop(()=>p.read(16)));
    }
    for(;;) {
      if(pending.size>=session.pipeline) await Promise.race(pending);
      const raw=await wait(before?peerHeader(before):up?input(16):from('decoder',input(16,true)));
      if(!raw||(up&&raw.equals(stop(frames)))) break;
      const {head,format}=openHeader(raw);
      if(format!==inputFormat) throw Error('Wrong Flash request format');
      const info=cursor(head);
      if(hops) info.trace={hops,stages:[]};
      const bytes=flashCodec.wireSize(info.rows,false,format);
      const body=await wait(input(bytes-16));
      const arrived=now(),trace={arrived,ready:arrived,inFlight:pending.size+1,workers:[]};
      const unpack=()=>flashCodec.unpackFrame(head,body,info.rows,false,format);
      const frame=up?packed('unpackMs',format,meters.before??meters[0],unpack):unpack();
      validateReply(head,frame,flashCodec.wireSize(info.rows,false,'float32'));
      received+=bytes;
      if(up) receivedFrom.receivedBytes+=bytes;
      frames++;
      // The first stage starts with the frame and takes the message when it is here.
      const message=shared.second&&receiveBorder(before.read,shared.second,model,session,request,info);
      message?.catch(()=>{});
      info.border=message;
      const output=local.reduce((p,stage)=>stage(p,info,trace),Promise.resolve(frame));
      const returning=relay&&exchange(output,head,info,trace);
      const done=reply(async()=>{
        let result;
        if(returning) result=(await returning).reply;
        else {
          const own=await output,start=hops&&clock();
          const format=after?.format??session.format;
          result=packed('packMs',format,meters.after??meters[0],()=>flashCodec.packFrame(own,info.rows,last,format));
          if(hops) info.trace.send=[start,clock()];
          // Stop before the write. Its callback can overlap the way back.
          const sending=now();
          recorder?.batch({seq:info.seq,pos:info.pos,rows:info.rows,at:arrived,workers:trace.workers,
            heldMs:sending-arrived,replyQueueMs:sending-trace.ready});
        }
        await wait(send(after?.socket??source,result));
        if(hops) {
          if(info.trace.send) info.trace.send.push(clock());
          hops.batch({rows:info.rows,stages:info.trace.stages,send:info.trace.send});
        }
        if(shared.first) {
          const r=await wait(info.borderOut);
          seal(r.message,session,request,info);
          await wait(sendMessage(after.socket,r.message));
          borders.first.add(phase(info),r);
        }
        sent+=result.length;
        if(up) sentTo.sentBytes+=result.length;
      });
      pending.add(done);
      done.then(()=>pending.delete(done),abort);
      // Nothing of the next batch before this one is complete.
      if(message) borders.second.add(phase(info),await wait(message));
    }
    await Promise.all(pending);
    if(!frames) throw Object.assign(Error('Empty Flash session'),{part:'decoder'});
    const end=stop(frames);
    // Every data link exchanges a stop and acknowledgement. A site that
    // received activations from a neighbour must also match the independent
    // frame count from Windows before acknowledging either path.
    await Promise.all(outputs.map(async peer=>{
      await wait(send(peer.socket,end));
      const ack=await wait(acks.get(peer)??peer.read(16));
      if(!ack.equals(end)) throw Error('Incomplete Flash drain');
    }));
    if(before) {
      if(!(await wait(controlEnd)).equals(end)) throw Error('Flash peer and coordinator disagree on frame count');
      await wait(send(before.socket,end));
    }
    if(up) await wait(send(up,end));
    if(hops&&hops!==links.hops) console.error('MOENET_FLASH_HOPS',JSON.stringify(hops.summary()));
    const traffic=Object.values(borders).flatMap(b=>b.shared());
    if(traffic.length) console.error('MOENET_FLASH_BORDER',JSON.stringify(traffic));
    return {frames,sent,received,...(traffic.length&&{borders:traffic}),wire:{
      sentBytes:sentTo.sentBytes+downstream.sentBytes,
      receivedBytes:receivedFrom.receivedBytes+downstream.receivedBytes,
      upstream,downstream,...(relays&&{peers:counters}),...((before||after)&&{direct})
    }};
  } catch(e) {abort(e); throw queues.error;}
  finally {
    if(control) control.abort=undefined;
    for(const socket of watched) {
      socket.off('end',lost);
      socket.off('close',lost);
    }
  }
}
