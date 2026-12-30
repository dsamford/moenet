// One authenticated, ordered route per request. The placement and TLS names
// are local policy. No commands, paths or model data arrive in the handshake.
import {createHash,randomBytes} from 'node:crypto';
import {batchRows,contextSize,gpuDraftWindow} from './context.mjs';
import {lanes,pipelineDepth} from './lanes.mjs';
import {linkFormat,openHeader} from './link-format.mjs';
import {reader,validateReply} from './transport.mjs';
import {limit,send} from './peer.mjs';
import {blame} from './run-report.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashAlpn} from './flash-enrolled.mjs';
import {clock,hopTrace,hopTracing} from './flash-hops.mjs';
import {flashGeometry,flashId,flashRevision,flashMaxRemote} from './flash-model.mjs';
import {expertRanges} from './flash-experts.mjs';

const hash=value=>createHash('sha256').update(value).digest();
const digest=/^[a-f0-9]{64}$/;
const count=36;

// `formats` names one format per class of link, {wan,lan}. The class is measured
// when the sites connect, so the fingerprint covers both.
export function flashSession(plan,{manifestSha256,rows=8,pipeline=5,format='float32',formats,epoch}={}) {
  if(plan?.model!==flashId||!plan.fits||!plan.returnHead||!plan.mtp||
     !digest.test(manifestSha256)||typeof manifestSha256!=='string'||
     !Number.isSafeInteger(epoch)||epoch<1||pipelineDepth(pipeline)<2)
    throw Error('Expected a feasible Flash MTP plan, manifest, pipeline and route epoch');
  const context=contextSize(plan.context),rollback=gpuDraftWindow(plan.rollback);
  batchRows(rows,context);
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
    cards.push({id:d.id,first:d.firstLayer,last:d.lastLayer,backend:d.worker?.backend??null,
      arch:d.worker?.arch??null,pci:d.pci??null});
  }
  if(sites.length<2||sites[0].cards.length!==1) throw Error('Expected coordinator and worker sites');
  if(formats!==undefined&&sites.length>2) throw Error('Only a route of two sites can measure its link. Set one "format" for a longer chain');
  // Validate every split, coverage and site-qualified device before committing.
  const ranges=Array.from({length:count},(_,i)=>expertRanges(plan,i+1).map(r=>[r.device,r.firstExpert,r.experts]));
  const route={version:1,model:flashId,revision:flashRevision,manifestSha256,epoch,context,
    rows,pipeline,format,rollback,mtpDepth:flashGeometry.mtpDepth,sites,ranges};
  return {...route,fingerprint:hash(JSON.stringify(route)).toString('hex')};
}

export function flashLinkSession(session,kind) {
  return typeof session.format==='string'?session:{...session,format:linkFormat(session.format[kind])};
}

// A fresh nonce traverses all sites before the coordinator sees an ACK.
// The authenticated peer at each end must agree on the edge ordinal too.
const flashProtocols=['moenet-chain/1',flashAlpn];
export async function flashHandshake(session,index,up,down,timeout=600000,read=socket=>reader(socket,true)) {
  const {fingerprint,...identity}=session;
  if(fingerprint!==hash(JSON.stringify(identity)).toString('hex')) throw Error('Modified Flash session');
  if(!session.sites[index]||Boolean(up)!==(index!==0)||Boolean(down)!==(index+1<session.sites.length))
    throw Error('Incorrect Flash chain endpoints');
  for(const socket of [up,down].filter(Boolean)) {
    if(!socket.authorized||!flashProtocols.includes(socket.alpnProtocol)||socket.getProtocol()!=='TLSv1.3')
      throw Error('Flash links require authenticated chain TLS');
  }
  const readUp=up&&read(up),readDown=down&&read(down);
  const msg=(tag,edge,nonce)=>Buffer.concat([Buffer.from(tag),Buffer.from([edge]),
    Buffer.from(session.fingerprint,'hex'),nonce]);
  try {
    let nonce=randomBytes(16);
    if(up) {
      const hello=await limit(readUp(53),timeout);
      nonce=hello.subarray(37);
      if(!hello.equals(msg('FLH1',index,nonce))) throw Error('Flash route or manifest mismatch');
    }
    if(down) {
      await limit(send(down,msg('FLH1',index+1,nonce)),timeout);
      const ack=await limit(readDown(53),timeout);
      if(!ack.equals(msg('FLA1',index+1,nonce))) throw Error('Flash downstream route mismatch');
    }
    if(up) await limit(send(up,msg('FLA1',index,nonce)),timeout);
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

// Half-closing the native request stream must not cancel pending replies.
export const flashPipeReader=pipe=>reader({
  [Symbol.asyncIterator]:()=>pipe.iterator({destroyOnReturn:false})
},true);

// Each GPU has an independent in-order lane. The coordinator can have several
// prompt frames in flight. Only the final site normalizes the return stream.
// Intermediate sites relay the encoded reply unchanged to avoid rounding twice.
export async function serveFlashHop(session,index,links,stages,{pipe,timeout=600000}={}) {
  const {up,down,readUp,readDown,leave,control,recorder}=links,source=up??pipe;
  const queues=lanes(),cursor=flashCursor(session),tx=queues.lane(),rx=queues.lane(),reply=queues.lane();
  const input=readUp??flashPipeReader(pipe),pending=new Set();
  const last=!down,hops=links.hops??(hopTracing()?hopTrace():undefined);
  linkFormat(session.format);
  let frames=0,sent=0,received=0;
  // sent/received include the decoder pipe for compatibility. Count only
  // activation frames on the network here, after packing, with their 16-byte
  // headers. Excludes handshake, heartbeat, drain and TLS/TCP overhead.
  const upstream={sentBytes:0,receivedBytes:0},downstream={sentBytes:0,receivedBytes:0};
  // For the run report. Every interval is measured on this site's own clock and
  // has the meaning that it has for Nano.
  const now=()=>performance.now(),traffic=links.traffic={packMs:0,unpackMs:0,
    get sentBytes(){return upstream.sentBytes+downstream.sentBytes;},
    get receivedBytes(){return upstream.receivedBytes+downstream.receivedBytes;}};
  const first=session.sites.slice(0,index).reduce((n,s)=>n+s.cards.length,0),stageEnd=[];
  let previous;
  const packed=(key,job)=>{
    const start=now(),out=job();
    if(session.format!=='float32') traffic[key]+=now()-start;
    return out;
  };
  const abort=error=>{
    queues.fail(error);
    // The worker still needs its connection, for its part of the report.
    if(!up||!control?.shared) source.destroy();
    if(leave) leave(error);else down?.destroy();
  };
  if(control) control.abort=abort;
  // Which part of the coordinator failed, for the reason that the worker gets.
  const from=(part,job)=>job.catch(e=>{e.part??=part;throw e;});
  const wait=p=>limit(p,timeout);
  const bound=job=>queues.guard(wait(job));
  const local=stages.map((stage,i)=>{
    const run=queues.lane();
    return (previous,info,trace)=>run(async()=>{
      const frame=await previous;
      const expected=Buffer.from(frame.subarray(0,16));
      const start=now();
      const result=await from('stage',wait(stage.forward(frame,info))).catch(e=>{throw blame(e,first+i);});
      const end=now();
      trace.workers.push({index:first+i,queueMs:start-trace.ready,serviceMs:end-start,
        ...(stageEnd[i]!==undefined&&{idleMs:start-stageEnd[i]})});
      if(!i) trace.begun=start;
      trace.ready=stageEnd[i]=end;
      const tail=last&&i===stages.length-1;
      // A stage that handed its batch on returns the header alone. Both workers checked the values.
      if(stage.handsOn&&i===stages.length-1) throw Error('The last Flash stage cannot hand on');
      validateReply(expected,result,stage.handsOn?16:flashCodec.wireSize(info.rows,tail,'float32'));
      return result;
    });
  });
  try {
    const cards=session.sites[index].cards;
    if(stages.length!==cards.length||stages.some((s,i)=>s.id!==cards[i].id))
      throw Error('Incorrect local Flash stage order');
    for(;;) {
      if(pending.size>=session.pipeline) await Promise.race(pending);
      const raw=await bound(up?input(16):from('decoder',input(16,true)));
      if(!raw||(up&&raw.equals(stop(frames)))) break;
      const {head,format}=openHeader(raw);
      if(format!==(up?session.format:'float32')) throw Error('Wrong Flash request format');
      const info=cursor(head);
      if(hops) info.trace={hops,stages:[]};
      const bytes=flashCodec.wireSize(info.rows,false,format);
      const body=await bound(input(bytes-16));
      const arrived=now(),inFlight=pending.size+1,trace={ready:arrived,workers:[]};
      const frame=up?packed('unpackMs',()=>flashCodec.unpackFrame(head,body,info.rows,false,format)):
        flashCodec.unpackFrame(head,body,info.rows,false,format);
      validateReply(head,frame,flashCodec.wireSize(info.rows,false,'float32'));
      received+=bytes;
      if(up) upstream.receivedBytes+=bytes;
      frames++;
      const output=local.reduce((p,stage)=>stage(p,info,trace),Promise.resolve(frame));
      let dispatched,flushed;
      const written=tx(async()=>{
        const result=await output;
        if(!down) {
          const start=hops&&clock(),out=packed('packMs',()=>flashCodec.packFrame(result,info.rows,true,session.format));
          if(hops) info.trace.send=[start,clock()];
          return out;
        }
        dispatched=trace.ready;
        const request=packed('packMs',()=>flashCodec.packFrame(result,info.rows,false,session.format));
        await wait(send(down,request));
        flushed=now();
        sent+=request.length;
        downstream.sentBytes+=request.length;
      });
      const returning=rx(async()=>{
        const end=await written;
        if(last) return end;
        const header=await wait(readDown(16));
        const answering=now();
        const ack=openHeader(header);
        if(!ack.head.equals(head)||ack.format!==session.format) throw Error('Wrong Flash reply or order');
        const n=flashCodec.wireSize(info.rows,true,session.format);
        const data=await wait(readDown(n-16));
        const complete=now();
        received+=n;
        downstream.receivedBytes+=n;
        if(up) return Buffer.concat([header,data]);
        const result=packed('unpackMs',()=>flashCodec.unpackFrame(ack.head,data,info.rows,true,session.format));
        validateReply(head,result,flashCodec.wireSize(info.rows,true,'float32'));
        const finished=now();
        recorder?.batch({seq:info.seq,pos:info.pos,rows:info.rows,at:arrived,workers:trace.workers,inFlight,
          queueMs:trace.begun-arrived,localMs:dispatched-arrived,writeMs:flushed-dispatched,replyMs:complete-flushed,
          tailMs:complete-answering,checkMs:finished-complete,
          ...(previous!==undefined&&{gapMs:arrived-previous,cycleMs:finished-previous})});
        previous=finished;
        return result;
      });
      const done=reply(async()=>{
        const result=await returning;
        // Stop before the write. Its callback can overlap the way back.
        if(up&&!down) {
          const sending=now();
          recorder?.batch({seq:info.seq,pos:info.pos,rows:info.rows,at:arrived,workers:trace.workers,
            heldMs:sending-arrived,replyQueueMs:sending-trace.ready});
        }
        await wait(send(source,result));
        if(hops) {
          if(info.trace.send) info.trace.send.push(clock());
          hops.batch({rows:info.rows,stages:info.trace.stages,send:info.trace.send});
        }
        sent+=result.length;
        if(up) upstream.sentBytes+=result.length;
      });
      pending.add(done);
      done.then(()=>pending.delete(done),abort);
    }
    await Promise.all(pending);
    if(!frames) throw Object.assign(Error('Empty Flash session'),{part:'decoder'});
    if(down) {
      await wait(send(down,stop(frames)));
      if(!(await wait(readDown(16))).equals(stop(frames))) throw Error('Incomplete Flash drain');
    }
    if(up) await wait(send(up,stop(frames)));
    if(hops&&hops!==links.hops) console.error('MOENET_FLASH_HOPS',JSON.stringify(hops.summary()));
    return {frames,sent,received,wire:{
      sentBytes:traffic.sentBytes,receivedBytes:traffic.receivedBytes,
      upstream,downstream
    }};
  } catch(e) {abort(e); throw queues.error;} finally {if(control) control.abort=undefined;}
}
