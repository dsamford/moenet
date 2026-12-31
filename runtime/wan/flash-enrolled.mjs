// A Flash session over the connection of an enrolled worker, on the registration
// port that Nano uses. A worker may offer capacity first, or arrive with a
// preapproved fingerprint. Only the coordinator can start an inference request.
import {heartbeat} from './heartbeat.mjs';
import {frames,isBeat,isReportFrame,readBody,readReportHeader,reportFrame} from './run-report.mjs';
import {takePart} from './gpu-site.mjs';
import {limit,send} from './peer.mjs';
import {openHeader} from './link-format.mjs';
import {flashCodec} from './flash-codec.mjs';
import {flashMaxRemote} from './flash-model.mjs';

export const flashAlpn='moenet-flash/1';
export const flashWaitMs=3600000;
const loadMs=3600000,drainMs=5000,leaveMs=2000,shareMs=6000;

// Why the coordinator closes a connection. Only the number travels, never the text of
// an error, which can name local files. An older worker takes the frame for an error
// and ends, as it does without one. After a final reason the worker doesn't return.
const farewells=[
  ['failed','The request failed on the coordinator. Its server log says why'],
  ['decoder','The decoder on the coordinator failed. Its server log says why'],
  ['stage','The GPU stage on the coordinator failed. Its server log says why'],
  ['stopping','The registration server is stopping'],
  ['released','The coordinator released this worker'],
  ['revoked','The coordinator revoked this enrollment']];
const finals=new Set(['released','revoked']);
export const isFarewell=raw=>isReportFrame(raw)&&raw.readUInt32LE(4)===frames.leave&&raw.readUInt32LE(12)===0;
const parting=([code,text])=>Object.assign(Error(text),{farewell:code,final:finals.has(code)});
export const farewell=raw=>parting(farewells[raw.readUInt32LE(8)]??farewells[0]);

// Signs of life may stand before a handshake message or a frame header, never
// inside a frame. No frame body is as short as either of those two.
const starts=new Set([16,53]);

// Bytes behind the header of a model frame.
function bodySize(raw,tail) {
  if(/^FL(?:E1|C2)$/.test(raw.toString('latin1',0,4))) return 0;
  const {format,head}=openHeader(raw),packed=head.readUInt32LE(12);
  const magic=head.toString('latin1',0,4);
  if(magic!=='MSG1'&&magic!=='MSG2') throw Error('Unexpected Flash frame');
  const rows=magic==='MSG2'?(packed&63)+1:packed&65535;
  return flashCodec.wireSize(rows,tail,format)-16;
}

// Reads a stream that carries model frames, signs of life and, if both sites offered
// it, the frames of the run report. A session that failed can leave a read under way
// or a frame half read, so this keeps track of both. After freeze() only control()
// reads on: it drops the rest of the session and returns the next report frame.
function framing(path,read) {
  const over=()=>Error('The Flash session is over');
  let frozen=false,reading,owed=0;
  async function take(size,allowEnd) {
    if(frozen) throw over();
    reading={size,promise:read(size,allowEnd)};
    const bytes=await reading.promise;
    if(frozen) throw over();
    reading=undefined;
    return bytes;
  }
  // Answers the small and large round trips of the link measurement.
  async function pong({length,value}) {
    if(length) await readBody(read,length);
    await send(path.socket,reportFrame(frames.pong,Buffer.alloc(value)));
  }
  return {
    async next(size,allowEnd=false) {
      if(!starts.has(size)) {
        if(frozen) throw over();
        owed=0;
        return take(size,allowEnd);
      }
      for(;;) {
        const head=await take(16,allowEnd);
        if(!head) return head;
        if(isBeat(head)) continue;
        if(isFarewell(head)) throw farewell(head);
        if(path.shared&&isReportFrame(head)) {
          const frame=readReportHeader(head);
          if(frame.kind===frames.expertPrompt) {
            if(size!==53||!path.expertContext||path.expertTokens!==undefined||frame.value>=path.expertContext)
              throw Error('Unexpected Flash expert prompt length');
            path.expertTokens=frame.value;
            continue;
          }
          if(frame.kind===frames.ping) {
            await pong(frame);
            continue;
          }
          if(frame.kind===frames.ask&&frame.value) throw Object.assign(Error('The other GPU site failed'),{cut:true});
          if(frame.kind===frames.part) {
            path.part=takePart(frame,read,path.site);
            await path.part;
            throw Error('The other GPU site failed');
          }
          return head;
        }
        if(size!==16) return Buffer.concat([head,await take(size-16)]);
        // A wrong header fails in the session. What follows it is then unknown.
        try {owed=bodySize(head,path.receivesTail);} catch {owed=NaN;}
        return head;
      }
    },
    freeze() {frozen=true;},
    async control() {
      for(;;) {
        let raw;
        if(reading) {
          const {size,promise}=reading;
          reading=undefined;
          raw=await promise;
          if(raw&&size!==16) continue;
        } else if(owed!==0) {
          if(Number.isNaN(owed)) throw Error('Unexpected Flash frame');
          await read(owed);
          owed=0;
          continue;
        } else raw=await read(16,true);
        if(!raw) throw Error('GPU site connection ended');
        if(isBeat(raw)) continue;
        if(isReportFrame(raw)) return raw;
        const rest=bodySize(raw,path.receivesTail);
        if(rest) await read(rest);
      }
    }
  };
}

// `link` is what both ends agreed on. Its class picks the format of the route.
// `shared` says that both sites offered a run report. Pre-activation
// bandwidth samples require a separate agreement on this connection.
// A session sets `abort`, and the coordinator's also `before`, which
// shares the report of a failed request before the connection closes.
export function enrolledLink({socket,read,link,beat,beating,ready,shared=false,startupProbe=false}) {
  const life=heartbeat(socket,beat,beating);
  const lost=new AbortController();
  const closed=()=>{life.stop();lost.abort(Error('Flash site connection closed'));};
  socket.once('end',closed);
  socket.once('close',closed);
  if(socket.destroyed||socket.readableEnded) closed();
  let leaving;
  async function drain(next,ms) {
    life.stop();
    await limit((async()=>{while(await next(16,true));})(),ms).catch(()=>{});
  }
  const path={socket,raw:read,shared,startupProbe:shared&&startupProbe===true,receivesTail:false,link,kind:link.class==='local'?'lan':'wan',ready,signal:lost.signal,
    // A local write callback does not mean the worker has read the combined
    // report. Half-close and consume trailing heartbeats until its EOF. The
    // model reader is frozen during reporting, so use the underlying reader.
    finish() {
      return leaving??=(async()=>{
        try {
          if(socket.destroyed||!socket.writable) return;
          socket.end();
          await drain(read,leaveMs);
        } finally {socket.destroy();}
      })();
    },
    // The coordinator's end. Each request frame is one write, so this one stands
    // between two of them. The other site closes when it has read the reason.
    leave(code='failed',error) {
      return leaving??=(async()=>{
        if(path.before) {
          // The session can call this again while it ends.
          await null;
          await limit(path.before(error??parting(farewells.find(f=>f[0]===code)??farewells[0])),shareMs).catch(()=>{});
        }
        life.stop();
        const value=Math.max(0,farewells.findIndex(f=>f[0]===code));
        if(!socket.destroyed&&socket.writable) {
          const gone=new Promise(r=>socket.once('close',r));
          socket.end(reportFrame(frames.leave,undefined,value));
          await limit(gone,leaveMs).catch(()=>{});
        }
        socket.destroy();
      })();
    },
    // The worker leaves last. Closing with unread data could take the end of the
    // reply with it.
    drain() {return drain(path.read,drainMs);}};
  const {next,...rest}=framing(path,read);
  return Object.assign(path,rest,{read:next});
}

const site=/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/,digest=/^[a-f0-9]{64}$/;

// The coordinator's side: which enrolled machines wait with a loaded Flash route.
export function flashDesk({put,get,prove,classify,busy,beat,beating,run,log,introduce,prime,offer,reports=()=>undefined,loadTimeoutMs=loadMs,requireStartupProbe=false}) {
  const waiting=new Map();
  let expected;
  // Start the introductions as soon as the assigned sites are resident. This
  // also runs on their next enrollment connection, between warm requests.
  // Scope a prepared mesh to this exact set of authenticated sockets.
  function preconnect(assignment=expected) {
    if(!prime||!assignment) return;
    expected=assignment;
    const {session,ids}=assignment,group=session.sites.slice(1).map(s=>waiting.get(ids[s.id]));
    if(!group.some(m=>m?.mesh)||!group.every((m,i)=>m?.status==='ready'&&m.site===session.sites[i+1].id&&
       m.fingerprint===session.fingerprint&&!m.path.used&&!m.socket.destroyed)) return;
    if(group.every(m=>m.prepared&&m.prepared===group[0].prepared)) return;
    const prepared={group,connected:false};
    for(const m of group) m.prepared=prepared;
    prepared.promise=prime(group,session,log).then(activate=>{prepared.connected=true;return activate;});
    prepared.promise.catch(()=>{
      // A partially completed broker exchange has an unknown byte boundary.
      for(const m of group) if(m.prepared===prepared) m.socket.destroy();
    });
  }
  async function worker(socket,read) {
    const message=await get(read);
    const {id,site:name,fingerprint,version,marks,peerLinks,report}=message;
    prove(socket,id);
    // Reject incompatible offers before placement, then recheck the actual
    // inference connection, which can have different reporting permissions.
    if(requireStartupProbe&&(message.startupProbe!==1||reports()===undefined||(message.offer!==1&&report!==1))) {
      const reason='Flash startup bandwidth probes require updated workers with run reports enabled';
      log(reason);
      return put(socket,{offered:false,accepted:false,reason});
    }
    if(message.offer===1&&offer) return offer(socket,read,message);
    if(![1,2].includes(version)||typeof name!=='string'||!site.test(name)||typeof fingerprint!=='string'||!digest.test(fingerprint))
      throw Error('Invalid Flash request');
    if(marks!==undefined&&(!Array.isArray(marks)||!marks.length||marks.length>flashMaxRemote||
       marks.some(m=>typeof m!=='string'||!/^[a-f0-9]{32}$/.test(m))||new Set(marks).size!==marks.length))
      throw Error('Invalid Flash GPU marks');
    // No await between this check and the entry below: a Nano connection that
    // arrives at the same moment sees one of the two.
    const reason=waiting.has(id)?'This worker already waits with a Flash route':busy(id,marks);
    if(reason) {
      log('Refused Flash worker '+id+'. '+reason);
      return put(socket,{accepted:false,reason});
    }
    // The pre-mesh direct protocol never exchanges link measurements.
    const direct=Boolean(introduce&&version===2&&peerLinks===1&&(!requireStartupProbe||message.mesh===1));
    const done=Promise.withResolvers(),entry={id,site:name,version,fingerprint,socket,status:'loading',done,marks,peerLinks:direct,mesh:direct&&message.mesh===1};
    waiting.set(id,entry);
    socket.once('close',()=>done.resolve());
    socket.once('end',()=>done.resolve());
    try {
      // A worker of an older version offers no report and ignores the field.
      const shared=report===1&&reports()!==undefined,startupProbe=shared&&message.startupProbe===1;
      await put(socket,{accepted:true,version,...(direct&&{peerLinks:1}),...(shared&&{report:1}),...(startupProbe&&{startupProbe:1})});
      entry.path=enrolledLink({socket,read,link:await classify(socket,read,id),beat,beating,shared,startupProbe});
      entry.path.expertFrames=shared&&message.expertFrames===1;
      entry.path.expertPrompt=entry.path.expertFrames&&message.expertPrompt===1;
      log('Flash worker '+id+' is loading route '+fingerprint);
      // get() skips heartbeats and restarts its per-read timeout at each one.
      // Apply a single deadline to the whole confirmation, even on a busy link.
      const confirmation=await limit(get(read,loadTimeoutMs),loadTimeoutMs);
      entry.path.signal.throwIfAborted();
      if(entry.status!=='loading') throw Error('Flash worker is leaving');
      if(confirmation.ready!==true) throw Error('Missing Flash confirmation');
      entry.status='ready';
      preconnect();
      log('Flash worker '+id+' is ready for route '+fingerprint);
      await done.promise;
      if(entry.status==='ready') log('Flash worker '+id+' left');
    } finally {
      // A timed-out get() may still be waiting for its next heartbeat.
      if(entry.status==='loading') socket.destroy();
      waiting.delete(id);
    }
  }
  // Only the local control interface gets here, with this operator's own files.
  function pick(session,config) {
    if(!session.relay&&session.sites.length!==2) throw Error('The registration port serves a Flash route of two sites without relay');
    const sites=session.sites.slice(1),pins=config.workers;
    if(pins!==undefined&&(!session.relay||!pins||typeof pins!=='object'||Array.isArray(pins)||
       Object.entries(pins).some(([key,id])=>!sites.some(s=>s.id===key)||typeof id!=='string'||!/^[0-9a-f]{16}$/.test(id))||
       new Set(Object.values(pins)).size!==Object.keys(pins).length)) throw Error('Invalid Flash worker pins for this route');
    const selected=sites.map(({id},i)=>{
      const pin=pins&&Object.hasOwn(pins,id)?pins[id]:undefined;
      const found=[...waiting.values()].filter(e=>e.fingerprint===session.fingerprint&&e.site===id&&
        e.version===(session.relay?2:1)&&(pin===undefined||e.id===pin)&&(i||config.worker===undefined||e.id===config.worker));
      if(!found.length) throw Error('No enrolled worker waits with this Flash route for '+id);
      if(found.length>1) throw Error('Several workers wait with this Flash route. Pin the worker for '+id);
      if(found[0].status==='leaving') throw Error('Flash worker is leaving');
      if(found[0].status!=='ready') throw Error('Worker '+found[0].id+' is still loading its cards');
      return found[0];
    });
    return session.relay?{...selected[0],entries:selected}:selected[0];
  }
  async function start(entry,config,snapshot,options) {
    // Opening the report can yield. Reserve all participants in one turn, or
    // none, even if someone released a non-primary member in the meantime.
    const group=entry.entries??[entry];
    for(const member of group) {
      member.path.signal.throwIfAborted();
      if(waiting.get(member.id)!==member||member.status!=='ready'||member.socket.destroyed)
        throw Error('Flash worker is no longer ready');
    }
    // Only the last worker returns one normalized stream. The relay must
    // drain all three residual streams from every earlier worker on failure.
    for(const member of group) {
      member.path.receivesTail=member===group.at(-1);
      member.status='running';
    }
    // One report for the request, however many workers take part.
    const recorder=entry.path.recorder=reports(group.some(m=>m.path.shared),group.length+1);
    if(recorder&&entry.onPhaseSample) recorder.onPhaseSample=entry.onPhaseSample;
    try {
      const prepared=group[0].prepared;
      const preparePeers=entry.entries&&introduce&&group.some(m=>m.peerLinks)?async session=>{
        if(!prepared) return introduce(group,session,log);
        if(!group.every((m,i)=>m.prepared===prepared&&m===prepared.group[i])) throw Error('Changed Flash peer membership');
        return (await prepared.promise)();
      }:undefined;
      const result=await run(config,snapshot,options,{path:entry.path,paths:entry.entries?.map(e=>e.path),preparePeers});
      for(const member of group) member.done.resolve();
      return result;
    } catch(e) {
      // A mistake on this side before the handshake doesn't cost the worker its
      // loaded cards. Afterwards the connection is closed and it has to return.
      if(group.some(m=>m.path.used)) await Promise.all(group.map(m=>m.path.leave(e.part,e)));
      else for(const m of group) {
        if(m.status==='running'&&!m.socket.destroyed&&!m.path.signal.aborted) m.status='ready';
      }
      throw e;
    } finally {await recorder?.close();}
  }
  async function drop(id,code) {
    const entry=waiting.get(id);
    if(!entry) return;
    // Withdraw admission synchronously, including a pick waiting for its report
    // file to open. Keep the reservation until the TLS close has finished.
    entry.status='leaving';
    if(entry.path) await entry.path.leave(code);
    else entry.socket.destroy();
    entry.done.resolve();
  }
  return {worker,pick,start,preconnect,has:id=>waiting.has(id),drop,
    observations:id=>waiting.get(id)?.observed,
    leave:code=>Promise.all(Array.from(waiting.keys(),id=>drop(id,code))),
    uses:marks=>marks&&Array.from(waiting.values()).some(e=>e.marks?.some(m=>marks.includes(m))),
    status:()=>Array.from(waiting.values(),({id,site,fingerprint,status,path,peerLinks,prepared})=>({id,site,fingerprint,status,link:path?.link,...(peerLinks&&{peerLinks:true}),...(prepared&&{peerSetup:prepared.connected?'prepared':'connecting'})}))};
}
