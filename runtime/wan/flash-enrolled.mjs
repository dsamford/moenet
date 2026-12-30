// A Flash session over the connection of an enrolled worker, on the registration
// port that Nano uses. A worker may offer capacity first, or arrive with a
// preapproved fingerprint. Only the coordinator can start an inference request.
import {heartbeat} from './heartbeat.mjs';
import {frames,isBeat,isReportFrame,reportFrame} from './run-report.mjs';
import {limit} from './peer.mjs';
import {flashMaxRemote} from './flash-model.mjs';

export const flashAlpn='moenet-flash/1';
export const flashWaitMs=3600000;
const loadMs=3600000,drainMs=5000,leaveMs=2000;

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
const isFarewell=raw=>isReportFrame(raw)&&raw.readUInt32LE(4)===frames.leave&&raw.readUInt32LE(12)===0;
function farewell(raw) {
  const [code,text]=farewells[raw.readUInt32LE(8)]??farewells[0];
  return Object.assign(Error(text),{farewell:code,final:finals.has(code)});
}

// Signs of life may stand before a handshake message or a frame header, never
// inside a frame. No frame body is as short as either of those two.
const starts=new Set([16,53]);
const pastBeats=read=>async(size,allowEnd=false)=>{
  if(!starts.has(size)) return read(size,allowEnd);
  let head;
  do head=await read(16,allowEnd); while(head&&isBeat(head));
  if(head&&isFarewell(head)) throw farewell(head);
  return !head||size===16?head:Buffer.concat([head,await read(size-16)]);
};

// `link` is what both ends agreed on. Its class picks the format of the route.
export function enrolledLink({socket,read,link,beat,beating,ready}) {
  const life=heartbeat(socket,beat,beating),next=pastBeats(read);
  const lost=new AbortController();
  const closed=()=>{life.stop();lost.abort(Error('Flash site connection closed'));};
  socket.once('end',closed);
  socket.once('close',closed);
  if(socket.destroyed||socket.readableEnded) closed();
  let leaving;
  return {socket,read:next,link,kind:link.class==='local'?'lan':'wan',ready,signal:lost.signal,
    // The coordinator's end. Each request frame is one write, so this one stands
    // between two of them. The other site closes when it has read the reason.
    leave(code='failed') {
      return leaving??=(async()=>{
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
    async drain() {
      life.stop();
      await limit((async()=>{while(await next(16,true));})(),drainMs).catch(()=>{});
    }};
}

const site=/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/,digest=/^[a-f0-9]{64}$/;

// The coordinator's side: which enrolled machines wait with a loaded Flash route.
export function flashDesk({put,get,prove,classify,busy,beat,beating,run,log,introduce,offer,loadTimeoutMs=loadMs}) {
  const waiting=new Map();
  async function worker(socket,read) {
    const message=await get(read);
    const {id,site:name,fingerprint,version,marks,peerLinks}=message;
    prove(socket,id);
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
    const direct=Boolean(introduce&&version===2&&peerLinks===1);
    const done=Promise.withResolvers(),entry={id,site:name,version,fingerprint,socket,status:'loading',done,marks,peerLinks:direct};
    waiting.set(id,entry);
    socket.once('close',()=>done.resolve());
    socket.once('end',()=>done.resolve());
    try {
      await put(socket,{accepted:true,version,...(direct&&{peerLinks:1})});
      entry.path=enrolledLink({socket,read,link:await classify(socket,read,id),beat,beating});
      log('Flash worker '+id+' is loading route '+fingerprint);
      // get() skips heartbeats and restarts its per-read timeout at each one.
      // Apply a single deadline to the whole confirmation, even on a busy link.
      const confirmation=await limit(get(read,loadTimeoutMs),loadTimeoutMs);
      entry.path.signal.throwIfAborted();
      if(entry.status!=='loading') throw Error('Flash worker is leaving');
      if(confirmation.ready!==true) throw Error('Missing Flash confirmation');
      entry.status='ready';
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
    for(const member of group) member.status='running';
    try {
      const preparePeers=entry.entries&&introduce&&group.some(m=>m.peerLinks)?
        session=>introduce(group,session,log):undefined;
      const result=await run(config,snapshot,options,{path:entry.path,paths:entry.entries?.map(e=>e.path),preparePeers});
      for(const member of group) member.done.resolve();
      return result;
    } catch(e) {
      // A mistake on this side before the handshake doesn't cost the worker its
      // loaded cards. Afterwards the connection is closed and it has to return.
      if(group.some(m=>m.path.used)) await Promise.all(group.map(m=>m.path.leave(e.part)));
      else for(const m of group) {
        if(m.status==='running'&&!m.socket.destroyed&&!m.path.signal.aborted) m.status='ready';
      }
      throw e;
    }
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
  return {worker,pick,start,has:id=>waiting.has(id),drop,
    observations:id=>waiting.get(id)?.observed,
    leave:code=>Promise.all(Array.from(waiting.keys(),id=>drop(id,code))),
    uses:marks=>marks&&Array.from(waiting.values()).some(e=>e.marks?.some(m=>marks.includes(m))),
    status:()=>Array.from(waiting.values(),({id,site,fingerprint,status,path,peerLinks})=>({id,site,fingerprint,status,link:path?.link,...(peerLinks&&{peerLinks:true})}))};
}
