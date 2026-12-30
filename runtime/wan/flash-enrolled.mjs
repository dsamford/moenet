// A Flash session over the connection of an enrolled worker, on the registration
// port that Nano uses. The worker dials, loads its cards and then waits. Nothing
// here starts work: each operator approves the fingerprint of the route first.
import {heartbeat} from './heartbeat.mjs';
import {isBeat} from './run-report.mjs';
import {limit} from './peer.mjs';
import {flashMaxRemote} from './flash-model.mjs';

export const flashAlpn='moenet-flash/1';
export const flashWaitMs=3600000;
const loadMs=3600000,drainMs=5000;

// Signs of life may stand before a handshake message or a frame header, never
// inside a frame. No frame body is as short as either of those two.
const starts=new Set([16,53]);
const pastBeats=read=>async(size,allowEnd=false)=>{
  if(!starts.has(size)) return read(size,allowEnd);
  let head;
  do head=await read(16,allowEnd); while(head&&isBeat(head));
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
  return {socket,read:next,link,kind:link.class==='local'?'lan':'wan',ready,signal:lost.signal,
    // The worker leaves last. Closing with unread data could take the end of the
    // reply with it.
    async drain() {
      life.stop();
      await limit((async()=>{while(await next(16,true));})(),drainMs).catch(()=>{});
    }};
}

const site=/^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/,digest=/^[a-f0-9]{64}$/;

// The coordinator's side: which enrolled machines wait with a loaded Flash route.
export function flashDesk({put,get,prove,classify,busy,beat,beating,run,log,loadTimeoutMs=loadMs}) {
  const waiting=new Map();
  async function worker(socket,read) {
    const {id,site:name,fingerprint,version,marks}=await get(read);
    prove(socket,id);
    if(version!==1||typeof name!=='string'||!site.test(name)||typeof fingerprint!=='string'||!digest.test(fingerprint))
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
    const done=Promise.withResolvers(),entry={id,site:name,fingerprint,socket,status:'loading',done,marks};
    waiting.set(id,entry);
    socket.once('close',()=>done.resolve());
    socket.once('end',()=>done.resolve());
    try {
      await put(socket,{accepted:true,version:1});
      entry.path=enrolledLink({socket,read,link:await classify(socket,read,id),beat,beating});
      log('Flash worker '+id+' is loading route '+fingerprint);
      // get() skips heartbeats and restarts its per-read timeout at each one.
      // Apply a single deadline to the whole confirmation, even on a busy link.
      const confirmation=await limit(get(read,loadTimeoutMs),loadTimeoutMs);
      entry.path.signal.throwIfAborted();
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
    if(session.sites.length!==2) throw Error('The registration port serves a Flash route of two sites');
    const found=[...waiting.values()].filter(e=>e.fingerprint===session.fingerprint&&e.site===session.sites[1].id&&
      (config.worker===undefined||e.id===config.worker));
    if(!found.length) throw Error('No enrolled worker waits with this Flash route');
    if(found.length>1) throw Error('Several workers wait with this Flash route. Name one as "worker": '+found.map(e=>e.id).join(', '));
    if(found[0].status!=='ready') throw Error('Worker '+found[0].id+' is still loading its cards');
    return found[0];
  }
  async function start(entry,config,snapshot,options) {
    entry.path.signal.throwIfAborted();
    if(waiting.get(entry.id)!==entry||entry.status!=='ready'||entry.socket.destroyed)
      throw Error('Flash worker is no longer ready');
    entry.status='running';
    try {
      const result=await run(config,snapshot,options,{path:entry.path});
      entry.done.resolve();
      return result;
    } catch(e) {
      // A mistake on this side before the handshake doesn't cost the worker its
      // loaded cards. Afterwards the connection is closed and it has to return.
      if(!entry.socket.destroyed&&!entry.path.used) entry.status='ready';
      throw e;
    }
  }
  return {worker,pick,start,has:id=>waiting.has(id),drop:id=>waiting.get(id)?.socket.destroy(),
    uses:marks=>marks&&Array.from(waiting.values()).some(e=>e.marks?.some(m=>marks.includes(m))),
    status:()=>Array.from(waiting.values(),({id,site,fingerprint,status,path})=>({id,site,fingerprint,status,link:path?.link}))};
}
