import {createHash,randomUUID} from 'node:crypto';
import {flashWaitMs} from './flash-enrolled.mjs';

// A single local GPU reservation per registration server. A TLS socket lasts
// one request. The weights, named pipe and process pair can span many sockets.
// Never key on, or retain, a prompt. A fill request fixes its native prefix
// length at startup so it also binds the output budget.
export function flashReservationKey(owner,session,config,site) {
  const {prompt,outputTokens,...local}=config;
  return createHash('sha256').update(JSON.stringify([owner,session.fingerprint,site,local,
    config.fillContextFromPrefix?outputTokens:null])).digest('hex');
}

export function flashResident({idleMs=flashWaitMs,log=console.error}={}) {
  let slot,timer,closing,busy=false;
  async function unload() {
    clearTimeout(timer);
    if(closing) return closing;
    if(!slot) return;
    const old=slot;
    slot=undefined;
    old.retiring=true;
    closing=(async()=>{
      const exits=await Promise.allSettled(old.cleanup.map(fn=>Promise.resolve().then(fn)));
      if(exits.some(x=>x.status==='rejected')) throw Error('Flash coordinator cleanup failed');
    })();
    try {await closing;} finally {closing=undefined;}
  }
  function expire(current) {
    if(slot===current&&!busy) unload().catch(e=>log(e.message));
  }
  return {
    status:()=>slot&&{worker:slot.owner,...(slot.owners.length>1&&{workers:[...slot.owners]}),
      id:slot.id,requests:slot.requests,idleUntil:slot.idleUntil},
    owns:id=>!!slot?.owners.includes(id),
    get occupied(){return !!(busy||slot||closing);},
    async release(owner) {
      if(owner!==undefined&&!slot?.owners.includes(owner)) return false;
      if(busy) throw Error('Flash session is running');
      const had=!!(slot||closing);
      await unload();
      return had;
    },
    async use(owner,key,keep,run,owners=[owner]) {
      if(busy) throw Error('Flash session is running');
      busy=true;
      clearTimeout(timer);
      try {
        if(closing||!keep||slot?.key!==key||slot?.broken) await unload();
        const current=slot??={owner,owners:[...owners],key,id:randomUUID(),requests:0,cleanup:[],
          fail() {if(!current.retiring) {current.broken=true;expire(current);}}};
        current.idleUntil=undefined;
        const result=await run(current);
        if(current.broken) throw Error('Flash coordinator exited during request');
        const residency={id:current.id,reused:current.requests>0,request:++current.requests,retained:keep};
        if(!keep) await unload();
        else {
          current.idleUntil=Date.now()+idleMs;
          timer=setTimeout(()=>expire(current),idleMs);
          timer.unref();
        }
        return {...result,residency};
      } catch(e) {
        await unload().catch(err=>log(err.message));
        throw e;
      } finally {busy=false;}
    }
  };
}
