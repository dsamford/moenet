// `moenet fetch` on the coordinator and `moenet --worker --share-model DIR` on an
// enrolled worker. The connection is separate from the one for inference, so a
// worker can do both. Only the local operator of each site can start its half.
import {existsSync} from 'node:fs';
import {readFile,unlink} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';
import {askedLayout,chooseParts,fetchFiles,gb,openLayout,planFetch,serveShare,sharedLayouts,shareModels,silenceMs,speedLimit} from '../runtime/wan/model-share.mjs';

const json=async file=>existsSync(file)?JSON.parse(await readFile(file,'utf8')):undefined;
const plain=e=>String(e?.message??e).replace(/[\x00-\x1f\x7f-\x9f]/g,' ').slice(0,300);
// Only a lost connection is worth another try. Everything else needs a person.
const lost=e=>/Unexpected EOF|deadline exceeded/.test(e.message)||
  ['ECONNRESET','ECONNABORTED','ECANCELED','EPIPE','ETIMEDOUT','ENETUNREACH','EHOSTUNREACH','ERR_STREAM_DESTROYED','ERR_STREAM_PREMATURE_CLOSE','ERR_STREAM_WRITE_AFTER_END'].includes(e.code);
const time=s=>s>=5400?(s/3600).toFixed(1)+' h':s>=90?Math.round(s/60)+' min':Math.round(s)+' s';

// The worker keeps the folder available until its owner stops it. A lost
// connection is dialled again, a refusal ends it.
export async function shareModel({dir,pin,maxMbps,id,connect,put,get},{log=console.log,sleep=pause,signal}={}) {
  const limitMbps=speedLimit(maxMbps);
  let delay=1000;
  while(!signal?.aborted) {
    const found=await sharedLayouts(dir,pin);
    let socket,accepted=false;
    const stop=()=>socket?.destroy();
    try {
      if(signal?.aborted) return;
      const link=await connect();
      ({socket}=link);
      if(signal?.aborted) return;
      signal?.addEventListener('abort',stop,{once:true});
      await put(socket,{id,share:1,models:found.shared.map(({layout,have})=>({model:layout.id,sha256:layout.sha256,files:have.length}))});
      const reply=await get(link.read,30000);
      if(reply.accepted!==true) throw Object.assign(Error('Refused by the coordinator. '+plain(reply.reason??'')),{final:reply.retry!==true});
      accepted=true;
      delay=1000;
      log('Sharing '+found.shared.map(({layout,have})=>layout.id+' ('+have.length+' of '+layout.files.length+' files)').join(', ')+' from '+found.root+
        ' with the coordinator only. It can read nothing else. Stop with Ctrl+C');
      let last='';
      await serveShare({socket,read:link.read,put,get},found,{maxMbps:limitMbps,log,progress({file,bytes},sent) {
        const step=file+' '+Math.floor(sent*10/bytes)*10+'%';
        if(step!==last) log(step);
        last=step;
      }});
      log('The coordinator closed the transfer connection');
      await sleep(delay);
    } catch(error) {
      if(signal?.aborted) return;
      if(error.final||error.code==='ERR_SSL_TLSV1_ALERT_NO_APPLICATION_PROTOCOL') throw error.final?error:Error('This coordinator cannot fetch files. Upgrade it',{cause:error});
      log((accepted?'Connection ended. ':'No connection. ')+plain(error)+'. Next try in '+Math.round(delay/1000)+' s');
      await sleep(delay);
      delay=Math.min(30000,delay*2);
    } finally {signal?.removeEventListener('abort',stop);socket?.destroy();}
  }
}

// One transfer at a time. It survives lost connections and restarts of either
// side, because the job is saved and every file continues where it stopped.
export async function fetchDesk({state,save,put,get,busy,enrolled=()=>true,log=console.log,sleep=pause}) {
  const jobFile=join(state,'fetch.local.json'),receiptFile=join(state,'fetched.local.json');
  const shares=new Map();
  let job,closed=false,writing=false,changes=Promise.resolve();

  // Serialize changes to the saved job without holding up cancellation while a
  // transfer is waiting for bytes. A new job can queue while the old one drains.
  function change(fn) {
    const result=changes.then(fn);
    changes=result.catch(()=>{});
    return result;
  }
  function checkOffer(share,{id,model,asked}) {
    if(!share) throw Error('Worker '+id+' does not share a folder now. Its owner starts --worker --share-model DIR');
    if(!share.models.some(m=>m.model===model)) throw Error('Worker '+id+' shares only '+share.models.map(m=>m.model).join(', '));
    if(!share.offers.some(m=>m.model===model&&m.sha256===asked.sha256)) throw Error('Worker '+id+' shares a different layout for '+model);
  }

  function start({id,model,pin,parts,dir,maxMbps}) {
    const asked=askedLayout(model,pin);
    if(asked.files) chooseParts(asked,parts);
    speedLimit(maxMbps);
    return {id,model,pin,parts,dir,maxMbps,asked,state:'waiting for the worker',synced:new Map(),rates:[]};
  }
  const saved=await json(jobFile);
  if(saved) {
    try {
      if(!enrolled(saved.id)) throw Error('Worker is no longer enrolled');
      job=start(saved);
      log('The transfer of '+job.model+' from '+job.id+' continues when that worker shares its folder again');
    } catch(e) {log('Dropped the saved transfer. '+plain(e));await unlink(jobFile);}
  }

  function describe() {
    if(!job) return;
    const {id,model,parts,dir,state,file,total,done=0,rates,error,finished}=job;
    const [first]=rates,latest=rates.at(-1),speed=rates.length>1?(latest[1]-first[1])/(latest[0]-first[0])*1000:0;
    return {id,model,parts,dir,state,...(file&&{file}),...(total!==undefined&&{totalBytes:total,doneBytes:done}),
      ...(!finished&&state==='receiving'&&speed>0&&{mbps:Math.round(speed*8/1e5)/10,secondsLeft:Math.round((total-done)/speed)}),
      ...(error&&{error}),...(finished&&{finished:true})};
  }
  function note(mine,p) {
    if(mine!==job) return; // Cancelled. The last pieces are still arriving.
    const now=performance.now();
    if(p.paused) {job.state='paused, a session is running';job.rates=[];return;}
    if(p.entry) job.file=p.entry.file;
    if(p.checking) {job.state='checking';job.rates=[];}
    if(p.again) {job.done-=job.within;job.within=0;log('Checksum of '+p.entry.file+' is wrong. Receiving that file once more');}
    if(p.finished) {
      job.done+=p.entry.bytes-job.within;
      job.within=0;
      log('Verified '+p.entry.file+'. '+gb(job.done)+' of '+gb(job.total));
    } else if(p.received!==undefined&&!p.again) {
      job.state='receiving';
      if(!job.within) job.rates=[]; // A resumed file starts with bytes that were here already.
      job.done+=p.received-job.within;
      job.within=p.received;
      // The speed of the last half minute.
      if(!job.rates.length||now-job.rates.at(-1)[0]>=1000) job.rates.push([now,job.done]);
      while(job.rates.length>2&&now-job.rates[0][0]>30000) job.rates.shift();
      if(now-(job.logged??0)>=30000) {
        const {mbps,secondsLeft}=describe();
        if(mbps) {job.logged=now;log('Fetched '+gb(job.done)+' of '+gb(job.total)+', '+mbps+' Mbit/s, about '+time(secondsLeft)+' left');}
      }
    }
  }

  async function transfer(link,mine) {
    await put(link.socket,{open:mine.asked.sha256});
    const {layout:text,have}=await get(link.read,silenceMs);
    const layout=openLayout(mine.asked,text),files=chooseParts(layout,mine.parts);
    const receipts=await json(receiptFile)??{};
    const plan=await planFetch(mine.dir,layout,files,receipts,mine.synced);
    if(!Array.isArray(have)) throw Error('Invalid answer from the worker');
    const missing=plan.todo.filter(f=>!f.exists&&!have.includes(layout.files.findIndex(x=>x.file===f.file)));
    if(missing.length) throw Error('The worker has no complete '+missing.map(f=>f.file).join(', '));
    mine.total=files.reduce((n,f)=>n+f.bytes,0);
    mine.done=mine.total-plan.todo.reduce((n,f)=>n+f.bytes,0);
    mine.within=0;
    log('Fetching '+plan.todo.length+' of '+files.length+' files of '+layout.id+' from '+mine.id+' to '+plan.root+', '+gb(plan.need)+' to receive');
    await fetchFiles({...link,put,get},layout,plan,{busy,stopped:()=>closed||mine!==job||mine.cancelled,maxMbps:mine.maxMbps,progress:p=>note(mine,p),
      async receipt(path,value) {receipts[path]=value;await save(receiptFile,receipts);}});
    return 'Complete: '+files.length+' files of '+layout.id+' ('+gb(mine.total)+') in '+plan.root;
  }

  // Runs as long as the worker is connected.
  async function session(id,socket,read,hello) {
    if(shares.has(id)) return put(socket,{accepted:false,retry:true,reason:'An earlier connection of this worker still shares a folder'});
    if(hello.share!==1||!Array.isArray(hello.models)||!hello.models.length||hello.models.length>shareModels.length+1||
       hello.models.some(m=>typeof m?.sha256!=='string'||!/^[a-f0-9]{64}$/.test(m.sha256)||!shareModels.includes(m.model)||!Number.isSafeInteger(m.files)||m.files<1)) throw Error('Invalid offer of model files');
    const link={socket,read},share={offers:hello.models,models:hello.models.map(({model,files})=>({model,files}))};
    shares.set(id,share);
    try {
      await put(socket,{accepted:true});
      log('Worker '+id+' shares '+share.models.map(m=>m.model+' ('+m.files+' files)').join(', ')+'. Fetch with: fetch '+id+' --model '+share.models[0].model+' --parts all --model-dir DIR');
      let spoke=performance.now();
      while(!socket.destroyed&&!closed) {
        if(!writing&&job&&job.id===id&&!job.finished&&!job.error) {
          const mine=job;
          writing=true;
          try {
            checkOffer(share,mine);
            const message=await transfer(link,mine);
            await change(async()=>{
              if(mine!==job) return;
              await unlink(jobFile);
              mine.finished=true;
              mine.state='complete';
              log(message);
            });
          }
          catch(e) {
            // Nothing is outstanding after a cancellation, so the worker can stay.
            if(mine.cancelled&&!socket.destroyed&&/cancelled/.test(e.message)) continue;
            if(mine.cancelled||closed) throw e;
            mine.rates=[];
            if(!lost(e)) {
              await change(async()=>{
                if(mine!==job) return;
                // The error shows last. Whoever sees it earlier still finds the
                // offer of this ending connection, and the next fetch is refused.
                try {await unlink(jobFile);}
                finally {
                  mine.error=plain(e);
                  mine.state='failed';
                  log('Transfer failed. '+mine.error);
                }
              });
            } else {
              mine.state='waiting for the worker';
              log('Transfer interrupted. '+plain(e)+'. It continues when '+id+' is back');
            }
            throw e;
          } finally {writing=false;}
          spoke=performance.now();
        }
        if(performance.now()-spoke>=20000) {
          await put(socket,{beat:1});
          await get(read,silenceMs);
          spoke=performance.now();
        }
        await sleep(200);
      }
    } finally {if(shares.get(id)===share) shares.delete(id);}
  }

  async function command({id,model,pin,parts='all',dir,maxMbps,cancel}) {
    if(cancel) {
      if(!job||job.id!==id||job.finished||job.error) throw Error('No transfer from '+id);
      job.cancelled=true;
      job=undefined;
      await unlink(jobFile);
      return 'Cancelled. Files received so far stay, and the same fetch continues with them';
    }
    if(job&&!job.finished&&!job.error) throw Error('A transfer from '+job.id+' is not finished. Follow it with watch, or use fetch '+job.id+' --cancel');
    if(typeof dir!=='string'||!dir) throw Error('Name the destination with --model-dir');
    const next=start({id,model,pin,parts,dir:resolve(dir),maxMbps});
    checkOffer(shares.get(id),next);
    await save(jobFile,{id,model,pin,parts,dir:next.dir,maxMbps});
    job=next;
    return 'Fetching '+parts+' of '+model+' from '+id;
  }
  const revoke=id=>change(()=>{
    if(job?.id===id&&!job.finished&&!job.error) return command({id,cancel:true});
  });
  return {session,command:message=>change(()=>command(message)),revoke,describe,
    shares:()=>Array.from(shares,([id,{models}])=>({id,models})),close(){closed=true;}};
}

// The command stays until the transfer ends. Stopping it does not stop the
// transfer, which belongs to the server.
export async function followFetch(ask,{log=console.log,sleep=pause}={}) {
  log('Ctrl+C ends this display only. Use fetch CODE --cancel to stop the transfer.');
  let last='',shown=-Infinity;
  for(;;) {
    const {fetch:f}=await ask().catch(cause=>{throw Error('The server stopped. The transfer continues when it runs again and the worker is connected',{cause});});
    if(!f) return log('Transfer cancelled');
    if(f.error) throw Error('Transfer failed. '+f.error);
    if(f.finished) return log('Complete, '+gb(f.totalBytes)+' verified in '+f.dir);
    const key=f.state+f.file;
    if(key!==last||performance.now()-shown>=10000) {
      log([f.state,f.file,f.totalBytes!==undefined&&gb(f.doneBytes)+' of '+gb(f.totalBytes),f.mbps&&f.mbps+' Mbit/s',f.secondsLeft!==undefined&&'about '+time(f.secondsLeft)+' left'].filter(Boolean).join(', '));
      last=key;
      shown=performance.now();
    }
    await sleep(1000);
  }
}
