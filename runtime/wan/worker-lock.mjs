// One worker per state folder may use the cards, Nano or Flash. The owner touches a
// lock file. Another process watches it, because containers can share the folder
// without seeing each other's processes, and because a killed owner leaves it.
import {randomBytes} from 'node:crypto';
import {open,readFile,readlink,stat,unlink,utimes} from 'node:fs/promises';
import {hostname,uptime} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';

const mine=new Set();
const gone=e=>{if(e.code!=='ENOENT') throw e;};
// Containers can share a host name but not their processes, and a restarted one
// gives its new process the old number. Linux tells both apart.
const proc=async(name,read=readFile)=>process.platform==='linux'?read('/proc/'+name,'utf8').catch(()=>null):null;
const started=async pid=>(await proc(pid+'/stat'))?.replace(/^.*\) /s,'').split(' ')[19]??null;
async function place() {
  const boot=await proc('sys/kernel/random/boot_id'),space=await proc('self/ns/pid',readlink);
  return [hostname(),boot?.trim(),space].filter(Boolean).join(' ');
}
async function alive({pid,start},touchedMs) {
  try {process.kill(pid,0);} catch(e) {if(e.code==='ESRCH') return false;}
  if(start) {
    // A restricted /proc or a transient read error cannot prove PID reuse.
    const current=await started(pid);
    return current===null||current===start;
  }
  // Windows reuses numbers too. Nobody who last touched the file before this
  // computer started still runs, nor anyone who had our number before us.
  return touchedMs>=Date.now()-(pid===process.pid?process.uptime()*1000+1000:uptime()*1000+60000);
}

export async function lockWorker(state,use,{touchMs=2000,watchMs=10000,log=console.error}={}) {
  const host=await place(),start=await started(process.pid);
  const file=join(state,'worker.lock'),token=randomBytes(16).toString('hex');
  const taken=owner=>Error('This machine already runs a '+(owner?.use??'worker')+' worker with this state folder. '+
    (owner?.use==='Nano'?'Release the Nano session first and end that worker':'End it first'));
  for(;;) {
    let fd;
    try {fd=await open(file,'wx',0o600);}
    catch(e) {if(e.code!=='EEXIST') throw e;}
    if(fd) {
      try {await fd.writeFile(JSON.stringify({use,token,host,pid:process.pid,...(start&&{start})}));}
      finally {await fd.close();}
      break;
    }
    const text=await readFile(file,'utf8').catch(gone),before=await stat(file).catch(gone);
    if(text===undefined||!before) continue;
    let owner;
    try {owner=JSON.parse(text);} catch {} // It may still be writing.
    if(mine.has(owner?.token)) throw taken(owner);
    // A live local owner may be blocked in a slow synchronous GPU call. Missing
    // a heartbeat is not permission to take its cards.
    if(owner?.host===host&&Number.isSafeInteger(owner.pid)&&owner.pid>0) {
      if(await alive(owner,before.mtimeMs)) throw taken(owner);
    } else {
      log('Another worker used this state folder. Checking whether it still runs.');
      let now;
      for(const end=performance.now()+watchMs;performance.now()<end;) {
        await pause(Math.min(500,watchMs/10));
        now=await stat(file).catch(gone);
        if(!now||now.mtimeMs!==before.mtimeMs||now.ino!==before.ino) break;
      }
      if(!now) continue;
      if(now.mtimeMs!==before.mtimeMs||now.ino!==before.ino) throw taken(owner);
    }
    // Its owner is gone. Someone else may have replaced the file meanwhile.
    if(await readFile(file,'utf8').catch(gone)===text) await unlink(file).catch(gone);
  }
  mine.add(token);
  const timer=setInterval(()=>{const t=new Date();utimes(file,t,t).catch(()=>{});},touchMs);
  timer.unref();
  return async()=>{
    clearInterval(timer);
    mine.delete(token);
    if((await readFile(file,'utf8').catch(gone))?.includes(token)) await unlink(file).catch(gone);
  };
}
