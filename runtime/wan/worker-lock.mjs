// One worker per state folder may use the cards, Nano or Flash. The owner touches a
// lock file. Another process watches it, because containers can share the folder
// without seeing each other's processes, and because a killed owner leaves it.
import {randomBytes} from 'node:crypto';
import {open,readFile,stat,unlink,utimes} from 'node:fs/promises';
import {hostname} from 'node:os';
import {join} from 'node:path';
import {setTimeout as pause} from 'node:timers/promises';

const mine=new Set();
const gone=e=>{if(e.code!=='ENOENT') throw e;};
const alive=pid=>{try {process.kill(pid,0);return true;} catch(e) {return e.code!=='ESRCH';}};

export async function lockWorker(state,use,{touchMs=2000,watchMs=10000,log=console.error}={}) {
  const file=join(state,'worker.lock'),token=randomBytes(16).toString('hex');
  const taken=owner=>Error('This machine already runs a '+(owner?.use??'worker')+' worker with this state folder. '+
    (owner?.use==='Nano'?'Release the Nano session first and end that worker':'End it first'));
  for(;;) {
    let fd;
    try {fd=await open(file,'wx',0o600);}
    catch(e) {if(e.code!=='EEXIST') throw e;}
    if(fd) {
      try {await fd.writeFile(JSON.stringify({use,token,host:hostname(),pid:process.pid}));}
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
    if(owner?.host===hostname()&&Number.isSafeInteger(owner.pid)&&owner.pid>0) {
      if(alive(owner.pid)) throw taken(owner);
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
