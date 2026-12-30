// Checks the size and SHA-256 of several files at once. One thread hashes about
// 1 GB/s, a Flash site has some 220 GB, and SSDs read several times faster.
import {availableParallelism} from 'node:os';
import {join} from 'node:path';
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads';
import {checkFile} from './split.mjs';

const role='moenet-flash-hash',bufferBytes=8*2**20,most=16;

export function hashThreads(value) {
  if(value===undefined) return Math.min(4,availableParallelism());
  if(!Number.isInteger(value)||value<1||value>most) throw Error('"hashThreads" must be an integer from 1 to '+most);
  return value;
}

// The first bad file ends the check. Each thread holds one buffer of 8 MiB.
export async function checkFiles(dir,files,{signal,threads}={}) {
  const queue=files.map(({file,bytes,sha256})=>({file:join(dir,file),bytes,sha256}));
  const count=Math.min(hashThreads(threads),queue.length);
  signal?.throwIfAborted();
  if(count<2) {
    const buffer=Buffer.allocUnsafe(bufferBytes);
    for(const f of queue) await checkFile(f.file,f.bytes,f.sha256,buffer,signal);
    return;
  }
  const workers=[],done=Promise.withResolvers();
  // A thread can stop before anybody waits for the result.
  done.promise.catch(()=>{});
  const stop=()=>done.reject(signal.reason);
  signal?.addEventListener('abort',stop,{once:true});
  try {
    let left=queue.length;
    for(let i=0;i<count;i++) {
      const w=new Worker(new URL(import.meta.url),{workerData:role});
      workers.push(w);
      const next=()=>{const f=queue.shift();if(f) w.postMessage(f);};
      w.on('message',({error})=>{
        if(error) return done.reject(Error(error));
        if(!--left) done.resolve();
        next();
      });
      w.once('error',done.reject);
      w.once('exit',()=>done.reject(Error('A thread that checks files stopped')));
      next();
    }
    await done.promise;
  } finally {
    signal?.removeEventListener('abort',stop);
    await Promise.all(workers.map(w=>w.terminate()));
  }
}

if(!isMainThread&&workerData===role) {
  const buffer=Buffer.allocUnsafeSlow(bufferBytes);
  parentPort.on('message',f=>checkFile(f.file,f.bytes,f.sha256,buffer).then(()=>({}),e=>({error:e.message}))
    .then(r=>parentPort.postMessage(r)));
}
