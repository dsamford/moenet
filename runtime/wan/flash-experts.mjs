// Same-site partitioning of the two routed MXFP4 matrices only. Keep the
// router, normalized output projection, shared FFN, KV and state on the owner.
// These helpers do not enable a model or select a fallback execution backend.
import {pciAddress} from './gpu-memory.mjs';
import {poolAllowed,poolMove,poolPair,poolWorker} from './expert-pool.mjs';
import {createHash} from 'node:crypto';
import {open} from 'node:fs/promises';
import {join} from 'node:path';
import {flashGeometry as g,flashId} from './flash-model.mjs';
import {checkFlashManifest,expertMatrixBytes,flashPins} from './flash-expert-pins.mjs';
export {checkFlashManifest} from './flash-expert-pins.mjs';

const {experts:N,topK:K,latent:D}=g;
const maxRows=16,scale=Math.fround(3.16),f=Math.fround;
const inRange=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;

function pin(layer) {
  if(!inRange(layer,1,flashPins.layers.length)) throw Error('Invalid Flash routed layer');
  return flashPins.layers[layer-1];
}

// Every pair that advertises the pool ABI and an explicit path on both
// physical devices uses the pool, two equal HIP cards included: it stages
// only the delegated jobs. The older HIP kernel serves the other HIP pairs.
// A compatible price for the exact direction is checked by the planner.
export function flashPair(a,b,inexact) {
  const x=a.worker,y=b.worker;
  if(a===b||a.site!==b.site||a.expertIpc===false||b.expertIpc===false||
     !x||!y||x.expertIpc===false||y.expertIpc===false) return;
  const from=pciAddress(a.pci),to=pciAddress(b.pci);
  if(from&&to&&from!==to&&!from.startsWith('metal:')&&!to.startsWith('metal:')&&poolPair(x,y)&&poolAllowed(x,y,inexact)) return 'pool';
  if(x.backend==='hip'&&y.backend==='hip'&&x.arch&&x.arch===y.arch&&x.path===y.path&&
     (x.path===undefined||['matrix','dot','baseline'].includes(x.path))&&
     [x,y].every(w=>w.experts===undefined||w.experts==='int8')) return 'hip';
}

// Exact plans partition by logical expert ID. Keep the owner first, then
// each helper once, even when their IDs interleave in the model file.
function exactRanges(plan,cards,owner,layer) {
  const groups=new Map();
  for(const m of plan.expertMoves) {
    const a=cards.get(m.from),b=cards.get(m.to);
    if(!a||!b||a===b||a.site!==m.site||b.site!==m.site||
       !inRange(m.layer,a.firstLayer,a.lastLayer)||m.pool!==1||(!plan.expertCostMs&&m.set===undefined)||
       !poolPair(a.worker,b.worker)||!flashPair(a,b,m.inexact)||!pciAddress(a.pci)||!pciAddress(b.pci)||
       pciAddress(a.pci)===pciAddress(b.pci)||m.firstExpert!==undefined||
       (m.set===undefined?!Array.isArray(m.ids)||m.ids.length!==m.experts:m.ids!==undefined||!/^[a-f0-9]{64}$/.test(m.set))||
       !inRange(m.experts,1,N-1)||
       m.bytes!==m.experts*2*expertMatrixBytes)
      throw Error('Invalid exact Flash expert move');
    if(!groups.has(m.layer)) groups.set(m.layer,{helpers:new Map(),taken:new Set(),sets:new Map()});
    const {helpers,taken,sets}=groups.get(m.layer);
    if(helpers.has(m.to)||sets.has(m.to)) throw Error('Duplicate Flash expert helper');
    // A private set: everyone knows how many, only its machine knows which.
    if(m.set!==undefined) {sets.set(m.to,m);continue;}
    let prev=-1;
    for(const id of m.ids) {
      if(!inRange(id,prev+1,N-1)||taken.has(id)) throw Error('Invalid or repeated Flash expert ID');
      taken.add(id);
      prev=id;
    }
    if(taken.size===N) throw Error('Flash owner must retain experts');
    helpers.set(m.to,m.ids);
  }
  const assigned=groups.get(layer);
  if(!assigned) return;
  const {helpers,taken,sets}=assigned;
  if(sets.size) {
    const away=[...sets.values()].reduce((n,m)=>n+m.experts,0);
    if(helpers.size||away>=N) throw Error('Invalid private Flash expert sets');
    return [[owner.id,null,N-away],...Array.from(sets.values(),m=>[m.to,m.set,m.experts])].map(([device,set,experts])=>
      ({device,layer,set,experts,matrixBytes:expertMatrixBytes*experts}));
  }
  const kept=Array.from({length:N},(_,i)=>i).filter(id=>!taken.has(id));
  return [[owner.id,kept],...helpers].map(([device,ids])=>({device,layer,ids:Object.freeze([...ids]),
    experts:ids.length,matrixBytes:expertMatrixBytes*ids.length}));
}

function includesExpert(range,id) {
  if(range.set!==undefined) throw Error('The expert numbers of a private set are missing');
  return range.ids?range.ids.includes(id):inRange(id,range.firstExpert,range.firstExpert+range.experts-1);
}

// The original suffix mode still permits just one pair per GPU. Device
// IDs are site-qualified, e.g. lab/Vulkan0.
export function expertRanges(plan,layer) {
  const {upOffset,downOffset}=pin(layer);
  if(plan?.model!==flashId||plan.fits!==true||!Array.isArray(plan.devices)||!Array.isArray(plan.expertMoves??[]))
    throw Error('Expected a feasible Flash plan');
  const cards=new Map();
  let start=1;
  for(const d of plan.devices) {
    if(typeof d?.site!=='string'||!d.site||d.site.includes('/')||
       typeof d.deviceId!=='string'||!d.deviceId||d.deviceId.includes('/')||d.id!==d.site+'/'+d.deviceId||cards.has(d.id)||
       d.firstLayer!==start||!inRange(d.lastLayer,start,flashPins.layers.length))
      throw Error('Invalid Flash site or layer coverage');
    start=d.lastLayer+1;
    cards.set(d.id,d);
  }
  if(start!==flashPins.layers.length+1) throw Error('Incomplete Flash layer coverage');
  const owner=plan.devices.find(d=>d.lastLayer>=layer);
  const exact=plan.expertMoves?.some(m=>m.ids!==undefined||m.set!==undefined);
  if(exact) {
    const ranges=exactRanges(plan,cards,owner,layer);
    if(ranges) return ranges;
  }
  let move;
  const paired=new Set();
  const available=d=>d.expertIpc!==false&&d.worker?.expertIpc!==false&&
    ['hip','cuda','sycl'].includes(d.worker?.backend)&&typeof d.worker.arch==='string'&&d.worker.arch.trim();
  for(const m of exact?[]:plan.expertMoves??[]) {
    const donor=cards.get(m.from),receiver=cards.get(m.to);
    if(!donor||!receiver||receiver===donor||paired.has(m.from)||paired.has(m.to)||
       donor.site!==m.site||receiver.site!==m.site||donor.lastLayer!==m.layer||
       !available(donor)||!available(receiver)||
       (m.pool===undefined?donor.worker.backend!==receiver.worker.backend||donor.worker.arch!==receiver.worker.arch:
         m.pool!==1||!plan.expertCostMs||flashPair(donor,receiver,m.inexact)!=='pool')||
       !inRange(m.firstExpert,1,N-1)||m.firstExpert%32||m.experts!==N-m.firstExpert||
       m.bytes!==m.experts*2*expertMatrixBytes)
      throw Error('Invalid same-host Flash expert move');
    paired.add(m.from);
    paired.add(m.to);
    if(m.layer===layer) move=m;
  }
  function range(device,firstExpert,experts) {
    const offset=expertMatrixBytes*firstExpert;
    return {device,layer,firstExpert,experts,matrixBytes:expertMatrixBytes*experts,
      upOffset:upOffset+offset,downOffset:downOffset+offset};
  }
  const ranges=[range(owner.id,0,move?.firstExpert??N)];
  if(move) ranges.push(range(move.to,move.firstExpert,move.experts));
  return ranges;
}

// Translate a site-qualified logical suffix into the native host's
// binding. Indices and PCI addresses are resolved exclusively from the
// local matchNative inventory. Native ordinals are scoped to a backend.
export function flashMoveEnv(plan,device,workers) {
  const card=plan?.devices?.find(d=>d.id===device);
  if(!card) throw Error('Unknown Flash move device');
  expertRanges(plan,card.firstLayer); // validate all moves, not just this pair
  const move=plan.expertMoves?.find(m=>m.from===device||m.to===device);
  if(!move) return {};
  if(move.ids||move.set!==undefined) {
    if(plan.expertMoves.some(m=>m.from===device)) throw Error('Exact Flash moves require native pool admission');
    return {}; // Only the owner opens this card's incoming pool.
  }
  if(!Array.isArray(workers)) throw Error('Missing native Flash inventory');
  const pool=move.pool===1;
  function resolve(id) {
    const d=plan.devices.find(v=>v.id===id);
    const local=workers.filter(w=>w?.id===d.deviceId);
    const w=local[0],pci=pciAddress(w?.pci);
    if(local.length!==1||!/^Vulkan(0|[1-9]\d*)$/.test(d.deviceId)||Number(d.deviceId.slice(6))>=65535||
       w.backend!==d.worker.backend||w.arch!==d.worker.arch||
       (pool?!poolWorker(w):w.backend!=='hip'||!['matrix','dot','baseline'].includes(w.path))||
       (d.worker.path!==undefined&&w.path!==d.worker.path)||
       (w.experts!==undefined&&w.experts!=='int8')||(d.worker.experts!==undefined&&d.worker.experts!=='int8')||
       (w.site!==undefined&&w.site!==d.site)||w.expertIpc===false||!inRange(w.index,0,65534)||
       typeof w.pci!=='string'||!pci||[d.pci,d.worker.pci].some(p=>p!==undefined&&pciAddress(p)!==pci)||
       workers.some(other=>other!==w&&(pciAddress(other?.pci)===pci||
         (other?.backend===w.backend&&other.index===w.index))))
      throw Error('Incompatible native Flash '+(pool?'pool':'HIP')+' expert device '+id);
    return {...w,pci};
  }
  const from=resolve(move.from),to=resolve(move.to);
  if(pool) {
    const value=poolMove(pin(move.layer).routed,move.firstExpert,to,from,move.inexact);
    return device===move.from?{MNB_EXPERT_POOL_MOVE:value}:{};
  }
  if(from.path!==to.path) throw Error('Native Flash HIP expert paths differ');
  if(device!==move.from) return {}; // the owning process opens the peer GPU
  return {MNB_HIP_EXPERT_MOVE:[pin(move.layer).routed,move.firstExpert,to.index,to.pci].join(',')};
}

async function readAt(fd,position,size,signal) {
  const buffer=Buffer.allocUnsafe(size);
  for(let i=0;i<size;) {
    signal?.throwIfAborted();
    const {bytesRead}=await fd.read(buffer,i,size-i,position+i);
    if(!bytesRead) throw Error('Truncated Flash expert data');
    i+=bytesRead;
  }
  signal?.throwIfAborted();
  return buffer;
}

// Low-level bounded read for an already verified layer handle. No file
// paths, offsets or buffer lengths come from an IPC job.
export async function readFlashExpert(fd,layer,id,signal) {
  const p=pin(layer);
  if(!inRange(id,0,N-1)) throw Error('Invalid Flash expert ID');
  const offset=id*expertMatrixBytes;
  const up=await readAt(fd,p.upOffset+offset,expertMatrixBytes,signal);
  const down=await readAt(fd,p.downOffset+offset,expertMatrixBytes,signal);
  return {up,down};
}

// Local loader. The caller authenticates the layout first. Hash both the
// regenerated header and the full file through the handle used for reads.
export async function openFlashExperts({dir,manifest,plan,layer,device,signal}) {
  signal?.throwIfAborted();
  const p=pin(layer);
  const expected=checkFlashManifest(manifest).layers[layer-1].sha256;
  const range=expertRanges(plan,layer).find(r=>r.device===device);
  if(!range) throw Error('No Flash experts assigned to this device');
  if(range.set!==undefined) throw Error('This loader cannot read a private Flash expert set');
  const fd=await open(join(dir,p.file),'r');
  try {
    const info=await fd.stat();
    if(!info.isFile()||info.size!==p.bytes) throw Error('Wrong Flash layer size');
    const header=await readAt(fd,0,p.headerBytes,signal);
    const hash=createHash('sha256').update(header);
    if(hash.copy().digest('hex')!==p.headerSha256) throw Error('Wrong Flash layer header');
    const buf=Buffer.allocUnsafe(8*1024**2);
    for(let i=p.headerBytes;i<p.bytes;) {
      signal?.throwIfAborted();
      const {bytesRead}=await fd.read(buf,0,Math.min(buf.length,p.bytes-i),i);
      if(!bytesRead) throw Error('Truncated Flash layer');
      hash.update(buf.subarray(0,bytesRead));
      i+=bytesRead;
    }
    if(hash.digest('hex')!==expected) throw Error('Wrong Flash layer checksum');
    signal?.throwIfAborted();
    return {
      ranges:[Object.freeze(range)],
      async read(id,abort) {
        if(!includesExpert(range,id)) throw Error('Unassigned Flash expert');
        return readFlashExpert(fd,layer,id,abort);
      },
      close:()=>fd.close()
    };
  } catch(error) {await fd.close();throw error;}
}

function floats(a,n,name) {
  if(!(a instanceof Float32Array)||a.length!==n||!a.every(Number.isFinite))
    throw Error('Invalid Flash '+name);
  return a;
}

// Flash selects by corrected logits, using lower IDs first at a tie.
// The weights use the original logits. Keep each row's top-k order fixed
// through reduction even when the devices finish in a different order.
export function flashRoutes(logits,bias) {
  const rows=logits?.length/N;
  if(!inRange(rows,1,maxRows)) throw Error('Invalid Flash router rows');
  floats(logits,rows*N,'logits');
  floats(bias,N,'bias');
  const ids=new Uint16Array(rows*K),weights=new Float32Array(rows*K);
  const scores=new Float32Array(K);
  for(let t=0;t<rows;t++) {
    const start=t*K;
    scores.fill(-Infinity);
    for(let id=0;id<N;id++) {
      const score=f(logits[t*N+id]+bias[id]);
      if(!Number.isFinite(score)) throw Error('Nonfinite Flash router score');
      if(score<=scores[K-1]) continue;
      let k=K-1;
      while(k>0&&score>scores[k-1]) {
        scores[k]=scores[k-1];
        ids[start+k]=ids[start+k-1];
        k--;
      }
      scores[k]=score;
      ids[start+k]=id;
    }
    let sum=0;
    for(let i=start;i<start+K;i++) {
      weights[i]=1/(1+Math.exp(-logits[t*N+ids[i]]));
      sum+=weights[i];
    }
    sum=Math.max(f(sum),2**-14);
    for(let i=start;i<start+K;i++) weights[i]=f(weights[i]/sum)*scale;
  }
  return {ids,weights,rows};
}

// Compact each device's rows. A peer receives only its participating
// latent vectors and selected IDs, never all router logits or any KV.
function pack(range,ids,latent) {
  const slots=[],source=[],row=[];
  for(let i=0;i<ids.length;i++) {
    if(!includesExpert(range,ids[i])) continue;
    const t=Math.floor(i/K);
    if(source.at(-1)!==t) source.push(t);
    row.push(source.length-1);
    slots.push(i);
  }
  if(!slots.length) return;
  const input=new Float32Array(source.length*D);
  source.forEach((t,i)=>input.set(latent.subarray(t*D,(t+1)*D),i*D));
  const job={device:range.device,layer:range.layer,ids:Uint16Array.from(slots,i=>ids[i]),
    row:Uint8Array.from(row),latent:input};
  return {slots,job};
}

function validateJob(job,device,range) {
  const n=job?.ids?.length,rows=job?.latent?.length/D;
  if(job?.device!==device||!inRange(rows,1,maxRows)||!inRange(n,rows,K*rows)||
     !(job.ids instanceof Uint16Array)||!(job.row instanceof Uint8Array)||job.row.length!==n)
    throw Error('Invalid Flash expert IPC batch');
  pin(job.layer);
  floats(job.latent,rows*D,'expert inputs');
  const seen=new Set();
  let row=-1;
  for(let i=0;i<n;i++) {
    const id=job.ids[i],r=job.row[i];
    if(r===row+1) {row=r;seen.clear();}
    if(r!==row||r>=rows||seen.has(id)||seen.size>=K||id>=N||
       (range&&!includesExpert(range,id)))
      throw Error('Invalid Flash expert IPC assignment');
    seen.add(id);
  }
  if(row!==rows-1) throw Error('Missing Flash expert IPC row');
}

// Map<qualified GPU ID, async (job,{signal})=>Float32Array>. The evaluator
// emits one UNWEIGHTED down projection per (row, expert), in job order.
// Return the weighted latent sum before routed RMS and latent up projection.
export async function runFlashExperts({plan,layer,latent,logits,bias,evaluators,signal}) {
  signal?.throwIfAborted();
  const ranges=expertRanges(plan,layer);
  const {ids,weights,rows}=flashRoutes(logits,bias);
  floats(latent,rows*D,'latent');
  const work=ranges.map(r=>pack(r,ids,latent)).filter(Boolean);
  for(const {job} of work) if(typeof evaluators?.get(job.device)!=='function')
    throw Error('Missing Flash expert evaluator for '+job.device);
  const controller=new AbortController();
  const stop=signal?AbortSignal.any([controller.signal,signal]):controller.signal;
  const vectors=new Array(ids.length);
  let cancel;
  try {
    const aborted=new Promise((_,reject)=>{
      cancel=()=>reject(stop.reason);
      stop.addEventListener('abort',cancel,{once:true});
    });
    await Promise.race([aborted,Promise.all(work.map(async({job,slots})=>{
      const out=await evaluators.get(job.device)(job,{signal:stop});
      floats(out,slots.length*D,'expert results');
      slots.forEach((slot,k)=>{vectors[slot]=out.subarray(k*D,(k+1)*D);});
    }))]);
    const sum=new Float32Array(rows*D);
    for(let i=0;i<ids.length;i++) {
      const start=Math.floor(i/K)*D,vector=vectors[i],weight=weights[i];
      for(let j=0;j<D;j++) sum[start+j]+=f(vector[j]*weight);
    }
    return floats(sum,rows*D,'routed output');
  } catch(error) {
    controller.abort(error);
    throw error;
  } finally {stop.removeEventListener('abort',cancel);}
}

// A dedicated child_process.fork(...,{serialization:'advanced'}) IPC pipe.
// One request in flight per endpoint. A timeout or aborted job invalidates
// this pipe and its session. Never accept a late reply in another batch.
const protocol='moenet-flash-expert-v1';

export function expertIpc(child,{device,timeoutMs=30000}) {
  if(!child?.connected||typeof child.send!=='function'||!device||!inRange(timeoutMs,1,600000))
    throw Error('Invalid Flash IPC endpoint');
  let sequence=0,pending,closed;
  function close(reason=Error('Flash expert IPC closed')) {
    if(closed) return;
    closed=reason;
    child.off('message',receive);
    child.off('disconnect',lost);
    child.off('exit',lost);
    pending?.finish(reason);
    if(child.connected) child.disconnect();
  }
  function lost() {close(Error('Flash expert IPC disconnected'));}
  function receive(msg) {
    if(!pending||msg?.protocol!==protocol||msg.seq!==sequence||msg.device!==device||
       msg.layer!==pending.layer||msg.failed) return close(Error('Flash expert IPC failed or mismatched'));
    try {pending.finish(null,floats(msg.out,pending.length,'IPC output'));}
    catch(error) {close(error);}
  }
  child.on('message',receive);
  child.on('disconnect',lost);
  child.on('exit',lost);
  child.on('error',close);
  async function submit(job,{signal}={}) {
    if(closed) throw closed;
    if(pending) throw Error('Flash expert IPC already busy');
    signal?.throwIfAborted();
    validateJob(job,device);
    return new Promise((resolve,reject)=>{
      const abort=()=>close(signal.reason??Error('Flash expert IPC aborted'));
      const timer=setTimeout(()=>close(Error('Flash expert IPC timed out')),timeoutMs);
      signal?.addEventListener('abort',abort,{once:true});
      pending={layer:job.layer,length:job.ids.length*D,finish(error,out) {
        clearTimeout(timer);
        signal?.removeEventListener('abort',abort);
        pending=undefined;
        if(error) reject(error); else resolve(out);
      }};
      const {layer,ids,row,latent}=job;
      try {
        child.send({protocol,seq:++sequence,job:{device,layer,ids,row,latent}},error=>{
          if(error) close(error);
        });
      } catch(error) {close(error);}
    });
  }
  submit.close=close;
  return submit;
}

// Give the child its approved plan and device at launch. Never accept
// peer-provided ownership, tensor locations or callback names from a job.
export function serveExpertIpc({plan,device,evaluate}) {
  if(!process.connected||typeof process.send!=='function'||typeof evaluate!=='function')
    throw Error('Flash evaluator needs a dedicated fork IPC pipe');
  const ranges=new Map();
  for(const {layer} of flashPins.layers) {
    const range=expertRanges(plan,layer).find(r=>r.device===device);
    if(range) ranges.set(layer,range);
  }
  if(!ranges.size) throw Error('Unknown Flash expert IPC device');
  let sequence=0,busy=false;
  const controller=new AbortController();
  function close() {
    process.off('message',receive);
    controller.abort();
    if(process.connected) process.disconnect();
  }
  async function receive(msg) {
    if(busy||msg?.protocol!==protocol||msg.seq!==sequence+1) return close();
    busy=true;
    const {seq,job}=msg;
    sequence=seq;
    const reply={protocol,seq,device,layer:job?.layer};
    try {
      const range=ranges.get(job?.layer);
      if(!range) throw Error('Unknown Flash IPC layer');
      validateJob(job,device,range);
      const n=job.ids.length*D;
      const out=await evaluate(job,{signal:controller.signal});
      reply.out=new Float32Array(floats(out,n,'expert output'));
    } catch {reply.failed=true;}
    busy=false;
    if(!process.connected) return;
    try {
      process.send(reply,error=>{if(error||reply.failed) close();});
    } catch {close();}
  }
  process.on('disconnect',close);
  process.on('message',receive);
  return close;
}
