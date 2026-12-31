// Shared memory between two neighbouring GPU workers on one Linux machine.
// The parent only prepares it. handoff.hpp describes the workers' side.
import {closeSync,openSync,unlinkSync,writeSync} from 'node:fs';
import {randomBytes} from 'node:crypto';
import {join} from 'node:path';

const magic=Buffer.from('MHO1').readUInt32LE(),slots=4,page=4096;
export const receives=8,sends=16,echo=4;

// '0' keeps every batch on the pipes. 'check' also sends both ends of every
// hand-off to the parent, which compares them byte by byte. That is slower.
export function handoffMode(source=process.env,platform=process.platform) {
  const value=source.MOENET_HANDOFF??'1';
  if(!['0','1','check'].includes(value)) throw Error('MOENET_HANDOFF must be 0, 1 or check');
  return platform==='linux'&&value!=='0'?value==='check'?'check':'shared':'pipe';
}

// `from` and `to` are the first blocks of both workers. Returns a descriptor, or null
// if there is no room. No other user can open the file, and it has no name any more
// when this returns, so nothing is left after a crash.
export function openArea(batchBytes,from,to,dir='/dev/shm') {
  const slotBytes=Math.ceil(batchBytes/page)*page;
  const head=Buffer.alloc(page);
  [magic,slots,slotBytes,from,to].forEach((v,i)=>head.writeUInt32LE(v,4*i));
  const name=join(dir,'moenet-'+randomBytes(16).toString('hex'));
  let fd;
  try {fd=openSync(name,'wx+',0o600);}
  catch {return null;}
  try {
    unlinkSync(name);
    // Write every page now. A sparse file would only fail inside a worker.
    const fill=(data,at)=>{for(let n=0;n<data.length;) n+=writeSync(fd,data,n,data.length-n,at+n);};
    fill(head,0);
    const empty=Buffer.alloc(slotBytes);
    for(let i=0;i<slots;i++) fill(empty,page+i*slotBytes);
    return fd;
  } catch {
    closeSync(fd);
    return null;
  }
}

// Descriptors 3 to 6 of a worker with neighbours: area and bell on each side.
export function handoffStdio({receive,send}={}) {
  if(!receive&&!send) return 'pipe';
  return ['pipe','pipe','pipe',...(receive?[receive.fd,receive.bell]:['ignore','ignore']),
    ...(send?[send.fd,'pipe']:['ignore','ignore'])];
}

// The areas between the workers of one site, which start in order. `blocks` are their
// first blocks.
export class Neighbours {
  #area;#bell;
  constructor(mode,batchBytes,blocks,dir) {Object.assign(this,{mode,batchBytes,blocks,dir});}
  // `start` gets the descriptors of worker i and has to spawn it before it first waits.
  // `full` counts the pairs that had no room and stay on the pipes.
  #start(i,start) {
    const {blocks}=this,area=this.#area,bell=this.#bell,wanted=this.mode!=='pipe'&&i<blocks.length-1;
    const fd=wanted?openArea(this.batchBytes,blocks[i],blocks[i+1],this.dir):null;
    if(wanted&&fd===null) this.full=(this.full??0)+1;
    const receive=area!==undefined&&bell&&!bell.destroyed?{fd:area,bell}:undefined;
    this.#area=fd??undefined;
    this.#bell=undefined;
    try {return start(receive||fd!==null?{receive,send:fd===null?undefined:{fd}}:undefined);} finally {
      // The workers hold their own copies now. Ours would hide a dead one.
      if(area!==undefined) closeSync(area);
      bell?.destroy();
    }
  }
  // It returns the worker, whose `bell` is the parent's end of the pair to the next one.
  async open(i,start) {
    const worker=await this.#start(i,start);
    this.#bell=worker.bell;
    return worker;
  }
  // The same for workers that load side by side: `start` returns the worker at once.
  launch(i,start) {
    const worker=this.#start(i,start);
    this.#bell=worker.bell;
    return worker;
  }
  close() {
    if(this.#area!==undefined) closeSync(this.#area);
    this.#bell?.destroy();
    this.#area=this.#bell=undefined;
  }
}

// Only the first worker of each shared chain reads stream marks from its parent.
// If that worker cannot start marks, the first recorder needs its own pipe.
// Once started, marks pass through intermediate workers even without a recorder.
export async function joinStages(stages,mode) {
  let marked=false;
  const shared=stages.map((s,i)=>{
    const use=mode!=='pipe'&&i>0&&stages[i-1].canSend===true&&s.canReceive===true&&(!s.canMark||marked);
    if(!use) marked=s.canMark===true;
    return use;
  });
  for(const [i,s] of stages.entries()) if(shared[i]||shared[i+1])
    await s.join(shared[i],shared[i+1]?stages[i+1]:undefined,mode==='check');
  if(mode!=='pipe') for(const [i,s] of stages.entries()) if(i&&!shared[i])
    console.error('No shared memory between '+stages[i-1].id+' and '+s.id+'. Their batches go through the pipes');
  return shared.map((v,i)=>i?v?'shared':'pipe':undefined);
}

export function startFrame(flags) {
  const b=Buffer.alloc(16);
  b.writeUInt32LE(magic);
  b.writeUInt32LE(flags,4);
  return b;
}
