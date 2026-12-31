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
  // It returns the worker, whose `bell` is the parent's end of the pair to the next one.
  async open(i,start) {
    const {blocks}=this,area=this.#area,bell=this.#bell;
    const fd=this.mode==='pipe'||i===blocks.length-1?null:openArea(this.batchBytes,blocks[i],blocks[i+1],this.dir);
    const receive=area!==undefined&&bell&&!bell.destroyed?{fd:area,bell}:undefined;
    this.#area=fd??undefined;
    this.#bell=undefined;
    let opening;
    try {opening=start(receive||fd!==null?{receive,send:fd===null?undefined:{fd}}:undefined);} finally {
      // The workers hold their own copies now. Ours would hide a dead one.
      if(area!==undefined) closeSync(area);
      bell?.destroy();
    }
    const worker=await opening;
    this.#bell=worker.bell;
    return worker;
  }
  close() {
    if(this.#area!==undefined) closeSync(this.#area);
    this.#bell?.destroy();
    this.#area=this.#bell=undefined;
  }
}

export function startFrame(flags) {
  const b=Buffer.alloc(16);
  b.writeUInt32LE(magic);
  b.writeUInt32LE(flags,4);
  return b;
}
