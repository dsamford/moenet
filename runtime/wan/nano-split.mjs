// Nano uses the same native suffix binding as Flash. Only the enrolled host
// resolves a logical worker to a native ordinal and PCI address. Never accept
// either of those (or a byte allowance) from a remote coordinator.
import {gpuModel,nativeExperts} from './gpu-model.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {routed} from './network.mjs';
import {poolMove,poolPair,poolWorker} from './expert-pool.mjs';
export {poolSource as nanoWorkerSource} from './expert-pool.mjs';

export const nanoExpertBytes=2*768*4096*17/32;
export const nanoIpcBytes=16*2**20;
export const nanoMargin=512*2**20;
const validId=id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d{0,4})$/.test(id)&&+id.slice(6)<65535;
const eligible=w=>w?.backend==='hip'&&w.experts==='int8'&&typeof w.arch==='string'&&w.arch.trim()&&
  ['matrix','dot','dot-wave','baseline'].includes(w.path);

const directHip=(a,b)=>eligible(a)&&eligible(b)&&a.arch===b.arch&&a.path===b.path;
export function compatibleNanoPair(a,b) {
  return a.nanoSplit===true&&b.nanoSplit===true&&typeof a.site==='string'&&a.site.length>0&&a.site===b.site&&
    validId(a.id)&&validId(b.id)&&a.id!==b.id&&
    (directHip(a.worker,b.worker)||poolPair(a.worker,b.worker));
}

// Only advertise the concurrent path we actually priced. A host without
// the matching binary and HIP library continues offering ordinary layers.
export function offersNanoSplit(worker,source=process.env) {
  return source.MOENET_EXPERT_OVERLAP==='1'&&
    ((worker?.nanoExpertSplit===true&&!!eligible(worker))||poolWorker(worker));
}

// One scoped envelope for one host, even when several hosts have Vulkan0.
// Layer numbers are positions in the 28 routed layers, not native block IDs.
export function nanoAssignment(placement,site,profile) {
  const moves=placement.expertMoves?.filter(m=>m.site===site).map(({from,to,layer,firstExpert})=>({from,to,layer,firstExpert}));
  if(!moves?.length) return {};
  if(!nativeExperts(profile)) throw Error('Nano splits need MXFP4');
  return {nanoSplit:{version:1,modelSha256:gpuModel(profile).sha256,moves}};
}

function requireSplit(ok) {
  if(!ok) throw Error('Invalid or unsupported local Nano expert placement');
}
function only(value,names) {
  return value&&typeof value==='object'&&!Array.isArray(value)&&
    Object.keys(value).length===names.length&&names.every(n=>Object.hasOwn(value,n));
}

// Called on a fresh preflight plan after resolving and qualifying local
// workers. The same amended budgets are probed again just before launch.
export function bindNanoSplits(plan,site,role,assignment,source=process.env) {
  if(assignment===undefined) return;
  const local=plan.sites[role],byDevice=new Map(site.workers.map(w=>[w.device,w]));
  requireSplit(plan.layout==='layer-files'&&nativeExperts(plan.profile)&&
    only(assignment,['version','modelSha256','moves'])&&assignment.version===1&&
    assignment.modelSha256===plan.modelSha256&&assignment.modelSha256===gpuModel(site.profile).sha256&&
    Array.isArray(assignment.moves)&&assignment.moves.length>0&&assignment.moves.length*2<=byDevice.size);
  const seen=new Set(),bindings=new Map();
  function resolve(id) {
    const owner=byDevice.get(id),worker=site.natives?.[id];
    requireSplit(validId(id)&&owner&&worker?.id===id&&!seen.has(id)&&offersNanoSplit(worker,source));
    seen.add(id);
    const budget=local.gpus.find(g=>g.index===owner.index);
    requireSplit(budget&&Number.isInteger(worker.index)&&worker.index>=0&&worker.index<65535&&
      worker.pci&&pciAddress(worker.pci)===worker.pci&&!worker.pci.startsWith('metal:')&&
      !Object.values(site.natives).some(w=>w!==worker&&
        (pciAddress(w.pci)===worker.pci||w.backend===worker.backend&&w.index===worker.index)));
    return {id,site:role,nanoSplit:true,owner,worker,budget};
  }
  for(const m of assignment.moves) {
    requireSplit(only(m,['from','to','layer','firstExpert']));
    const a=resolve(m.from),b=resolve(m.to);
    const {layer,firstExpert}=m;
    requireSplit(compatibleNanoPair(a,b)&&Number.isInteger(layer)&&layer>=1&&layer<=routed.length&&
      Number.isInteger(firstExpert)&&firstExpert>=32&&firstExpert<=480&&firstExpert%32===0);
    const block=routed[layer-1],bytes=(512-firstExpert)*nanoExpertBytes;
    requireSplit(a.owner.blocks.at(-1)===block&&a.budget.routedBlocks.at(-1)===block&&a.budget.weightFileBytes>=bytes);
    for(const [device,change] of [[a,-bytes],[b,bytes]]) {
      const g=device.budget;
      g.estimatedWeightAndStateBytes+=change;
      g.remainingBeforeScratchBytes-=change;
      g.expertWeightDelta=change;
      g.expertIpcBytes=nanoIpcBytes;
      g.estimatedVramBytes+=change+nanoIpcBytes;
      local.estimatedVramBytes+=nanoIpcBytes;
    }
    // The pool also serves two equal HIP cards. Only a pair without the
    // pool ABI on both sides still needs the older HIP kernel.
    const pool=poolPair(a.worker,b.worker);
    requireSplit(pool||directHip(a.worker,b.worker)&&a.worker.nanoExpertSplit&&b.worker.nanoExpertSplit);
    bindings.set(a.id,{index:a.owner.index,to:b.owner.index,layer,block,firstExpert,bytes,
      ...(pool?{pool:true,move:poolMove(block,firstExpert,b.worker,a.worker)}:
        {move:[block,firstExpert,b.worker.index,b.worker.pci].join(',')})});
    bindings.set(b.id,{index:b.owner.index});
  }
  return bindings;
}

// MOENET_GPU_MEMORY is emitted last on stderr. Wait for it even when stdout
// has already announced readiness, and reject missing or duplicate evidence.
export function nanoAllocation(binding) {
  const ready=Promise.withResolvers(),lines=[];
  let reports=0,outOfOrder=false;
  return {
    observe(line) {
      if(line.startsWith('MOENET_GPU_EXPERT_MOVE ')) {
        if(reports) outOfOrder=true;
        lines.push(line);
      }
      if(line.startsWith('MOENET_GPU_MEMORY ')) {
        reports++;
        ready.resolve(line);
      }
    },
    async check(limit) {
      const native=await limit(ready.promise,10000);
      requireSplit(reports===1&&!outOfOrder);
      const values=(pattern,line)=>{
        const match=pattern.exec(line);
        requireSplit(match);
        const fields=match.slice(1).map(Number);
        requireSplit(fields.every(Number.isSafeInteger));
        return fields;
      };
      const [weightBytes,stateBytes,scratchBytes]=values(/^MOENET_GPU_MEMORY WEIGHTS (\d+) STATE (\d+) SCRATCH (\d+) HOST (\d+)$/,native);
      const result={weightBytes,stateBytes,scratchBytes};
      requireSplit(weightBytes>0&&stateBytes>0&&lines.length===(binding.move?1:0));
      if(binding.move) {
        const [block,first,weights,scratch]=values(/^MOENET_GPU_EXPERT_MOVE BLOCK (\d+) FIRST (\d+) WEIGHTS (\d+) SCRATCH (\d+) HOST (\d+)$/,lines[0]);
        requireSplit(block===binding.block&&first===binding.firstExpert&&weights===binding.bytes&&scratch>0&&scratch<=nanoIpcBytes);
        result.moved={to:binding.to,layer:binding.layer,firstExpert:first,weightBytes:weights,scratchBytes:scratch};
      }
      return result;
    }
  };
}

// The owner reports helper allocations. Charge them to the receiving GPU
// once, after both processes have finished writing their memory lines.
export function confirmNanoAllocations(site,local,workers,recorder) {
  if(!site.nanoSplits) return;
  const physical=new Map();
  for(const [i,owner] of local.entries()) if(site.nanoSplits.has(owner.device)) {
    const memory=workers[i].nanoMemory;
    requireSplit(memory&&Boolean(memory.moved)===Boolean(site.nanoSplits.get(owner.device).move));
    physical.set(owner.index,{...memory});
  }
  for(const {moved} of physical.values()) if(moved) {
    const receiver=physical.get(moved.to);
    requireSplit(receiver&&!receiver.moved);
    receiver.weightBytes+=moved.weightBytes;
    receiver.scratchBytes+=moved.scratchBytes;
  }
  for(const [index,m] of physical) {
    const budget=site.nanoBudgets.get(index);
    requireSplit(m.weightBytes+m.stateBytes+m.scratchBytes+nanoMargin<=budget);
    recorder?.gpu(index,m);
  }
}
