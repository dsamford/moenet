// Nano uses the same native suffix binding as Flash. Only the enrolled host
// resolves a logical worker to a native ordinal and PCI address. Never accept
// either of those (or a byte allowance) from a remote coordinator.
import {gpuModel,nativeExperts} from './gpu-model.mjs';
import {pciAddress} from './gpu-memory.mjs';
import {routed} from './network.mjs';
import {mixedKernel,poolAllowed,poolMove,poolPair,poolWorker} from './expert-pool.mjs';
import {exactPoolEnv,parsePoolMemory} from './flash-pools.mjs';
import {localMoves} from './private-experts.mjs';

// The variable that tells the owner's worker about its helper.
export const nanoMove=split=>split?.move?{[split.pool?'MNB_EXPERT_POOL_MOVE':'MNB_HIP_EXPERT_MOVE']:split.move}:{};

export {poolSource as nanoWorkerSource} from './expert-pool.mjs';

export const nanoExpertBytes=2*768*4096*17/32;
export const nanoIpcBytes=16*2**20;
export const nanoMargin=512*2**20;
const validId=id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d{0,4})$/.test(id)&&+id.slice(6)<65535;
const eligible=w=>w?.backend==='hip'&&w.experts==='int8'&&typeof w.arch==='string'&&w.arch.trim()&&
  ['matrix','dot','dot-wave','baseline'].includes(w.path);

const directHip=(a,b)=>eligible(a)&&eligible(b)&&a.arch===b.arch&&a.path===b.path;
export function compatibleNanoPair(a,b,inexact) {
  return a.nanoSplit===true&&b.nanoSplit===true&&typeof a.site==='string'&&a.site.length>0&&a.site===b.site&&
    validId(a.id)&&validId(b.id)&&a.id!==b.id&&
    (directHip(a.worker,b.worker)||poolPair(a.worker,b.worker)&&poolAllowed(a.worker,b.worker,inexact));
}

// Only advertise the concurrent path we actually priced. A host without
// the matching binary and HIP library continues offering ordinary layers.
export function offersNanoSplit(worker,source=process.env) {
  return source.MOENET_EXPERT_OVERLAP==='1'&&
    ((worker?.nanoExpertSplit===true&&!!eligible(worker))||poolWorker(worker));
}

export function offersNanoExact(worker,source=process.env) {
  return source.MOENET_EXPERT_OVERLAP==='1'&&worker?.expertAdmissionV2===true&&poolWorker(worker);
}

// Keep workload-derived ID sets out of reports and ordinary coordinator
// logs. The exact assignment is only for that host's control channel.
export function publicNanoPlacement(plan) {
  if(!plan?.expertMoves?.some(m=>m.ids||m.set)) return plan;
  return {...plan,expertMoves:plan.expertMoves.map(({ids,set,...m})=>m)};
}

// One scoped envelope for one host, even when several hosts have Vulkan0.
// Layer numbers are positions in the 28 routed layers, not native block IDs.
export function nanoAssignment(placement,site,profile) {
  const local=placement.expertMoves?.filter(m=>m.site===site);
  if(!local?.length) return {};
  if(!nativeExperts(profile)) throw Error('Nano splits need MXFP4');
  const exact=Array.isArray(local[0].ids),hidden=local[0].set!==undefined;
  const moves=local.map(({from,to,layer,firstExpert,ids,inexact,experts,set})=>{
    requireSplit(Array.isArray(ids)===exact&&(set!==undefined)===hidden&&!(exact&&hidden));
    return {from,to,layer,...(hidden?{experts,set}:exact?{ids}:{firstExpert}),...(inexact===true&&{inexact:true})};
  });
  return {nanoSplit:{version:hidden?3:exact?2:1,modelSha256:gpuModel(profile).sha256,moves}};
}

function requireSplit(ok) {
  if(!ok) throw Error('Invalid or unsupported local Nano expert placement');
}
function only(value,names) {
  return value&&typeof value==='object'&&!Array.isArray(value)&&
    Object.keys(value).length===names.length&&names.every(n=>Object.hasOwn(value,n));
}

function validMove(m,...last) {
  return only(m,['from','to','layer',...last,...(m?.inexact===true?['inexact']:[])]);
}

// Version 2 names logical expert IDs only. Build the admission and the
// physical budget from this host's verified workers before starting any.
function bindExact(plan,site,role,moves,resolve,source) {
  const local=plan.sites[role],workers=Object.values(site.natives??{}),active=new Map();
  function target(id) {
    if(!active.has(id)) {
      const card=resolve(id);
      requireSplit(offersNanoExact(card.worker,source));
      active.set(id,{...card,peers:new Set(),delta:0});
    }
    return active.get(id);
  }
  const devices=site.workers.map(({device:id,blocks})=>({
    id:role+'/'+id,deviceId:id,site:role,worker:site.natives?.[id],
    firstLayer:routed.indexOf(blocks[0])+1,lastLayer:routed.indexOf(blocks.at(-1))+1
  }));
  const localId=id=>role+'/'+id;
  const assigned=new Map(),expertMoves=[];
  for(const m of moves) {
    requireSplit(validMove(m,'ids'));
    const {from,to,layer,ids}=m,a=target(from),b=target(to);
    requireSplit(from!==to&&poolPair(a.worker,b.worker)&&mixedKernel(a.worker,b.worker)===(m.inexact===true)&&
      Number.isInteger(layer)&&layer>=1&&layer<=routed.length&&
      a.owner.blocks.includes(routed[layer-1])&&a.budget.routedBlocks.includes(routed[layer-1])&&
      Array.isArray(ids)&&ids.length>0&&ids.length<=480);
    if(!assigned.has(layer)) assigned.set(layer,{helpers:new Set(),seen:new Set()});
    const {helpers,seen}=assigned.get(layer);
    requireSplit(!helpers.has(to)&&seen.size+ids.length<=480);
    helpers.add(to);
    for(const [i,id] of ids.entries()) {
      requireSplit(Number.isInteger(id)&&id>=0&&id<512&&(!i||id>ids[i-1])&&!seen.has(id));
      seen.add(id);
    }
    const bytes=ids.length*nanoExpertBytes;
    a.delta-=bytes;
    b.delta+=bytes;
    a.peers.add('to/'+to);
    b.peers.add('from/'+from);
    expertMoves.push({site:role,from:localId(from),to:localId(to),layer,ids,experts:ids.length,bytes,...(m.inexact&&{inexact:true})});
  }
  const session={manifestSha256:plan.modelSha256,context:plan.context,rows:plan.prefillRows};
  const bindings=new Map();
  for(const [id,card] of active) {
    const launch=exactPoolEnv({plan:{devices,expertMoves,model:plan.profile},session,
      device:localId(id),workers,model:'nano'});
    const expected=expertMoves.filter(m=>m.from===localId(id));
    requireSplit((launch?.placements.length??0)===expected.length);
    const targets=new Map(expected.map(m=>[m.to,active.get(m.to.slice(role.length+1)).owner.index]));
    bindings.set(id,{index:card.owner.index,exact:true,targets,placements:launch?.placements??[],env:launch?.env});
  }
  for(const {budget:g,delta,peers} of active.values()) {
    requireSplit(g.weightFileBytes+delta>0);
    const ipc=peers.size*nanoIpcBytes;
    g.estimatedWeightAndStateBytes+=delta;
    g.remainingBeforeScratchBytes-=delta;
    g.expertWeightDelta=delta;
    g.expertIpcBytes=ipc;
    g.estimatedVramBytes+=delta+ipc;
    local.estimatedVramBytes+=ipc;
  }
  return bindings;
}

// Called on a fresh preflight plan after resolving and qualifying local
// workers. The same amended budgets are probed again just before launch.
export function bindNanoSplits(plan,site,role,assignment,source=process.env) {
  if(assignment===undefined) return;
  const local=plan.sites[role],byDevice=new Map(site.workers.map(w=>[w.device,w]));
  requireSplit(plan.layout==='layer-files'&&nativeExperts(plan.profile)&&
    only(assignment,['version','modelSha256','moves'])&&[1,2,3].includes(assignment.version)&&
    assignment.modelSha256===plan.modelSha256&&assignment.modelSha256===gpuModel(site.profile).sha256&&
    Array.isArray(assignment.moves)&&assignment.moves.length>0&&
    (assignment.version!==1?assignment.moves.length<=routed.length*(byDevice.size-1):assignment.moves.length*2<=byDevice.size));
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
  if(assignment.version===2) return bindExact(plan,site,role,assignment.moves,resolve,source);
  // Version 3 names digests. The numbers come from this machine's own list, and from
  // here on it is the same as version 2, with every check of it.
  if(assignment.version===3) {
    requireSplit(assignment.moves.every(m=>validMove(m,'experts','set')));
    const own=assignment.moves.map(({experts,...m})=>({...m,experts,site:role}));
    const {expertMoves}=localMoves({expertMoves:own},role,'nano',plan.modelSha256,{source});
    return bindExact(plan,site,role,expertMoves.map(({site:_s,experts:_n,...m})=>m),resolve,source);
  }
  for(const m of assignment.moves) {
    requireSplit(validMove(m,'firstExpert'));
    const a=resolve(m.from),b=resolve(m.to);
    const {layer,firstExpert}=m;
    requireSplit(compatibleNanoPair(a,b,m.inexact)&&mixedKernel(a.worker,b.worker)===(m.inexact===true)&&
      Number.isInteger(layer)&&layer>=1&&layer<=routed.length&&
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
      ...(pool?{pool:true,move:poolMove(block,firstExpert,b.worker,a.worker,m.inexact)}:
        {move:[block,firstExpert,b.worker.index,b.worker.pci].join(',')})});
    bindings.set(b.id,{index:b.owner.index});
  }
  return bindings;
}

// Every split of one owner for the run report, whatever chose the experts.
export function nanoReportSplits(assignment,bindings,device) {
  return assignment.moves.filter(m=>m.from===device).map(({to,layer,ids,experts,firstExpert,set,inexact})=>{
    const n=ids?.length??experts??512-firstExpert;
    // The whole chain receives this report. Only the private assignment
    // needs the stable digest that identifies this set across requests.
    return {to:bindings.get(to).index,layer,experts:n,bytes:n*nanoExpertBytes,kind:set!==undefined?'private':ids?'list':'suffix',
      sameKernel:inexact!==true};
  });
}

// MOENET_GPU_MEMORY is emitted last on stderr. Wait for it even when stdout
// has already announced readiness, and reject missing or duplicate evidence.
export function nanoAllocation(binding) {
  const ready=Promise.withResolvers(),lines=[],poolLines=[];
  let reports=0,outOfOrder=false;
  return {
    observe(line) {
      if(line.startsWith('MOENET_EXPERT_PLACED ')||line.startsWith('MOENET_EXPERT_HELPER_MEMORY ')) {
        if(reports) outOfOrder=true;
        poolLines.push(line);
      }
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
      if(binding.exact&&binding.placements.length) {
        const pools=parsePoolMemory(poolLines,binding.placements);
        requireSplit(pools.length===binding.targets.size);
        result.pools=pools.map(({device,weights,scratch})=>{
          const to=binding.targets.get(device);
          requireSplit(to!==undefined&&scratch<=nanoIpcBytes);
          return {to,weightBytes:weights,scratchBytes:scratch};
        });
      } else requireSplit(!poolLines.length);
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
    const binding=site.nanoSplits.get(owner.device);
    requireSplit(memory&&Boolean(memory.moved)===Boolean(binding.move)&&
      (memory.pools?.length??0)===(binding.targets?.size??0));
    physical.set(owner.index,{...memory});
  }
  // An owner can use several helpers; one helper can carry several owners.
  // Each native pool reports its own physical allocation exactly once.
  for(const memory of physical.values()) {
    for(const pool of memory.pools??[]) {
      const receiver=physical.get(pool.to);
      requireSplit(receiver&&receiver!==memory);
      receiver.weightBytes+=pool.weightBytes;
      receiver.scratchBytes+=pool.scratchBytes;
    }
    delete memory.pools;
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
