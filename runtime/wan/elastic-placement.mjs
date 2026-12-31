// Pure placement on one immutable probe snapshot. The caller rechecks the
// selected IDs, PCI identities and budgets before loading any GPU. Omitted
// cards stay enrolled and can be reconsidered on the next fresh probe.
import {nativeExperts} from './gpu-model.mjs';
import {maxCards} from './layer-files.mjs';
import {nanoResidentStages,repriceNanoLayout} from '../../tools/gpu-plan.mjs';
import {residentKeepRatio} from './resident-experts.mjs';
import {routed} from './network.mjs';
import {chooseAfterUnload} from '../../tools/gpu-benchmark.mjs';

const margin=512*2**20; // same physical free-memory cushion as chooseAfterUnload

// Model-independent admission. A requested machine must actually own layers.
// Device ordinals are local to a machine, never usable as machine identities.
export function selectMachines(machines,include=[],exclude=[]) {
  const byId=new Map(machines.map(m=>[m.id,m]));
  if(byId.size!==machines.length||!machines.length) throw Error('Expected one or more different machines');
  for(const list of [include,exclude]) {
    if(!Array.isArray(list)||list.some(id=>typeof id!=='string'||!id.trim()))
      throw Error('Expected a list of machine IDs');
    for(const id of list) if(!byId.has(id)) throw Error('Machine '+id+' is not ready');
  }
  if(include.some(id=>exclude.includes(id))) throw Error('A machine cannot be both included and excluded');
  const pool=machines.filter(m=>!exclude.includes(m.id));
  const required=new Set(include);
  const admits=ids=>[...required].every(id=>ids.includes(id))&&ids.every(id=>byId.has(id)&&!exclude.includes(id));
  return {byId,pool,required,admits};
}

export const cardBudget=card=>Math.min(card.freeBytes,card.vramLimitBytes??card.freeBytes);

// Use the same estimate for an unmeasured card in every subset. Otherwise
// excluding a slow Linux card could make Windows look faster. The median
// limits the effect of an outlier. Estimates never become reported timings.
function estimate(devices) {
  const times=devices.slice(1).map(d=>d.layerMs).filter(t=>t!==undefined).sort((a,b)=>a-b);
  if(!times.length) return devices[0].layerMs;
  const m=times.length>>1;
  return times.length%2?times[m]:(times[m-1]+times[m])/2;
}

// Balance relative changes in pipeline cycle time (peak) and serial
// decode work (sum). This is a ranking heuristic, not a latency prediction.
// The log form keeps the product finite across different time scales.
const score=(peak,work)=>Math.log(peak)+Math.log(work);

// Compare prefill throughput against serial generation. A helper's incoming
// jobs can limit throughput, but their elapsed time is already in the owner.
export function layoutScore(plan,estimate,costs=plan.expertCostMs) {
  return score(estimate?.batchMs??Math.max(...(plan.expertPrefillMs??costs),...(plan.expertServiceMs??[])),
    estimate?.roundMs??costs.reduce((n,v)=>n+v,0));
}

// Every active stage needs one layer. The rest can do no better than
// the fastest rate. At least one stage gets ceil(layers / stages) layers.
// A suboptimal bound only costs extra planning, never a missed optimum.
function lowerBound(rates,layerCount) {
  const min=Math.min(...rates);
  const work=rates.reduce((n,r)=>n+r,0)+(layerCount-rates.length)*min;
  const peak=Math.max(...rates,Math.ceil(layerCount/rates.length)*min,
    layerCount/rates.reduce((n,r)=>n+1/r,0));
  return score(peak,work);
}

function prefer(a,b) {
  if(!b) return true;
  if(a.safe!==b.safe) return a.safe;
  if(a.score!==b.score) return a.score<b.score;
  if(a.work!==b.work) return a.work<b.work;
  if(a.indices.length!==b.indices.length) return a.indices.length<b.indices.length;
  if(a.spare!==b.spare) return a.spare>b.spare;
  // Keep the first devices in the operator's order on an exact tie.
  const k=a.indices.findIndex((index,i)=>index!==b.indices[i]);
  return k>=0&&a.indices[k]<b.indices[k];
}

// A roster can stay constant while the optimizer swaps two cuts for a
// single byte of extra slack. Reprice the actual previous split against
// this probe, including current caps, worker reserves, KV and output head.
function priorSplit(plan,options,devices) {
  const {previous}=options;
  const counts=previous.layerCounts;
  const [first,last]=plan.windowsRange??[plan.layerCounts[0],plan.layerCounts[0]];
  if(!Array.isArray(counts)||counts.length!==plan.devices.length||counts[0]<first||counts[0]>last||
     plan.devices.some((_,i)=>!Number.isSafeInteger(counts[i])||counts[i]<1)||
     counts.reduce((s,n)=>s+n,0)!==routed.length) return;
  // Repricing may return a different move set or just whole layers. Never
  // retain another cut's prices when comparing against the incumbent.
  const {expertMoves,expertCostMs,expertPrefillMs,expertServiceMs,...whole}=plan;
  if(!expertMoves&&!previous.expertMoves&&counts.every((n,i)=>n===plan.layerCounts[i])) return plan;
  const incumbent=repriceNanoLayout({...options,devices},plan,previous);
  if(!incumbent) return;
  const times=incumbent.devices.map(d=>d.stageMs);
  return {...whole,layerCounts:counts,...incumbent,
    ...(plan.linuxBottleneckMs!==null&&{linuxBottleneckMs:Math.max(...times.slice(1))}),
    ...(plan.bottleneckMs!=null&&{bottleneckMs:Math.max(...times)})};
}

// Prefer the existing cuts, then the existing roster, only within a
// single tolerance of the best current option. Never stack tolerances.
export function chooseElastic(options) {
  const {layers,profile}=options;
  // Registration verifies both full caches before granting the layer-file
  // capability. Never widen a partial range or fall back to segment files.
  if(!nativeExperts(profile)||layers?.localCards!==1||
     (layers.remoteFrom!==undefined&&layers.remoteFrom!==0)||
     (layers.localTo!==undefined&&layers.localTo!==routed.length))
    throw Error('Elastic placement requires one local GPU and all 28 MXFP4 layer files on both sites');
  const priced=options.expertPlan&&nanoResidentStages(options,options.devices);
  if(options.expertPlan?.exact?.fixed.length&&!priced) throw Error('Fixed Nano expert placement needs matching card prices');
  return rankGpuSubsets(options.expertPlan&&!priced?{...options,expertPlan:undefined}:options,
    routed.length,chooseAfterUnload,priorSplit);
}

// Reuse the subset search, lower bound and stability policy for offline
// model adapters. Only chooseElastic admits the registered Nano protocol.
export function rankGpuSubsets(options,layerCount,place,reprice,limit=maxCards,{eligible,estimateCost}={}) {
  const {devices,previous}=options;
  if(!Array.isArray(devices)||devices.length<2||devices.length>limit+1)
    throw Error('Expected one local GPU followed by one to '+limit+' remote GPUs');
  for(const card of devices) {
    if(!Number.isSafeInteger(card?.freeBytes)||card.freeBytes<0)
      throw Error('Invalid freeBytes on '+card?.id);
  }
  const fallback=estimate(devices);
  const inventory=devices.map(d=>({...d,layerMs:d.layerMs===undefined?fallback:d.layerMs}));
  const prior=previous?.devices?.slice(1).map(c=>c.id);
  const all=(1<<(devices.length-1))-1;
  let best,incumbent,existing,capacityError,possible=0;
  // Full inventory first, so invalid evidence or duplicate Linux IDs
  // cannot quietly disappear when a smaller subset is considered.
  for(let mask=all;mask>0;mask--) {
    const indices=[0];
    for(let i=1;i<devices.length;i++) if(mask&(1<<(i-1))) indices.push(i);
    const cards=indices.map(i=>inventory[i]);
    if(eligible&&!eligible(cards)) continue;
    const same=prior?.length===cards.length-1&&prior.every((id,j)=>id===cards[j+1].id);
    const rates=cards.map(d=>fallback===undefined?1:d.layerMs);
    if(mask!==all&&cards.some(c=>c.freeBytes===0)) continue;
    // A card is labelled memory-constrained only after all its possible
    // rosters have failed admission. Do not prune away that evidence.
    // A block-dependent cost can be lower than the nominal per-layer rate.
    // That rate is no longer a sound lower bound for pruning a whole subset.
    if(!options.expertPlan&&!same&&best?.safe&&(possible&mask)===mask&&lowerBound(rates,layerCount)>best.score+1e-10) continue;
    let plan;
    try {plan=place({...options,devices:cards});}
    catch(error) {
      if(!error.message.startsWith('Insufficient GPU memory')) throw error;
      capacityError??=error;
      continue;
    }
    possible|=mask;
    const evaluate=plan=>{
      const costs=plan.expertCostMs??plan.layerCounts.map((n,i)=>n*rates[i]);
      const work=costs.reduce((n,v)=>n+v,0);
      const safe=plan.devices.every(d=>d.freeBytes-d.estimatedVramBytes>=margin);
      const spare=Math.min(...plan.devices.map(d=>d.spareBytes));
      // Pipeline time cannot be less than the slowest stage, and a serial
      // decode round includes all GPU work. The CPU-only lower bound still
      // applies when adding transport and remote queues.
      const estimate=estimateCost?.(cards,costs,plan);
      return {indices,mask,plan,safe,spare,work,estimate,score:layoutScore(plan,estimate,costs)};
    };
    const candidate=evaluate(plan);
    if(same) {
      incumbent=candidate;
      const prior=reprice(plan,options,cards);
      if(prior) existing=evaluate(prior);
    }
    if(prefer(candidate,best)) best=candidate;
  }
  if(!best) throw capacityError;
  const keep=[existing,incumbent].find(c=>c&&c.safe===best.safe&&c.score<=best.score+Math.log(residentKeepRatio));
  const {indices,mask,plan,estimate:timing}=keep??best;
  if(timing) plan.networkEstimate=timing;
  if(plan.expertCostMs) plan.policy='resident-experts';
  if(fallback!==undefined&&indices.some(i=>devices[i].layerMs===undefined)) {
    if(!plan.expertCostMs) plan.policy='estimated-layer-ms';
    if(plan.windowsRange) plan.bottleneckMs=null;
    if(indices.slice(1).some(i=>devices[i].layerMs===undefined)) plan.linuxBottleneckMs=null;
    plan.devices=plan.devices.map((d,j)=>devices[indices[j]].layerMs===undefined?
      {...d,layerMs:undefined,stageMs:null}:d);
  }
  plan.omitted=devices.slice(1).flatMap((d,i)=>{
    const bit=1<<i;
    if(mask&bit) return [];
    const reason=!(possible&bit)?'insufficient-memory':keep&&(best.mask&bit)?'stability':'no-gain';
    return [{id:d.id,reason}];
  });
  return plan;
}
