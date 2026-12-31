import {validateExact} from './resident-exact.mjs';
import {maxOffers,maxCards} from './layer-files.mjs';
import {flashMaxOffers} from './flash-model.mjs';
// A cost record cannot change a budget, native binding or file range.
// Integer microseconds keep independent Flash assignments reproducible.
export const residentKeepRatio=1.03;
export const priceCardLimit=model=>model==='flash'?flashMaxOffers+1:(maxOffers+1)*maxCards;
const size={flash:36,nano:28};
// Both profiles have 512 routed experts. Leave at least one 32-expert
// tile on each device. Each price vector is indexed by the number moved.
const tile=32,cuts=512/tile-1,maxLinks=512;
function vector(xs,length,accept) {
  if(!Array.isArray(xs)||xs.length!==length) return false;
  for(const x of xs) if(!accept(x)) return false; // reject sparse arrays too
  return true;
}
const name=x=>typeof x==='string'&&/^[A-Za-z0-9_.:-]{1,96}$/.test(x);
const hasOnly=(x,list)=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).every(k=>list.includes(k));
export const validResidentUs=x=>Number.isSafeInteger(x)&&x>=1&&x<=600000000;
export const fitsResidentFrame=plan=>plan.model!=='flash'||Buffer.byteLength(JSON.stringify(plan))<=48000;
const key=(site,id)=>site+'/'+id;
const edge=(site,from,to)=>site+'/'+from+'/'+to;
function requireCost(ok) {
  if(!ok) throw Error('Invalid resident expert placement costs');
}

// Explicit whitelist at the worker boundary. Never accept filenames, free memory,
// ordinals to launch, profiling records, or replacement device IDs here.
export function validateExpertPlan(plan,model,digest) {
  validateLocalPrices(plan,model,digest);
  if(!fitsResidentFrame(plan)) throw Error('Invalid resident expert placement costs: Flash exceeds 48000 bytes. Supply fewer split links.');
  return plan;
}

// Owner-local compilation only. The public admission path above always
// enforces the assignment frame limit, even for an already compiled plan.
export function validateLocalPrices(plan,model,digest) {
  requireCost(hasOnly(plan,['model','modelSha256','cards','splits','links','exact','inexact','splitCosts'])&&
    (plan.inexact===undefined||typeof plan.inexact==='boolean')&&
    (model==='flash'||model==='nano')&&plan.model===model&&
    typeof plan.modelSha256==='string'&&/^[a-f0-9]{64}$/.test(plan.modelSha256)&&
    (digest===undefined||digest===plan.modelSha256));
  requireCost(Array.isArray(plan.cards)&&plan.cards.length>0&&plan.cards.length<=priceCardLimit(model)&&
    Array.isArray(plan.splits)&&plan.splits.length<=(model==='flash'?1024:maxLinks*size.nano)&&
    (plan.links===undefined||Array.isArray(plan.links)&&plan.links.length<=maxLinks));
  const cards=new Map(),seen=new Set();
  // Legacy exact plans can fall back to generation prices per card. A
  // measured intercept or a new suffix price table needs both phases
  // everywhere, including cards that happen not to be active in this cut.
  const complete=plan.cards.every(c=>c?.prefillUs!==undefined);
  const fixed=plan.cards.some(c=>c?.fixedUs!==undefined||c?.prefillFixedUs!==undefined);
  if(fixed) requireCost(complete);
  if(plan.splitCosts!==undefined) requireCost(model==='flash'&&plan.splitCosts===1&&fixed);
  for(const c of plan.cards) {
    requireCost(hasOnly(c,['site','id','us','prefillUs','fixedUs','prefillFixedUs'])&&name(c.site)&&name(c.id)&&
      (!fixed||[c.fixedUs,c.prefillFixedUs].every(v=>v===0||validResidentUs(v)))&&
      (c.prefillUs===undefined||(!!plan.exact||complete)&&vector(c.prefillUs,size[model],validResidentUs))&&
      vector(c.us,size[model],validResidentUs)&&!cards.has(key(c.site,c.id)));
    cards.set(key(c.site,c.id),c);
  }
  for(const list of [plan.splits,plan.links??[]]) for(const c of list) {
    const split=list===plan.splits;
    requireCost(hasOnly(c,split?['site','from','to','layer','deltaUs','prefillDeltaUs']:['site','from','to','us','prefillUs'])&&
      name(c.site)&&name(c.from)&&name(c.to)&&c.from!==c.to&&cards.has(key(c.site,c.from))&&cards.has(key(c.site,c.to)));
    if(split) requireCost(Number.isInteger(c.layer)&&c.layer>=1&&c.layer<=size[model]);
    const id=edge(c.site,c.from,c.to)+'/'+(split?c.layer:'handoff');
    requireCost(!seen.has(id));
    seen.add(id);
    if(split) {
      const owner=cards.get(key(c.site,c.from));
      const valid=(delta,base)=>vector(delta,cuts,x=>Number.isSafeInteger(x)&&validResidentUs(base[c.layer-1]+x));
      requireCost(valid(c.deltaUs,owner.us));
      if(complete) requireCost(valid(c.prefillDeltaUs===undefined?c.deltaUs:c.prefillDeltaUs,owner.prefillUs));
      else requireCost(c.prefillDeltaUs===undefined);
    } else requireCost(validResidentUs(c.us)&&(c.prefillUs===undefined||(!!plan.exact||complete)&&validResidentUs(c.prefillUs)));
  }
  if(plan.exact!==undefined) {
    requireCost(!plan.splits.length);
    validateExact(plan.exact,model,plan.cards);
  }
  return plan;
}

export function residentStages(plan,cards,model) {
  if(!plan||plan.model!==model) return;
  const data=cards.map(c=>plan.cards.find(e=>e.site===c.site&&e.id===(model==='nano'?c.id:c.deviceId??c.id)));
  if(data.some(c=>!c)) return;
  // One directed local hand-off per boundary. Never apply a local copy
  // model to a WAN edge, which is already priced by estimatePipeline().
  function accumulate(us) {
    const p=[0];
    for(const n of us) p.push(p.at(-1)+n);
    return p;
  }
  function incoming(i,j) {
    const c=data[i],prior=data[j];
    return prior?.site===c.site?plan.links?.find(l=>l.site===c.site&&l.from===prior.id&&l.to===c.id):undefined;
  }
  const prefix=data.map((c,i)=>{
    const handoff=incoming(i,i-1);
    const p=accumulate(c.us);
    return {p,extra:(c.fixedUs??0)+(handoff?.us??0),batch:c.prefillUs?accumulate(c.prefillUs):p,
      fixed:c.prefillFixedUs??0,
      copy:handoff?.prefillUs??handoff?.us??0};
  });
  const cost=(i,start,n)=>{
    const {p,extra}=prefix[i];
    return n?(p[start+n]-p[start]+extra)/1000:0;
  };
  const serviceCost=(i,start,n)=>{
    const {batch,fixed}=prefix[i];
    return n?(batch[start+n]-batch[start]+fixed)/1000:0;
  };
  const prefillCost=(i,start,n)=>serviceCost(i,start,n)+(n?prefix[i].copy/1000:0);
  // A search over subsets does not know the final roster yet. A skipped
  // GPU cannot be the source of a transfer to the next active stage.
  const previous=new Map();
  function after(i,j) {
    const k=i*data.length+j;
    if(!previous.has(k)) {
      const link=incoming(i,j);
      previous.set(k,{us:link?.us??0,prefillUs:link?.prefillUs??link?.us??0});
    }
    return previous.get(k);
  }
  const byCut=fn=>counts=>{
    let start=0;
    return counts.map((n,i)=>{const v=fn(i,start,n);start+=n;return v;});
  };
  // Nano prices stay on the coordinator and can cover several machines.
  // Index only on demand so whole-layer searches never scan the split table.
  let splits;
  return {cost,inexact:plan.inexact===true,...(plan.exact&&{plan}),
    ...(plan.links?.length&&{after,computeUs:(i,start,n)=>{
      const p=prefix[i].p;
      return p[start+n]-p[start]+(data[i].fixedUs??0);
    }}),
    ...(plan.splits?.length&&{pricedSplits:true}),
    ...(data.length&&data.every(c=>c.fixedUs!==undefined)&&{measuredService:true}),
    ...(!plan.exact&&data.every(c=>c.prefillUs)&&{wholePhases:true}),
    costs:byCut(cost),prefillCost,prefillCosts:byCut(prefillCost),serviceCost,serviceCosts:byCut(serviceCost),
    split(i,j,layer,experts,phase) {
      const a=data[i],b=data[j];
      if(!a||!b||a.site!==b.site||!Number.isInteger(layer)||layer<1||layer>size[model]||
        !Number.isInteger(experts)||experts<tile||experts>tile*cuts||experts%tile) return;
      splits??=new Map(plan.splits.map(s=>[edge(s.site,s.from,s.to)+'/'+s.layer,s]));
      const quote=splits.get(edge(a.site,a.id,b.id)+'/'+layer);
      const delta=phase==='prefill'?quote?.prefillDeltaUs??quote?.deltaUs:quote?.deltaUs;
      if(delta) return delta[experts/tile-1]/1000;
    }
  };
}

// Suffix prices describe the change at the owner, including its wait.
// Only exact plans have independent measurements of the helper's work.
// Apply this delta once to each owner metric, never to the local copy.
export function applyResidentSplit(prices,stages,i,j,layer,experts) {
  const shift=(values,ms)=>{values[i]=(Math.round(values[i]*1000)+Math.round(ms*1000))/1000;};
  const delta=stages.split(i,j,layer,experts);
  requireCost(delta!==undefined);
  shift(prices.expertCostMs,delta);
  if(prices.expertPrefillMs) {
    const prefill=stages.split(i,j,layer,experts,'prefill');
    shift(prices.expertPrefillMs,prefill);
    shift(prices.expertServiceMs,prefill);
  }
  return prices;
}

// A split has two different limits on prefill throughput: the elapsed
// stage time and the physical GPU's work, including all incoming jobs.
// Generation has one serial critical path and already waits for helpers.
export function residentPeak(stages,i,start,count,fixed) {
  if(!stages.plan?.exact&&!stages.wholePhases) return stages.cost(i,start,count);
  return Math.max(stages.prefillCost(i,start,count)+(fixed?.prefillMs??0),
    stages.serviceCost(i,start,count)+(fixed?.serviceMs??0));
}

export function residentPrices(stages,counts,charge) {
  if(!stages) return {};
  const shifted=(values,delta)=>delta?values.map((ms,i)=>(Math.round(ms*1000)+delta[i])/1000):values;
  return {expertCostMs:shifted(stages.costs(counts),charge?.costUs),
    ...((stages.plan?.exact||stages.wholePhases)&&{
      expertPrefillMs:shifted(stages.prefillCosts(counts),charge?.prefillUs),
      expertServiceMs:shifted(stages.serviceCosts(counts),charge?.serviceDeltaUs)})};
}

export function residentPeaks({expertCostMs,expertPrefillMs,expertServiceMs}) {
  return expertPrefillMs?expertPrefillMs.map((ms,i)=>Math.max(ms,expertServiceMs[i])):expertCostMs;
}
