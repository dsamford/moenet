// What a machine may be asked about private expert sets, and what it may answer. Both ends
// check both. Times are whole microseconds for one batch. For each shape of batch, a split has
//   [owner elapsed, GPU time left on the owner, GPU time on helper 1, on helper 2, ...]
// The first includes the wait for the slowest helper and all copies. They are kept apart
// because a helper can serve several owners: its GPU times add up, elapsed times do not.
// Several helpers of one layer are priced together, since they share the copies.
import {flashRouted} from './flash-model.mjs';
import {routed} from './network.mjs';

// Few and fixed, so that nobody can trace the usage of a layer in fine steps.
export const priceCounts=Object.freeze([64,128,256,384]);
export const maxPriceSplits=240,maxSessionSplits=2400,maxHelpers=4,maxPriceAnswer=60000;
const maxShapes=16,maxCards=64,maxUs=600000000,most=480;
const layersOf={flash:flashRouted.length,nano:routed.length};
const need=(ok,why)=>{if(!ok) throw Error('Private expert prices: '+why);};
const only=(v,keys)=>v!==null&&typeof v==='object'&&!Array.isArray(v)&&Object.keys(v).length===keys.length&&keys.every(k=>Object.hasOwn(v,k));
const card=v=>typeof v==='string'&&/^Vulkan(0|[1-9]\d{0,4})$/.test(v)&&Number(v.slice(6))<65535;
const hex=v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v);
const whole=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const list=(v,lo,hi)=>Array.isArray(v)&&v.length>=lo&&v.length<=hi&&Object.keys(v).length===v.length;

export const splitKey=q=>[q.layer,q.from,...q.helpers.flat()].join(' ');

// {version:1,modelSha256,cards:[id,...],splits:[{layer,from,helpers:[[to,experts],...]},...]}
// `cards` asks for the times of whole layers. The first helper gets the rarest experts, the
// next one those that follow. `layer` counts routed layers from 1.
export function validatePriceRequest(q,model,modelSha256) {
  need(Object.hasOwn(layersOf,model)&&hex(modelSha256)&&only(q,['version','modelSha256','cards','splits'])&&q.version===1&&q.modelSha256===modelSha256,'the request is for another model or version');
  need(list(q.cards,0,maxCards)&&q.cards.every(card)&&new Set(q.cards).size===q.cards.length,'invalid cards');
  need(list(q.splits,0,maxPriceSplits),'the request is too long');
  const seen=new Set();
  for(const p of q.splits) {
    need(only(p,['layer','from','helpers'])&&whole(p.layer,1,layersOf[model])&&card(p.from)&&list(p.helpers,1,maxHelpers)&&
      p.helpers.every(h=>list(h,2,2)&&card(h[0])&&h[0]!==p.from&&priceCounts.includes(h[1])),'invalid split');
    need(new Set(p.helpers.map(h=>h[0])).size===p.helpers.length&&p.helpers.reduce((n,h)=>n+h[1],0)<=most,'invalid split');
    const id=splitKey(p);
    need(!seen.has(id),'a split is named twice');
    seen.add(id);
  }
  return q;
}

// {version:1,modelSha256,shapes:[{phase,rows,share},...],whole:[{card,us:[layer][shape]},...],
//  splits:[{sets:[digest per helper],us:[shape][times]} or null,...]}
// `splits` follows the order of the request. null means that the machine has no price, for
// example without a measured link. Any other field is refused, above all expert numbers.
export function validatePriceAnswer(a,request,model) {
  need(Buffer.byteLength(JSON.stringify(a)??'')<=maxPriceAnswer&&only(a,['version','modelSha256','shapes','whole','splits'])&&
    a.version===1&&a.modelSha256===request.modelSha256,'unknown answer');
  need(list(a.shapes,1,maxShapes),'invalid batch shapes');
  const shares=new Map(),named=new Set();
  for(const s of a.shapes) {
    need(only(s,['phase','rows','share'])&&['verify','prefill','inference'].includes(s.phase)&&whole(s.rows,s.phase==='inference'?0:1,16)&&
      Number.isFinite(s.share)&&s.share>=0&&s.share<=1&&!named.has(s.phase+s.rows),'invalid batch shapes');
    named.add(s.phase+s.rows);
    shares.set(s.phase,(shares.get(s.phase)??0)+s.share);
  }
  need([...shares.values()].every(v=>Math.abs(v-1)<1e-4),'the shares of the batch shapes do not add up');
  const n=a.shapes.length;
  need(list(a.whole,request.cards.length,request.cards.length)&&a.whole.every((w,i)=>only(w,['card','us'])&&w.card===request.cards[i]&&
    list(w.us,layersOf[model],layersOf[model])&&w.us.every(l=>list(l,n,n)&&l.every(v=>whole(v,1,maxUs)))),'invalid times of whole layers');
  need(list(a.splits,request.splits.length,request.splits.length),'the answer does not match the request');
  for(const [i,o] of a.splits.entries()) if(o!==null) {
    const h=request.splits[i].helpers.length;
    need(only(o,['sets','us'])&&list(o.sets,h,h)&&o.sets.every(hex)&&new Set(o.sets).size===h&&list(o.us,n,n)&&
      o.us.every(t=>list(t,h+2,h+2)&&t.every((v,k)=>whole(v,k>1?0:1,maxUs)&&v<=t[0])),'invalid times of a split');
  }
  return a;
}

// One number per phase. A phase that was never seen takes the unmarked batches, or all.
export function phaseUs(shapes,values,phase,rows) {
  const tag=[phase,'inference'].find(t=>shapes.some(s=>s.phase===t));
  // A prompt has a configured batch width. Verification instead uses the
  // observed distribution of accepted and rejected proposals.
  if(phase==='prefill'&&tag==='prefill'&&(rows===8||rows===16)) {
    const match=shapes.findIndex(s=>s.phase===tag&&s.rows===rows&&s.share>0);
    if(match>=0) return values[match];
  }
  const weights=shapes.map(s=>!tag||s.phase===tag?s.share:0),sum=weights.reduce((a,b)=>a+b,0);
  return weights.reduce((n,w,i)=>n+w*values[i],0)/sum;
}
