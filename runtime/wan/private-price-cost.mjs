// Offline coordinator-side adapter for one site's version 1 same-host
// exchange. No discovery, caching, connection budgets or native admission.
// Each request entry prices the complete set of helpers for one layer.
import {phaseWeights} from './resident-exact.mjs';
import {validResidentUs} from './resident-experts.mjs';

function check(ok,reason) {
  if(!ok) throw Error('Invalid private expert price: '+reason);
}
const record=(v,names)=>v&&typeof v==='object'&&!Array.isArray(v)&&
  Object.keys(v).length===names.length&&names.every(k=>Object.hasOwn(v,k));
const list=(v,min,max=min)=>Array.isArray(v)&&v.length>=min&&v.length<=max&&Object.keys(v).length===v.length;
const integer=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const digest=v=>typeof v==='string'&&/^[0-9a-f]{64}$/.test(v);
const device=id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d{0,4})$/.test(id)&&Number(id.slice(6))<65535;
const maxCards=64,maxSplits=240,maxShapes=16;

export function validatePrivatePrices({model,modelSha256,cards,request,answer}) {
  check((model==='nano'||model==='flash')&&digest(modelSha256),'model');
  const layers=model==='nano'?28:36;
  check(list(cards,1,maxCards)&&new Set(cards).size===cards.length,'local roster');
  for(const card of cards) check(device(card),'local device');
  check(record(request,['version','modelSha256','cards','splits'])&&request.version===1&&
    request.modelSha256===modelSha256&&list(request.cards,1,maxCards)&&
    new Set(request.cards).size===request.cards.length&&list(request.splits,0,maxSplits),'request');
  for(const card of request.cards) check(cards.includes(card),'whole card');
  for(const split of request.splits) {
    check(record(split,['layer','from','helpers'])&&integer(split.layer,1,layers)&&
      request.cards.includes(split.from)&&list(split.helpers,1,4),'split request');
    const seen=new Set([split.from]);
    let total=0;
    for(const pair of split.helpers) {
      check(list(pair,2)&&cards.includes(pair[0])&&!seen.has(pair[0])&&
        [64,128,256,384].includes(pair[1]),'helper');
      seen.add(pair[0]);total+=pair[1];
    }
    check(total<=480,'expert count');
  }
  check(record(answer,['version','modelSha256','shapes','whole','splits'])&&answer.version===1&&
    answer.modelSha256===modelSha256&&list(answer.shapes,1,maxShapes)&&
    list(answer.whole,request.cards.length)&&list(answer.splits,request.splits.length),'answer');
  const shapes=new Set();
  for(const s of answer.shapes) {
    check(record(s,['phase','rows','share'])&&['verify','prefill','inference'].includes(s.phase)&&
      integer(s.rows,1,16)&&Number.isFinite(s.share)&&s.share>0&&s.share<=1,'shape');
    const key=s.phase+'/'+s.rows;
    check(!shapes.has(key),'duplicate shape');
    shapes.add(key);
  }
  const remaining=new Set(request.cards);
  for(const w of answer.whole) {
    check(record(w,['card','us'])&&remaining.delete(w.card)&&list(w.us,layers),'whole card response');
    for(const times of w.us) {
      check(list(times,shapes.size),'whole widths');
      for(const us of times) check(validResidentUs(us),'whole time');
    }
  }
  for(const [i,price] of answer.splits.entries()) {
    if(price===null) continue;
    const n=request.splits[i].helpers.length;
    check(record(price,['sets','us'])&&list(price.sets,n)&&new Set(price.sets).size===n&&
      list(price.us,shapes.size),'split response');
    for(const set of price.sets) check(digest(set),'set digest');
    for(const row of price.us) {
      check(list(row,n+2)&&validResidentUs(row[0]),'elapsed time');
      for(let j=1;j<row.length;j++) check(integer(row[j],0,row[0]),'service time');
    }
  }
  check(Buffer.byteLength(JSON.stringify(answer))<=60000,'answer size');
  return true;
}

// selected contains zero-based indices into request.splits. The enclosing
// planner owns site scoping and the decision to use a whole layer instead.
// A missing quote is never a free split. The returned arrays follow cards,
// which includes the helpers even if no whole-layer quote was requested
// for them. Keep the same rounding and phase fallback as exactLayout.
export function privatePriceCosts({model,modelSha256,cards,request,answer,selected=[],rows}) {
  validatePrivatePrices({model,modelSha256,cards,request,answer});
  check(rows===undefined||integer(rows,1,16),'prefill width');
  check(list(selected,0,request.splits.length),'selection');
  for(const i of selected) check(integer(i,0,request.splits.length-1),'split index');
  const match=(rows===8||rows===16)&&answer.shapes.some(s=>s.phase==='prefill'&&s.rows===rows);
  const shapes=answer.shapes.map(s=>({phase:s.phase,
    count:match&&s.phase==='prefill'&&s.rows!==rows?0:s.share}));
  const verify=phaseWeights(shapes,'verify'),prefill=phaseWeights(shapes,'prefill');
  const whole=new Map(answer.whole.map(w=>[w.card,w.us]));
  const index=new Map(cards.map((id,i)=>[id,i])),assigned=new Set();
  const costUs=cards.map(()=>0),prefillUs=cards.map(()=>0),service=cards.map(()=>0);
  // Accumulate fractional shares in the same order for all equivalent
  // selections, even if the caller traverses a search tree differently.
  for(const i of selected.toSorted((a,b)=>a-b)) {
    const {layer,from,helpers}=request.splits[i],price=answer.splits[i];
    check(price!==null&&!assigned.has(layer),'unavailable or repeated layer');
    assigned.add(layer);
    const owner=index.get(from),before=whole.get(from)[layer-1];
    let elapsed=0,prompt=0;
    for(const [k,times] of price.us.entries()) {
      // Elapsed already includes all waits. Only physical prefill service
      // accumulates across banks and from other owners on a shared GPU.
      elapsed+=verify[k]*(times[0]-before[k]);
      prompt+=prefill[k]*(times[0]-before[k]);
      service[owner]+=prefill[k]*(times[1]-before[k]);
      for(const [j,[id]] of helpers.entries()) service[index.get(id)]+=prefill[k]*times[j+2];
    }
    costUs[owner]+=Math.round(elapsed);
    prefillUs[owner]+=Math.round(prompt);
  }
  return {costUs,prefillUs,serviceDeltaUs:service.map(x=>Math.round(x)||0)};
}
