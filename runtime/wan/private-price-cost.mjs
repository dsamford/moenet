// One host per admission connection. The shared validator checks the wire
// format. The offline adapter can also receive a card-indexed table whose
// entries were assembled out of order from several bounded messages.
import {isDeepStrictEqual} from 'node:util';
import {maxPriceAnswer,phaseUs,validatePriceAnswer,validatePriceRequest} from './private-prices.mjs';

function check(ok,reason) {
  if(!ok) throw Error('Invalid private expert price: '+reason);
}
const list=(v,min,max=min)=>Array.isArray(v)&&v.length>=min&&v.length<=max&&Object.keys(v).length===v.length;
const integer=(v,lo,hi)=>Number.isSafeInteger(v)&&v>=lo&&v<=hi;
const device=id=>typeof id==='string'&&/^Vulkan(0|[1-9]\d{0,4})$/.test(id)&&Number(id.slice(6))<65535;

export function validatePrivatePrices({model,modelSha256,cards,request,answer}) {
  check(list(cards,1,128)&&new Set(cards).size===cards.length&&cards.every(device),'local roster');
  check(Buffer.byteLength(JSON.stringify(answer)??'')<=maxPriceAnswer,'answer size');
  try {
    validatePriceRequest(request,model,modelSha256);
    check(request.cards.every(id=>cards.includes(id))&&request.splits.every(s=>
      cards.includes(s.from)&&s.helpers.every(([id])=>cards.includes(id))),'unavailable card');
    check(list(answer?.whole,request.cards.length),'whole times');
    const byId=new Map(answer.whole.map(w=>[w.card,w]));
    const whole=request.cards.map(id=>byId.get(id));
    validatePriceAnswer({...answer,whole},request,model);
  } catch {check(false,'invalid request, split request or answer');}
  return true;
}

// Construct once per site connection and discard on disconnect. Retain
// validated copies, never mutable references into previous packet buffers.
export function privatePriceSession({model,modelSha256,cards}) {
  const binding={model,modelSha256,cards:[...cards]},whole=new Map();
  let shapes;
  return ({request,answer,selected=[],rows})=>{
    const packet={...binding,request,answer,selected,rows};
    validatePrivatePrices(packet);
    check(!shapes||isDeepStrictEqual(answer.shapes,shapes),'changed batch shapes');
    for(const w of answer.whole)
      check(!whole.has(w.card)||isDeepStrictEqual(whole.get(w.card),w.us),'changed whole-layer times');
    const result=calculate(packet,whole);
    shapes??=structuredClone(answer.shapes);
    for(const w of answer.whole) whole.set(w.card,structuredClone(w.us));
    return result;
  };
}

// selected contains zero-based indices into request.splits. The enclosing
// planner owns site scoping and the decision to use a whole layer instead.
// A missing quote is never a free split. The returned arrays follow cards,
// which includes the helpers even if no whole-layer quote was requested
// for them. Keep the same rounding and phase fallback as exactLayout.
export function privatePriceCosts(packet) {
  validatePrivatePrices(packet);
  return calculate(packet);
}

function calculate({cards,request,answer,selected=[],rows},cache) {
  check(rows===undefined||integer(rows,1,16),'prefill width');
  check(list(selected,0,request.splits.length),'selection');
  for(const i of selected) check(integer(i,0,request.splits.length-1),'split index');
  const whole=new Map(cache);
  for(const w of answer.whole) whole.set(w.card,w.us);
  const index=new Map(cards.map((id,i)=>[id,i])),assigned=new Set();
  const costUs=cards.map(()=>0),prefillUs=cards.map(()=>0),service=cards.map(()=>0);
  // Accumulate fractional shares in the same order for all equivalent
  // selections, even if the caller traverses a search tree differently.
  for(const i of selected.toSorted((a,b)=>a-b)) {
    const {layer,from,helpers}=request.splits[i],price=answer.splits[i];
    check(price!==null&&!assigned.has(layer),'unavailable or repeated layer');
    assigned.add(layer);
    check(whole.has(from),'missing whole-layer price on this connection');
    const owner=index.get(from),before=whole.get(from)[layer-1];
    const cost=(phase,index)=>phaseUs(answer.shapes,price.us.map(t=>t[index]),phase,rows);
    const delta=(phase,index)=>cost(phase,index)-phaseUs(answer.shapes,before,phase,rows);
    costUs[owner]+=Math.round(delta('verify',0));
    prefillUs[owner]+=Math.round(delta('prefill',0));
    service[owner]+=delta('prefill',1);
    for(const [j,[id]] of helpers.entries()) service[index.get(id)]+=cost('prefill',j+2);
  }
  return {costUs,prefillUs,serviceDeltaUs:service.map(x=>Math.round(x)||0)};
}
