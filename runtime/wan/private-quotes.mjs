// Admission only. The caller owns one cache per connection, drops it on
// disconnect and never forwards it. Store all shapes so a later request
// using a different prefill width can reuse the original measurements.
import {isDeepStrictEqual} from 'node:util';
import {maxPriceAnswer,maxPriceSplits,maxSessionSplits,splitKey,validatePriceAnswer,validatePriceRequest} from './private-prices.mjs';

const need=(ok,why)=>{if(!ok) throw Error('Private expert prices: '+why);};
const empty=()=>({whole:new Map(),splits:new Map()});

// One search can consider a split more than once. Count skipped attempts,
// not distinct expert sets. Record nothing about the affected layers or
// cards, and never treat a full cache hit as a truncated search.
export function privateQuoteBudget(model,log) {
  const limited=new Set();
  let skippedAttempts=0;
  return {
    skip(site) {limited.add(site);skippedAttempts++;},
    summary() {
      if(!skippedAttempts) return {};
      const quoteBudget={limitedSites:limited.size,limitPerSite:maxSessionSplits,skippedAttempts};
      log?.('Private '+model+' search reached the split quote limit. '+JSON.stringify(quoteBudget));
      return {quoteBudget};
    }
  };
}

// Return the raw vectors in the requested order. The combined result stays
// local, and can be larger than a single permitted wire answer.
export async function privateQuotes({model,modelSha256,site,cards=[],splits=[],ask,cache=empty,probe}) {
  need((model==='flash'||model==='nano')&&typeof modelSha256==='string'&&/^[a-f0-9]{64}$/.test(modelSha256),'invalid model');
  const c=cache(site),version=1;
  const roster=probe?.map(d=>[d.id,d.pci??d.worker?.pci,d.worker?.backend,d.worker?.arch,d.worker?.path,d.worker?.experts])
    .sort((a,b)=>a[0].localeCompare(b[0],'en'));
  const binding={model,modelSha256,site,roster};
  if(c.binding) need(isDeepStrictEqual(c.binding,binding),'model or local device binding changed during a connection');
  else c.binding=binding;

  // Validate before consulting the cache, even on a repeat request.
  const packet=(cards,splits)=>validatePriceRequest({version,modelSha256,cards,splits},model,modelSha256);
  need(Array.isArray(splits)&&splits.length<=maxSessionSplits,'too many requested splits');
  packet(cards,[]);
  for(let i=0;i<splits.length;i+=maxPriceSplits) packet([],splits.slice(i,i+maxPriceSplits));
  const unique=new Map(splits.map(q=>[splitKey(q),q]));
  need(unique.size===splits.length,'a split is named twice');
  if(roster) {
    const names=new Set(roster.map(([id])=>id));
    need(names.size===roster.length&&cards.every(id=>names.has(id))&&
      splits.every(s=>names.has(s.from)&&s.helpers.every(([id])=>names.has(id))),'card missing from the current inventory');
  }
  const fresh=[...unique].filter(([key])=>!c.splits.has(key)).map(([,q])=>q);
  need(c.splits.size+fresh.length<=maxSessionSplits,'too many different questions in one session');
  async function send(request) {
    const response=validatePriceAnswer(await ask(site,request),request,model);
    need(!c.shapes||isDeepStrictEqual(c.shapes,response.shapes),'inconsistent batch shapes on the same connection');
    c.shapes=response.shapes;
    for(const w of response.whole) c.whole.set(w.card,w);
    for(const [i,value] of response.splits.entries()) c.splits.set(splitKey(request.splits[i]),value);
  }
  // 8 cards x 36 layers x 16 shapes at 10 bytes per microsecond
  // entry leave room for metadata and the nested JSON arrays.
  const missing=cards.filter(id=>!c.whole.has(id));
  for(let i=0;i<missing.length;i+=8) await send(packet(missing.slice(i,i+8),[]));
  // Bound both request count and reply length. Each set digest needs
  // 67 bytes and each time vector holds owner elapsed, service and helpers.
  for(let i=0;i<fresh.length;) {
    const start=i,n=c.shapes?.length??16;
    let remaining=maxPriceAnswer-4096;
    while(i<fresh.length&&i-start<maxPriceSplits) {
      const h=fresh[i].helpers.length;
      remaining-=32+67*h+n*(2+10*(h+2));
      if(remaining<0) break;
      i++;
    }
    await send(packet([],fresh.slice(start,i)));
  }
  return {version,modelSha256,shapes:c.shapes??[],
    whole:cards.map(id=>c.whole.get(id)),splits:splits.map(q=>c.splits.get(splitKey(q)))};
}
