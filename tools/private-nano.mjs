// Admission on an enrolled connection. Only the owner opens its calibration
// files. The coordinator never receives profile data or expert indices.
import {localPricer} from './private-prices.mjs';
import {choosePrivateNano,choosePrivateNanoChain,privateNanoRoster} from '../runtime/wan/nano-private-search.mjs';
import {chooseChain,estimateChain} from './gpu-chain-plan.mjs';
import {gpuModel,nativeExperts} from '../runtime/wan/gpu-model.mjs';

export function privateMode(value,profile,fixed,publicPrices) {
  if(value===undefined) return;
  if(!['exact','inexact'].includes(value)||!nativeExperts(profile)||fixed||publicPrices)
    throw Error('Use --private-placement exact or inexact with MXFP4, without --private-experts or public Nano prices');
  return {inexact:value==='inexact'};
}

const empty=()=>({whole:new Map(),splits:new Map()});

// One owner per offer. Do not reload a key or accept a replacement profile
// midway through a series of requests on the same socket.
export function nanoOwner(id,profile,devices,{source=process.env,pricer=localPricer}={}) {
  const manifestSha256=gpuModel(profile).sha256;
  const own=pricer({id,manifestSha256,devices},{model:'nano',source});
  if(!own) return;
  return {
    answer:q=>own.answer(q),
    keep(moves) {own.keep(moves,source.MOENET_EXPERT_PRIVATE);},
    accept(split) {
      if(split.version!==3||split.modelSha256!==manifestSha256||!Array.isArray(split.moves)||!split.moves.length)
        throw Error('Invalid automatic private Nano assignment');
      own.keep(split.moves.map(m=>({...m,site:id})),source.MOENET_EXPERT_PRIVATE);
    }
  };
}

// Prices share the registration protocol only while the worker is waiting
// for a probe or an assignment. No quote traffic is allowed among GPU frames.
export async function nextNanoMessage({get,put,socket,read,owner},timeout) {
  for(;;) {
    const msg=await get(read,timeout);
    if(msg.op!=='price') return msg;
    if(!owner||Object.keys(msg).length!==2) throw Error('Unexpected private Nano price request');
    await put(socket,{price:owner.answer(msg.request)});
  }
}

export function nanoAdmission({mode,profile,local,live,put,get,log,owner=nanoOwner('coordinator',profile,local)}) {
  const home=empty(),pending=new Set();
  const hooks={...mode,log,priced:id=>id==='coordinator'?!!owner:live.get(id)?.privatePrices===true,
    cache:id=>id==='coordinator'?home:live.get(id).priceCache,
    async ask(id,request) {
      if(id==='coordinator') return owner.answer(request);
      const c=live.get(id);
      if(!c?.privatePrices||pending.has(c)) throw Error('Unavailable private Nano price connection');
      pending.add(c);
      try {
        await put(c.socket,{op:'price',request});
        const answer=await get(c.read,120000);
        if(!answer?.price||Object.keys(answer).length!==1) throw Error('Expected one private Nano price answer');
        return answer.price;
      } catch(e) {
        c.socket.destroy();
        throw e;
      } finally {pending.delete(c);}
    }};
  // If one peer fails, drain all concurrent answers before any new probe.
  async function finish(job) {
    try {return await job();}
    catch(e) {for(const c of pending) c.socket.destroy();throw e;}
  }
  let previous;
  function approve(r) {
    owner?.keep(r.route.moves);
    previous=r.route;
    log('Private Nano placement estimate '+r.batchMs.toFixed(2)+' ms per prompt batch, '+
      r.roundMs.toFixed(2)+' ms per round, '+r.route.moves.length+' private sets');
    return r.placement;
  }
  return {
    async rank(options) {
      const roster=await finish(()=>privateNanoRoster({...hooks,options}));
      // The ordinary hierarchy chooses machines and hops. Its near misses
      // retain cache ranges and explicit selections, unlike arrival order.
      const rank=o=>chooseChain({...o,expertPlan:roster.expertPlan});
      try {
        const first=rank(options);
        return o=>o.links||o.order?rank(o):first;
      }
      catch(e) {
        if(!e.shortOrders) throw e;
        let r,limited;
        for(const order of e.shortOrders) {
          try {
            r=await finish(()=>choosePrivateNanoChain({...hooks,options:{...options,order}}));
            break;
          } catch(error) {
            // Only a capacity miss is retryable. Propagate e.g. a bad
            // price packet, model change or disconnected owner.
            if(error.code!=='NANO_PRIVATE_CAPACITY') throw error;
            if(error.quoteBudget) limited=error;
          }
        }
        if(!r) throw limited??e;
        // Keep the same GPU and file constraints while trying the measured
        // direct links. Never reuse a historical link as an execution hop.
        const chain=r.placement.ids.map(id=>options.machines.find(m=>m.id===id));
        return ({links,hops})=>{
          const estimate=estimateChain(chain,r.placement.devices,r.placement.layerCounts,
            {...r.network,...r.costs,links,hops});
          return {...r.placement,...estimate};
        };
      }
    },
    single:args=>finish(async()=>approve(await choosePrivateNano({...hooks,...args,previous}))),
    chain:options=>finish(async()=>approve(await choosePrivateNanoChain({...hooks,options,previous})))
  };
}
