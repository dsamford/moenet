// Which machines take part in a session, in which order, and which layers each
// one gets. Every machine is visited once per round and holds consecutive
// layers. Through the coordinator a machine costs a whole round trip and a second
// upload of each batch. A direct link between two neighbours saves that detour.
// Planning only: no sockets.
import {isDeepStrictEqual} from 'node:util';
import {maxGpuDraft} from '../runtime/wan/context.mjs';
import {nanoFixedCosts,nanoSplits} from '../runtime/wan/nano-split-layout.mjs';
import {nanoMargin} from '../runtime/wan/nano-split.mjs';
import {defaultGpuPipeline} from '../runtime/wan/lanes.mjs';
import {mtp} from '../runtime/wan/decoder.mjs';
import {maxBoxes,maxCards} from '../runtime/wan/layer-files.mjs';
import {wireSize} from '../runtime/wan/link-format.mjs';
import {estimatePipeline} from '../runtime/wan/site-cost.mjs';
import {gpuModel,nativeExperts} from '../runtime/wan/gpu-model.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import {runtimeReserve} from '../runtime/wan/gpu-cards.mjs';
import {residentKeepRatio,residentPeak,residentPeaks,residentPrices,residentStages,validateExpertPlan} from '../runtime/wan/resident-experts.mjs';
import {selectMachines,cardBudget as budget} from '../runtime/wan/elastic-placement.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {chooseNanoLayers,gpuBudget,gpuDraftSelection,layerWeights,plannedRows} from './gpu-plan.mjs';
import {stageCap,stageContext} from './native-long.mjs';
import {relayText} from './gpu-report.mjs';

// Rough figures from two-machine sessions, used to compare chains and to say what
// a machine would change. Drafting, choosing tokens and the coordinator's own
// blocks take about this long in every round, whatever the chain.
const roundOtherMs=10,cardMs=2.5,defaultLayerMs=1;
const tokensPerRound={3:3.2,4:3.5};
// A longer chain has to earn its place, and a loaded one keeps it.
export const worthwhile=.1;
const cushion=512*2**20;

const total=list=>list.reduce((a,b)=>a+b,0);

// Every ordered choice of machines that has all of `need` in it.
function* chains(machines,need,most=maxBoxes,picked=[]) {
  if(picked.length&&need.every(m=>picked.includes(m))) yield picked;
  if(picked.length<most) for(const m of machines) if(!picked.includes(m)) yield* chains(machines,need,most,[...picked,m]);
}

export function estimateChain(chain,cards,counts,{rows,k,expertCostMs,expertPrefillMs,expertServiceMs,measuredService,...options}) {
  const cost=expertCostMs??cards.map((c,i)=>(c.layerMs??defaultLayerMs)*counts[i]);
  // Measured worker service already includes dispatch. Keep the nominal
  // allowance for stand-alone layer benchmarks and legacy prices only.
  const {hops,roundMs,linkMs,batchMs}=estimatePipeline(chain,cost,{...options,rows,wireSize,roundOtherMs,cardMs:measuredService?0:cardMs,
    expertPrefillMs,expertServiceMs});
  return {hops,roundMs,linkMs,tokensPerSecond:(tokensPerRound[k]??3.5)*1000/roundMs,promptTokensPerSecond:rows*1000/batchMs};
}

const holds=(range,has)=>range.every(p=>has.has(p));

// Never compare a profiled route with another priced using fallback rates.
// Each machine always contributes its complete, ordered set of cards.
function chainStages(expertPlan,profile,coordinator,pool) {
  if(!expertPlan||!nativeExperts(profile)||expertPlan.modelSha256!==gpuModel(profile).sha256) return;
  validateExpertPlan(expertPlan,'nano');
  const costs=new Map();
  for(const m of [coordinator,...pool]) {
    if(m!==coordinator&&m.id==='coordinator') return;
    const site=m===coordinator?'coordinator':m.id;
    const stages=residentStages(expertPlan,m.cards.map(c=>({...c,site})),'nano');
    if(!stages) return;
    costs.set(m,stages);
  }
  return costs;
}

// The exact subset table below is only for a small, unmeasured pool. A
// larger offer set must not allocate 2^N entries. The bounded search keeps
// a few distinct machine orders per endpoint in the layer chain, in two
// passes (serial cost and prompt bottleneck). Full placements are always
// checked by chooseNanoLayers and priced by estimateChain afterwards.
const subsetWidth=8,beamWidth=12;

// Use the pipeline's format, bandwidth and hop selection during search.
// Index a mesh once rather than scanning every measured pair for each
// edge of every provisional route. Only adjacent links can affect it.
function routeTiming({links,...options}) {
  const neighbours=new Map();
  for(const link of links??[]) for(const id of link.ids) {
    if(!neighbours.has(id)) neighbours.set(id,new Map());
    const edges=neighbours.get(id);
    for(const peer of link.ids) if(peer!==id&&!edges.has(peer)) edges.set(peer,link);
  }
  return (chain,head)=>{
    const edges=[];
    if(neighbours.size) for(let i=1;i<chain.length;i++) {
      const link=neighbours.get(chain[i-1].id)?.get(chain[i].id);
      if(link) edges.push(link);
    }
    return estimatePipeline(chain,[],{...options,links:edges,wireSize,head});
  };
}

function boundedOrders(coordinator,pool,{advance,required,most,head,endsShort,timing,balance,better,remember,overhead}) {
  const n=routed.length,seed={order:[],short:0,cost:0,peak:0,fetch:0};
  const pending=pool.filter(m=>required.has(m.id));
  const reserved=total(pending.map(m=>m.cards.length));
  const terminals=pool.filter(m=>endsShort(m)===head);
  const rows=Array.from({length:n+1},()=>[]);
  // A cheap optional peer must not crowd a slower required site out of
  // every prefix. Keep an additional small beam for mandatory progress.
  const progress=Array.from({length:n+1},()=>[]);
  const closer=(a,b)=>a.pending!==b.pending?a.pending<b.pending:better(a,b);
  for(const [end,p] of advance(coordinator,[seed]).entries()) if(p&&end<n&&n-end>=reserved)
    rows[end].push({...p,key:'',pending:pending.length,reserved,gpus:coordinator.cards.length});
  function retain(list,next,compare,width) {
    if(list.length===width&&!compare(next,list.at(-1))) return;
    // Several cuts can yield the same machine order at this endpoint.
    // Keep one so that the other beam slots still explore different peers.
    const same=list.findIndex(p=>p.key===next.key);
    if(same>=0) {
      if(!compare(next,list[same])) return;
      list.splice(same,1);
    }
    let at=list.length;
    while(at&&compare(next,list[at-1])) at--;
    list.splice(at,0,next);
    if(list.length>width) list.pop();
  }
  for(let start=1;start<n;start++) {
    for(const p of progress[start]) if(!rows[start].some(row=>row.key===p.key)) rows[start].push(p);
    if(!rows[start].length) continue;
    const local=[];
    local[start]=seed;
    for(const [i,m] of pool.entries()) {
      // Solve one site's ordered GPU intervals once for all incoming
      // prefixes at this cut. Cache ownership and fixed helpers are binding.
      const intervals=advance(m,local);
      if(!intervals.length) continue;
      const needed=required.has(m.id);
      for(const prev of rows[start]) {
        if(prev.order.includes(m)) continue;
        const left=prev.pending-Number(needed);
        const reserve=prev.reserved-(needed?m.cards.length:0);
        if(prev.order.length+1+left>most||start+m.cards.length+reserve>n) continue;
        const order=[...prev.order,m],key=prev.key+','+i;
        const gpus=prev.gpus+m.cards.length;
        const final=left===0&&endsShort(m)===head;
        const more=order.length<most&&terminals.some(t=>!order.includes(t));
        if(!more&&!final) continue;
        let full,tail;
        for(let end=start+m.cards.length;end<=n-reserve;end++) {
          const next=intervals[end];
          if(!next||(end===n?!final:!more)) continue;
          // Intermediate trips use a full reply. Only the actual tail
          // can send the short head vector. Include measured peer hops
          // while pruning, before the final exact pipeline comparison.
          const net=end===n&&head?(tail??=timing(order,true)):(full??=timing(order,false));
          const cost=prev.cost+next.cost,peak=Math.max(prev.peak,next.peak);
          const round=cost+gpus*overhead+net.linkMs;
          const batch=Math.max(peak+overhead,net.batchMs);
          const candidate={order,key,gpus,pending:left,reserved:reserve,cost,peak,
            short:prev.short+next.short,fetch:prev.fetch+next.fetch,
            first:balance?batch:round,second:balance?round:batch};
          retain(rows[end],candidate,better,beamWidth);
          if(end<n&&left<pending.length) retain(progress[end],candidate,closer,4);
        }
      }
    }
  }
  for(const p of rows[n]) remember(p.order);
}

// At eight machines even a forced set has 40,320 orders. At a given subset
// and next layer every possible continuation sees exactly the same free
// cards and remaining files. Keep a best prefix at EVERY such position,
// including a least-short prefix for the diagnostic when nothing fits.
// Relay cost for a subset depends on its final machine, so retain each
// possible ending separately. The shortlist is exact for whole-layer fit.
// Helper-only alternatives are evaluated on the shortlisted orders.
function largeOrders(coordinator,pool,{include,current,most,wantsHead,returnMode,spare,demand,stages,forced,timing}) {
  const n=routed.length;
  const endsShort=m=>wantsHead&&m.tail===true;
  const modes=new Set(pool.map(endsShort));
  if(returnMode==='head') modes.delete(false);
  if(!modes.size||most<1) return [];
  const orders=new Map();
  const remember=order=>orders.set(order.map(m=>pool.indexOf(m)).join(','),order);
  let closest;
  // One pass for decoding time, another for a balanced prompt pipeline,
  // reserving a cushion where requested. Neither discards a tight fit.
  for(const head of modes) for(const balance of [false,true]) {
    const less=balance&&spare?cushion:0;
    const better=(a,b)=>!b||a.short<b.short||(a.short===b.short&&
      (a.first<b.first||(a.first===b.first&&(a.second<b.second||(a.second===b.second&&a.fetch<b.fetch)))));
    // Advance through all the cards of one machine, in their fixed order.
    function advance(machine,from) {
      const fixed=forced?.(machine,less);
      for(const [i,card] of machine.cards.entries()) {
        const grid=demand(machine,card,machine===coordinator&&i===0,head);
        const room=Math.max(0,budget(card)-less),ms=card.layerMs??defaultLayerMs;
        const price=stages?.get(machine);
        const to=[];
        for(let start=0;start<n;start++) {
          const prefix=from[start];
          if(!prefix) continue;
          let fetch=prefix.fetch;
          for(let end=start+1;end<=n;end++) {
            const count=end-start,need=grid[start][count];
            if(need===Infinity) break; // every longer cut also lacks this file
            if(!machine.held.includes(end-1)) fetch++;
            if(fixed&&!fixed[i].fits(start,count)) continue;
            const elapsed=price?price.cost(i,start,count)+(fixed?.[i].ms??0):count*ms;
            const load=price?.plan?.exact||price?.wholePhases?residentPeak(price,i,start,count,fixed?.[i]):elapsed;
            const cost=prefix.cost+elapsed,peak=Math.max(prefix.peak,load);
            const next={order:prefix.order,short:prefix.short+Math.max(0,need+(fixed?.[i].bytes??0)-room),cost,peak,
              first:balance?peak:cost,second:balance?cost:peak,fetch};
            if(better(next,to[end])) to[end]=next;
          }
        }
        from=to;
      }
      return from;
    }
    if(timing) {
      boundedOrders(coordinator,pool,{advance,required:new Set(include),most,head,endsShort,timing,balance,better,remember,
        overhead:stages?.get(coordinator)?.measuredService?0:cardMs});
      continue;
    }
    // Only the small-pool branch indexes subsets by bit mask.
    const required=pool.reduce((mask,m,i)=>include.includes(m.id)?mask|1<<i:mask,0);
    const states=Array(1<<pool.length);
    states[0]=advance(coordinator,[{order:[],short:0,cost:0,peak:0,fetch:0}]);
    for(let used=0;used<states.length;used++) {
      const from=states[used];
      if(!from) continue;
      for(const [i,m] of pool.entries()) {
        const bit=1<<i,mask=used|bit;
        if(used&bit) continue;
        const path=advance(m,from),last=path[n];
        if(last&&(mask&required)===required&&endsShort(m)===head) {
          if(!last.short) remember([...last.order,m]);
          else if(!balance&&(!closest||last.short<closest.short)) closest={short:last.short,order:[...last.order,m]};
        }
        for(let end=1;end<n;end++) {
          const next=path[end];
          if(!next||next.order.length+1>=most) continue;
          const row=states[mask]??=[];
          if(better(next,row[end])) row[end]={...next,order:[...next.order,m]};
        }
      }
    }
  }
  if(!orders.size&&closest) remember(closest.order);
  if(current?.length&&current.length<=most&&current.every(id=>pool.some(m=>m.id===id))&&
     new Set(current).size===current.length&&include.every(id=>current.includes(id)))
    remember(current.map(id=>pool.find(m=>m.id===id)));
  if(!orders.size) throw Error('No layer split fits the layer files of these machines. Let one of them download layers, without --cache-only');
  return [...orders.values()];
}

// `coordinator` and every machine: {id, cards: [{id,freeBytes,vramLimitBytes,
// layerMs,worker}], held: [layers], download: may it fetch others}. A machine
// also has {rttMs,upMbps,downMbps,link,format,tail}, seen from the coordinator.
export function chooseChain({tokens,profile,outputCap=stageCap,rows,draftMode,policy,depth=defaultGpuPipeline,returnMode,
  coordinator,machines,include=[],exclude=[],current,order,links,hops,spare=false,most=maxBoxes,expertPlan,previous}) {
  const model=gpuModel(profile),context=stageContext(tokens,outputCap),prefillRows=plannedRows(rows,context);
  // Batches sent ahead carry about as many rows per round trip as fixed-3.
  const draft=gpuDraftSelection(draftMode,{policy}),k=draft.draftMode==='ahead'?3:draft.proposalLimit;
  const maxDraft=draft.draftMode==='fixed'?mtp.width:maxGpuDraft,weights=layerWeights(model,true);
  const pinned=expertPlan?.exact?.fixed;
  if(pinned?.length) include=[...new Set([...include,...pinned.map(m=>m.site).filter(id=>id!=='coordinator')])];
  const {byId,pool,admits}=selectMachines(machines,include,exclude);
  if(order&&(!Array.isArray(order)||!order.length||new Set(order).size!==order.length||!admits(order)))
    throw Error('The loaded route does not match the selected machines');
  for(const m of [coordinator,...machines]) {
    if(!Array.isArray(m.cards)||!m.cards.length||m.cards.length>maxCards) throw Error('Expected 1 to '+maxCards+' GPUs per machine');
    for(const c of m.cards) {
      if(!Number.isSafeInteger(c.freeBytes)||c.freeBytes<0) throw Error('Invalid freeBytes on '+c.id);
      if(c.vramLimitBytes!==undefined&&(!Number.isSafeInteger(c.vramLimitBytes)||c.vramLimitBytes<=0)) throw Error('Invalid vramLimitBytes on '+c.id);
      if(c.layerMs!==undefined&&!(Number.isFinite(c.layerMs)&&c.layerMs>0)) throw Error('Invalid layerMs on '+c.id);
    }
  }
  const source=new Set(coordinator.held);
  const usable=new Map([coordinator,...machines].map(m=>[m,new Set([...m.held,...(m.download?source:[])])]));
  // Offers are candidates. Only active cards consume layers. A chain
  // always reserves at least one routed layer per coordinator GPU.
  if(!Number.isSafeInteger(most)||most<1) throw Error('Invalid active machine count');
  most=Math.min(most,maxBoxes,routed.length-coordinator.cards.length);
  const required=[...new Set(order??include)].map(id=>byId.get(id));
  if(most<1||required.length>most||coordinator.cards.length+total(required.map(m=>m.cards.length))>routed.length)
    throw Error('Too many required machines or GPUs for '+routed.length+' routed layers');
  const wantsHead=depth>1&&returnMode!=='full'&&nativeExperts(profile);
  // The same budget table serves the subset search and the final exact cut.
  // Only the first card owns the decoder. gpuBudget charges the tail only
  // for a range ending at the final layer of a short-return session.
  const tables=new Map();
  function demand(machine,card,first,head) {
    if(!tables.has(machine)) tables.set(machine,new Map());
    const reserve=runtimeReserve(card.worker),key=[first,head,reserve].join(','),byKind=tables.get(machine);
    if(!byKind.has(key)) byKind.set(key,routed.map((_,start)=>Array.from({length:routed.length-start+1},(_,count)=>{
      if(!count) return 0;
      const segments=Array.from({length:count},(_,j)=>start+j);
      if(!holds(segments,usable.get(machine))) return Infinity;
      return gpuBudget(first?0:1,{segments,blocks:segments.map(p=>routed[p])},context,model,weights,prefillRows,maxDraft,head,reserve,draft.draftMode==='ahead',true).estimatedVramBytes;
    })));
    return byKind.get(key);
  }
  // A loaded session keeps its machines and their order.
  const fixed=order?.map(id=>byId.get(id));
  const stages=chainStages(expertPlan,profile,coordinator,fixed??pool);
  const options=()=>({rows:prefillRows,tile:Math.min(k+1,outputCap),depth,k,links,hops,
    measuredService:stages?.get(coordinator)?.measuredService});
  if(pinned?.length&&!stages) throw Error('Fixed Nano expert placement needs matching card prices');
  const pinnedCosts=new Map();
  const forced=pinned?.length?(machine,less)=>{
    const site=machine===coordinator?'coordinator':machine.id,key=site+'/'+less;
    if(!pinnedCosts.has(key)) {
      const costs=nanoFixedCosts(machine.cards.map(c=>({...c,site})),expertPlan,less,true);
      if(!costs) throw Error('Invalid fixed Nano expert placement for '+site);
      pinnedCosts.set(key,costs);
    }
    return pinnedCosts.get(key);
  }:undefined;
  const bounded=!fixed&&(pool.length>subsetWidth||pool.length>=6&&links?.length);
  const timing=bounded?routeTiming(options()):undefined;
  const candidates=fixed?[fixed]:pool.length<6?[...chains(pool,required,most)]:
    largeOrders(coordinator,pool,{include,current,most,wantsHead,returnMode,spare,demand,stages,forced,timing});
  const prepared=candidates.map(chain=>{
    const cards=[coordinator,...chain].flatMap((m,box)=>m.cards.map(c=>({...c,machine:m,box,budgetBytes:budget(c)})));
    const head=wantsHead&&chain.at(-1).tail===true;
    // The least time that this chain can take, before its layers are known.
    // A scalar layer speed cannot lower-bound a profiled interval. The
    // network, coordinator and per-card fixed costs remain valid bounds.
    const fastest=stages?0:Math.min(...cards.map(c=>c.layerMs??defaultLayerMs));
    const least=estimateChain(chain,cards.map(c=>({...c,layerMs:fastest})),cards.map(()=>routed.length/cards.length),{...options(),head}).roundMs;
    return {chain,cards,head,least};
  }).filter(c=>(returnMode!=='head'||c.head)&&c.cards.length<=routed.length).sort((a,b)=>a.least-b.least);
  if(!prepared.length) throw Error(returnMode==='head'?'No machine can be the last one with --tail':'No machine is left for this session');

  const found=[];
  let closest;
  // Only the private price adapter can retry whole-layer near misses with
  // same-host expert quotes. Preserve bounded, file-compatible orders from
  // this search, including the selection, tail and GPU count constraints.
  const retries=stages?.get(coordinator)?.wholePhases?[]:undefined;
  // With `spare`, keep a half-GiB cushion on every card if a split allows it.
  const results=new Map();
  function place(c) {
    if(!results.has(c)) results.set(c,(spare&&attempt(c,cushion))||attempt(c,0));
    return results.get(c);
  }
  function attempt({chain,cards:all,head},less) {
    const cards=all.map(c=>({...c,budgetBytes:Math.max(0,c.budgetBytes-less)}));
    const grids=all.map((c,i)=>demand(c.machine,c,i===0,head));
    const need=(i,start,count)=>grids[i][start][count];
    const absent=(i,start,count)=>Array.from({length:count},(_,j)=>start+j).filter(p=>!cards[i].machine.held.includes(p)).length;
    // Scope both ordinals and directional prices to the actual machine.
    // Whole layers still have separate prefill and generation prices when
    // no participating GPU can share expert work.
    const scoped=stages&&cards.map(c=>({...c,site:c.box?c.machine.id:'coordinator'}));
    const pricing=scoped&&residentStages(expertPlan,scoped,'nano');
    const split=pricing&&(expertPlan.splits.length||expertPlan.exact)&&cards.some(c=>c.nanoSplit===true);
    if(pinned?.length&&!split) return;
    const {counts,closest:near}=chooseNanoLayers(scoped??cards,()=>true,i=>cards[i].layerMs??defaultLayerMs,
      need,split?pricing:pricing&&{...pricing,split:undefined},previous,less);
    if(!counts&&pinned?.length) return;
    const list=counts??near;
    if(!list) return;
    let start=0,fetch=0;
    const devices=cards.map(({machine,box,...c},i)=>{
      fetch+=absent(i,start,list[i]);
      const estimatedVramBytes=need(i,start,list[i]);
      start+=list[i];
      const budgetBytes=c.budgetBytes+less;
      return {...c,budgetBytes,machine:machine.id,box,estimatedVramBytes,spareBytes:budgetBytes-estimatedVramBytes};
    });
    if(!counts&&less) return;
    if(!counts) {
      const short=devices.filter(d=>d.spareBytes<0),missing=total(short.map(d=>-d.spareBytes));
      if(retries&&Number.isFinite(missing)) {
        retries.push({missing,ids:chain.map(m=>m.id)});
        retries.sort((a,b)=>a.missing-b.missing);
        if(retries.length>8) retries.pop();
      }
      if(!closest||missing<closest.missing) closest={missing,layerCounts:list,text:short.map(d=>(d.box?'machine '+d.machine:'coordinator')+' '+d.id+' short by '+(-d.spareBytes)+' bytes').join(', ')};
      return;
    }
    let placed;
    if(split) {
      placed=nanoSplits({devices:scoped.map((c,i)=>({...c,estimatedVramBytes:devices[i].estimatedVramBytes})),
        layerCounts:counts,stages:pricing,previous,reserved:less});
      if(!placed) return;
      for(const [i,d] of placed.devices.entries()) if(d.ipcBytes) {
        Object.assign(devices[i],{ipcBytes:d.ipcBytes,estimatedVramBytes:d.estimatedVramBytes,
          spareBytes:devices[i].budgetBytes-d.estimatedVramBytes});
      }
    }
    const {expertCostMs,expertPrefillMs,expertServiceMs,expertMoves}=placed??residentPrices(pricing,counts);
    const prices=expertCostMs?{expertCostMs,...(expertPrefillMs&&{expertPrefillMs,expertServiceMs})}:{};
    return {ids:chain.map(m=>m.id),boxes:chain.map(m=>m.cards.map(c=>c.id)),layerCounts:counts,devices,fetch,returnMode:head?'head':'full',
      ...(expertMoves&&{expertMoves}),
      ...(placed?.hipDiagnostics&&{hipDiagnostics:placed.hipDiagnostics}),
      ...prices,...estimateChain(chain,cards,counts,{...options(),head,...prices})};
  }
  let best=Infinity;
  const same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
  for(const c of prepared) {
    const loaded=current&&same(current,c.chain.map(m=>m.id));
    // The list is in order of the least time. Nothing behind this one can win.
    if(!loaded&&c.least>best*(1+worthwhile)) continue;
    const plan=place(c);
    if(!plan) continue;
    found.push(plan);
    best=Math.min(best,plan.roundMs);
  }
  if(!found.length&&pinned?.length) throw Error('Insufficient GPU memory, eligible workers or cached layers for fixed Nano expert placement');
  if(!found.length) {
    const error=Error(closest?
      'Insufficient GPU memory for '+tokens+' prompt and '+outputCap+' output tokens on '+(include.length?'any chain with the requested machines':'all ready machines')+'. Closest split '+closest.layerCounts.join('/')+': '+closest.text:
      'No layer split fits the layer files of these machines. Let one of them download layers, without --cache-only');
    if(retries?.length) Object.defineProperty(error,'shortOrders',{value:retries.map(r=>r.ids)});
    throw error;
  }
  // First the output speed. Among chains that are nearly as fast, the prompt.
  const close=found.filter(p=>p.roundMs<=best*(1+worthwhile));
  let chosen=close.reduce((a,b)=>b.promptTokensPerSecond>a.promptTokensPerSecond*1.001||(Math.abs(b.promptTokensPerSecond/a.promptTokensPerSecond-1)<=.001&&b.roundMs<a.roundMs)?b:a);
  // Equally good orders differ in what has to be downloaded.
  chosen=close.filter(p=>p.roundMs<=chosen.roundMs*1.02&&p.promptTokensPerSecond>=chosen.promptTokensPerSecond*.98).reduce((a,b)=>b.fetch<a.fetch?b:a,chosen);
  const loaded=current&&found.find(p=>same(p.ids,current));
  if(loaded&&chosen.roundMs*(1+worthwhile)>loaded.roundMs) chosen=loaded;
  const speed=p=>Math.round(p.tokensPerSecond);
  const unused=machines.filter(m=>!chosen.ids.includes(m.id)).map(m=>{
    if(exclude.includes(m.id)) return {id:m.id,reason:'left out by --without'};
    // The best chain that has everything chosen and this machine too.
    const all=[...chosen.ids,m.id];
    const longer=prepared.filter(c=>c.chain.length===all.length&&all.every(id=>c.chain.some(x=>x.id===id))).map(place).filter(Boolean).sort((a,b)=>a.roundMs-b.roundMs)[0];
    if(!longer) return {id:m.id,reason:bounded?'not selected by bounded route search':
      'the layers fit without it, and no split that includes it fits'};
    const slower=speed(longer)<speed(chosen);
    return {id:m.id,estimate:longer.tokensPerSecond,reason:'with it about '+speed(longer)+' instead of '+speed(chosen)+' tokens per second'+
      (slower?', because every round makes one more trip':'')};
  });
  const cards=[coordinator,...machines].flatMap(m=>m.cards);
  return {...chosen,unused,rough:cards.some(c=>c.layerMs===undefined)||machines.some(m=>m.upMbps===undefined)};
}

// Between two requests of a loaded session: does another cut help? The free
// memory then excludes what this session itself uses.
export function reviewChain(options,placement,memory=new ResidentMemory()) {
  const seen=[options.coordinator,...options.machines].flatMap(m=>m.cards);
  if(seen.length!==placement.devices.length||seen.some((c,i)=>c.id!==placement.devices[i].id)) throw Error('GPU count changed while resident');
  if(options.expertPlan&&options.machines.some((m,i)=>m.id!==placement.ids[i]))
    throw Error('Machine order changed while resident');
  if(seen.some(c=>!Number.isSafeInteger(c.freeBytes)||c.freeBytes<0)) throw Error('Invalid resident GPU probe');
  const available=memory.unloaded(placement,seen,placement.devices);
  let i=0;
  const unloaded=m=>({...m,cards:m.cards.map(c=>({...c,freeBytes:available[i++]}))});
  const coordinator=unloaded(options.coordinator),machines=options.machines.map(unloaded);
  const plan=chooseChain({...options,coordinator,machines,order:placement.ids,hops:placement.hops,spare:true,previous:placement});
  const from=placement.layerCounts,to=plan.layerCounts;
  const capsChanged=seen.some((c,i)=>c.vramLimitBytes!==placement.devices[i].vramLimitBytes),pressured=seen.some(c=>c.freeBytes<cushion);
  const stages=plan.expertCostMs&&residentStages(options.expertPlan,[coordinator,...machines].flatMap(m=>
    m.cards.map(c=>({...c,site:m===coordinator?'coordinator':m.id}))),'nano');
  const slowest=(counts,priced)=>Math.max(...(priced??(stages?residentPeaks(residentPrices(stages,counts)):
    seen.map((c,i)=>(c.layerMs??defaultLayerMs)*counts[i]))));
  const changed=to.some((n,i)=>n!==from[i])||!isDeepStrictEqual(plan.expertMoves,placement.expertMoves);
  const invalid=placement.expertMoves?.length&&(!stages||
    (options.expertPlan?.inexact!==true&&placement.expertMoves.some(m=>m.inexact))||placement.devices.some((d,i)=>d.ipcBytes&&
    (!seen[i].nanoSplit||budget(plan.devices[i])-d.estimatedVramBytes<nanoMargin)));
  // Pricing is frozen for the lifetime of this chain. The original stage
  // costs already include any resident suffix and its transfer overhead.
  const reload=changed&&(invalid||capsChanged||pressured||
    slowest(to,residentPeaks(plan))*(stages?residentKeepRatio:1)<slowest(from,placement.expertMoves&&residentPeaks(placement)));
  return {from,to:reload?to:from,reload,reason:!reload?'keep':capsChanged?'limits':pressured?'memory-pressure':invalid?'invalid-placement':'balance',
    freeBytes:seen.map(c=>c.freeBytes),marginBytes:cushion};
}

// Historical links only choose whom to introduce. The no-link plan is
// computed over the entire eligible roster, independently of that choice.
export async function confirmNanoRoute(relay,peers,reprice) {
  if(!peers) return relay;
  let plan=relay;
  if(peers.links.length) {
    const direct=reprice(peers.links);
    // Apply the same output-speed band as chooseChain, then prefer prefill.
    const close=direct.roundMs<=relay.roundMs*(1+worthwhile);
    if(direct.hops.includes('direct')&&close&&(
      relay.roundMs>direct.roundMs*(1+worthwhile)||
      direct.promptTokensPerSecond>relay.promptTokensPerSecond*1.001||
      direct.roundMs<relay.roundMs&&direct.promptTokensPerSecond>=relay.promptTokensPerSecond*.999)) plan=direct;
  }
  // keep closes unselected sockets, including all introductions if a
  // different relay roster won. A failed warm-up closes every direct edge.
  if(!await peers.keep(plan)) plan=relay;
  return {...plan,relayed:peers.relayed(plan)};
}

export function describeChain(plan) {
  const parts=[];
  let at=0,card=0;
  const boxes=[['coordinator',plan.devices.filter(d=>d.box===0).length],...plan.ids.map((id,i)=>['machine '+id,plan.boxes[i].length])];
  for(const [name,n] of boxes) {
    const count=total(plan.layerCounts.slice(card,card+n));
    parts.push(name+' layers '+(at+1)+'-'+(at+count));
    at+=count;
    card+=n;
  }
  const speed=', about '+Math.round(plan.tokensPerSecond)+' tokens per second for output and '+Math.round(plan.promptTokensPerSecond)+' for the prompt'+
    (plan.expertCostMs?' (estimated with resident expert costs)':plan.rough?' (a rough estimate, not every card and link has been measured)':'');
  const ways=(plan.hops??[]).flatMap((way,i)=>way==='direct'?['Direct connection from machine '+plan.ids[i]+' to '+plan.ids[i+1]]:
    plan.relayed?.[i]?['Machine '+plan.ids[i]+' to '+plan.ids[i+1]+': through the coordinator, because '+relayText(plan.relayed[i])]:[]);
  return ['Chain: '+parts.join(', ')+speed,...ways,...plan.unused.map(u=>'Machine '+u.id+' unused: '+u.reason)];
}
