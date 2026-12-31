// Admission only. The hierarchical selector chooses sites and live hops.
// This search holds their order fixed and changes cuts within the held files.
// All prices stay at the coordinator. Each assignment carries only digests.
import {gpuBudget,gpuPlan,layerWeights,plannedRows} from '../../tools/gpu-plan.mjs';
import {estimateChain} from '../../tools/gpu-chain-plan.mjs';
import {stageCap,stageContext} from '../../tools/native-long.mjs';
import {routed} from './network.mjs';
import {gpuModel,nativeExperts} from './gpu-model.mjs';
import {runtimeReserve} from './gpu-cards.mjs';
import {maxBoxes,maxCards} from './layer-files.mjs';
import {defaultGpuPipeline,pipelineDepth} from './lanes.mjs';
import {cardBudget,layoutScore,selectMachines} from './elastic-placement.mjs';
import {residentKeepRatio,validateExpertPlan} from './resident-experts.mjs';
import {poolPair,poolAllowed,kernelPolicy} from './expert-pool.mjs';
import {nanoExpertBytes,nanoIpcBytes,nanoMargin} from './nano-split.mjs';
import {validatePrivateRoute} from './private-experts.mjs';
import {planPrivateNano} from './nano-private-plan.mjs';
import {privateQuotes,privateQuoteBudget} from './private-quotes.mjs';
import {priceCounts,phaseUs,maxHelpers,maxSessionSplits,splitKey} from './private-prices.mjs';

const n=routed.length,all=routed.map((_,i)=>i),keep=Math.log(residentKeepRatio);
const sum=a=>a.reduce((x,y)=>x+y,0);
const requirePlan=(ok,why)=>{if(!ok) throw Error('Private Nano prices: '+why);};
const requireCapacity=(ok,why,limits)=>{
  if(!ok) throw Object.assign(Error('Private Nano prices: '+why),{code:'NANO_PRIVATE_CAPACITY',...limits});
};
const canShare=(a,b,inexact)=>a.site===b.site&&a.nanoSplit===true&&b.nanoSplit===true&&
  poolPair(a.worker,b.worker)&&poolAllowed(a.worker,b.worker,inexact);

async function quotes({options,ask,priced,cache,log},machines) {
  const {profile,tokens,outputCap=stageCap}=options,modelSha256=gpuModel(profile).sha256;
  requirePlan(nativeExperts(profile)&&!options.expertPlan?.exact,'expected MXFP4 without fixed expert prices');
  const rows=plannedRows(options.rows,stageContext(tokens,outputCap));
  const sites=[{...options.coordinator,id:'coordinator'},...machines];
  const caches=new Map(),trips=new Map(),whole=new Map(),terms=new Map();
  requirePlan(new Set(sites.map(s=>s.id)).size===sites.length,'repeated site');
  for(const {id,cards} of sites) {
    requirePlan(typeof id==='string'&&/^[A-Za-z0-9_.:-]{1,96}$/.test(id)&&Array.isArray(cards)&&cards.length&&cards.length<=maxCards&&
      new Set(cards.map(d=>d.id)).size===cards.length,'invalid site inventory');
    for(const c of cards) requirePlan(/^Vulkan(0|[1-9]\d{0,4})$/.test(c.id)&&
      Number.isSafeInteger(c.freeBytes)&&c.freeBytes>=0&&(c.vramLimitBytes===undefined||
        Number.isSafeInteger(c.vramLimitBytes)&&c.vramLimitBytes>0),'invalid device or memory budget');
  }
  const owners=new Set(sites.filter(s=>priced?.(s.id)===true).map(s=>s.id));
  const mixed=owners.size>0&&owners.size!==sites.length;
  if(mixed) log?.('Nano mixed price coverage. Comparing whole and split stages at the common prompt width.');
  await Promise.all(sites.map(async({id:site,cards})=>{
    if(!owners.has(site)) {
      for(const c of cards) {
        requirePlan(Number.isFinite(c.layerMs)&&c.layerMs>0&&c.layerMs<=600000,'a whole-only card lacks a measured layer time');
        whole.set(site+'/'+c.id,Array(n).fill({gen:c.layerMs,prompt:c.layerMs}));
      }
      return;
    }
    const cached=cache?.(site)??{whole:new Map(),splits:new Map()};
    caches.set(site,cached);
    const query=({cards:requested=[],splits=[]})=>privateQuotes({model:'nano',modelSha256,site,cards:requested,splits,probe:cards,
      cache:()=>cached,ask:async(id,q)=>{
        trips.set(id,1+(trips.get(id)??0));
        return ask(id,q);
      }});
    const {shapes,whole:list}=await query({cards:cards.map(c=>c.id)});
    const ms=(v,phase)=>phaseUs(shapes,v,mixed?'prefill':phase,rows)/1000;
    for(const w of list) whole.set(site+'/'+w.card,w.us.map(l=>({gen:ms(l,'verify'),prompt:ms(l,'prefill')})));
    terms.set(site,{ms,query,cached});
  }));
  return {modelSha256,sites,rows,whole,terms,counts:()=>({trips:Object.fromEntries(trips),
    questions:Object.fromEntries([...caches].map(([id,c])=>[id,c.splits.size]))})};
}

// Select machines using the same verification and prefill widths that will
// price the final layout. This whole-layer table stays at the coordinator.
export async function privateNanoRoster(input) {
  const {options}=input,{machines,include,exclude}=options;
  const {pool}=selectMachines(machines,include,exclude);
  const {modelSha256,sites,whole}=await quotes(input,pool);
  const cards=sites.flatMap(({id:site,cards})=>cards.map(({id})=>({site,id,
    us:whole.get(site+'/'+id).map(l=>Math.max(1,Math.round(l.gen*1000))),
    prefillUs:whole.get(site+'/'+id).map(l=>Math.max(1,Math.round(l.prompt*1000)))})));
  const expertPlan=validateExpertPlan({model:'nano',modelSha256,cards,splits:[],links:[]},'nano',modelSha256);
  return {...options,expertPlan};
}

// Two enrolled sites use the same solver, then the original private-route
// checker independently reapplies all file, pool, IPC and device budgets.
export async function choosePrivateNano({worker,options,machine={},pipeline=defaultGpuPipeline,...hooks}) {
  const {layers,devices,returnHead=false}=options,local=layers?.localCards;
  requirePlan(Number.isInteger(local)&&local>0&&local<devices.length&&!layers.boxes,'expected one fixed GPU roster per site');
  const start=layers.remoteFrom??0,end=layers.localTo??n;
  requirePlan(Number.isInteger(start)&&start>=0&&Number.isInteger(end)&&end<=n&&start<=end,'invalid layer file bounds');
  const coordinator={id:'coordinator',held:all.slice(0,end),cards:devices.slice(0,local)};
  const remote={...machine,id:worker,tail:returnHead,download:false,held:all.slice(start),cards:devices.slice(local)};
  const result=await choosePrivateNanoChain({...hooks,options:{...options,depth:pipeline,order:[worker],
    coordinator,machines:[remote],returnMode:returnHead?'head':'full'}});
  const placement=planPrivateNano({route:result.route,worker},worker,options);
  return {...result,placement};
}

export async function choosePrivateNanoChain(input) {
  const {options,previous,inexact=false}=input;
  const {tokens,profile,outputCap=stageCap,coordinator,machines,include=[],exclude=[],order,depth=defaultGpuPipeline,
    draftMode,returnMode,policy,links,hops}=options;
  const {admits,byId}=selectMachines(machines,include,exclude);
  requirePlan(Array.isArray(order)&&order.length&&order.length<=Math.min(options.most??maxBoxes,maxBoxes)&&new Set(order).size===order.length&&
    admits(order)&&typeof inexact==='boolean','expected an approved ordered chain');
  const chain=order.map(id=>byId.get(id)),head=pipelineDepth(depth,options.rows)>1&&returnMode!=='full'&&chain.at(-1).tail===true;
  requirePlan(returnMode!=='head'||head,'the last worker lacks the output head');
  const boxes=chain.map(m=>m.cards.map(c=>c.id)),layers={localCards:coordinator.cards.length,boxes:boxes.map(b=>b.length)};
  const native=[coordinator,...chain].flatMap(m=>m.cards.map(c=>runtimeReserve(c.worker)));
  requirePlan(native.length<=n&&nativeExperts(profile),'expected at most 28 active MXFP4 GPUs');
  const model=gpuModel(profile),weights=layerWeights(model,true);
  const sized=gpuPlan(tokens,native.length-layers.localCards,profile,undefined,outputCap,options.rows,draftMode,head,native,policy,layers);
  const {modelSha256,sites,rows,whole,terms,counts}=await quotes(input,chain);
  const cards=sites.flatMap(({id:site,cards},box)=>cards.map(d=>({...d,box,site,budgetBytes:cardBudget(d),name:site+'/'+d.id})));
  const assigned=cards.map(c=>whole.get(c.name));
  const can=cards.map((d,i)=>cards.flatMap((e,j)=>i!==j&&terms.has(d.site)&&canShare(d,e,inexact)?[j]:[]));
  const k=sized.draftMode==='ahead'?3:sized.proposalLimit;
  const net={rows,k,tile:Math.min(k+1,outputCap),depth,head,links,hops};
  const time=(gen,prompt,service,counts)=>{
    const prices={expertCostMs:gen,expertPrefillMs:prompt,expertServiceMs:service};
    const estimate=estimateChain(chain,cards,counts,{...net,...prices});
    const batchMs=rows*1000/estimate.promptTokensPerSecond;
    return {...prices,...estimate,batchMs,score:layoutScore({},{batchMs,roundMs:estimate.roundMs})};
  };

  // Price every permitted interval. A short card can only receive credit
  // for relief within its own site. Always recheck actual assignments.
  const choices=cards.map((c,i)=>{
    const site=sites[c.box],held=new Set(site.held);
    const usable=new Set([...held,...(site.download?coordinator.held:[])]);
    return all.map(start=>{
      let gen=0,prompt=0,fetch=0;
      const cuts=[];
      for(let end=start;end<n;end++) {
        if(!usable.has(end)) break;
        if(!held.has(end)) fetch++;
        const count=end-start+1;
        const segments=all.slice(start,end+1),blocks=routed.slice(start,end+1);
        const bytes=gpuBudget(i,{segments,blocks},sized.context,model,weights,rows,sized.maxDraft,head,native[i],
          sized.draftMode==='ahead',true).estimatedVramBytes;
        gen+=assigned[i][end].gen;
        prompt+=assigned[i][end].prompt;
        const spare=c.budgetBytes-bytes;
        if(spare<0&&(!can[i].length||spare+448*count*nanoExpertBytes<nanoMargin+nanoIpcBytes)) continue;
        cuts.push({count,start,end:end+1,spare,gen,prompt,fetch});
      }
      return cuts;
    });
  });
  // Keep a bounded set of prefixes per end point, including at least one
  // whole-layer option whenever one exists. Each site covers one interval.
  const rank=(a,b)=>a.peak-b.peak||a.gen-b.gen||a.short-b.short||a.fetch-b.fetch;
  let at=[[{cuts:[],room:0,short:0,peak:0,gen:0,fetch:0}]];
  for(const [i,c] of cards.entries()) {
    const next=[],last=cards[i+1]?.site!==c.site;
    for(const [start,group] of at.entries()) if(group) for(const cut of choices[i][start]) {
      if(cut.end>n-(cards.length-i-1)) break;
      for(const prefix of group) {
        const room=prefix.room+cut.spare;
        if(last&&room<0) continue;
        (next[cut.end]??=[]).push({cuts:[...prefix.cuts,cut],peak:Math.max(prefix.peak,cut.prompt),room:last?0:room,
          short:prefix.short+Math.max(0,-cut.spare),gen:prefix.gen+cut.gen,fetch:prefix.fetch+cut.fetch});
      }
    }
    at=next.map(group=>{
      group.sort(rank);
      const top=group.slice(0,32);
      const plain=group.find(s=>!s.short);
      if(plain&&!top.includes(plain)) top.push(plain);
      return top;
    });
  }
  const candidates=at[n]??[];

  // Carry an incumbent only after rechecking coverage, files, prices,
  // ownership, capacities and the exact digests on this connection.
  let incumbent;
  if(previous?.modelSha256===modelSha256&&previous.layers?.length===cards.length&&
     previous.layers.every(([id],i)=>id===cards[i].name)) {
    validatePrivateRoute(previous,'nano',modelSha256);
    let start=0;
    const cuts=previous.layers.map(([,count],i)=>{
      const cut=choices[i][start].find(v=>v.count===count);
      start+=count;
      return cut;
    });
    if(cuts.every(Boolean)) incumbent={cuts,fetch:sum(cuts.map(c=>c.fetch))};
  }

  requireCapacity(incumbent||candidates.length,'no layer cut fits the files and memory of this chain');

  // Ask for each shape at most once per connection. Reserve scarce quote
  // slots for short cards first, then for speed-only improvements. A group
  // is always a single quote: never combine independent sets of rare IDs.
  const wanted=new Map(),prices=cards.map(()=>new Map()),budgetCheck=privateQuoteBudget('Nano',input.log);
  function request(i,layer,helpers) {
    const {site,id}=cards[i],{cached}=terms.get(site);
    if(!wanted.has(site)) wanted.set(site,{list:new Map(),left:maxSessionSplits-cached.splits.size});
    const bucket=wanted.get(site),q={layer,from:id,helpers:helpers.map(([j,n])=>[cards[j].id,n])};
    const key=splitKey(q);
    if(bucket.list.has(key)) return;
    if(!cached.splits.has(key)) {
      if(!bucket.left) return budgetCheck.skip(site);
      bucket.left--;
    }
    bucket.list.set(key,{i,helpers,q});
  }
  // Keep a previously accepted group eligible even when a later snapshot
  // changes the order of free memory, or no longer forces a split.
  if(incumbent) for(const [layer,moves] of Map.groupBy(previous.moves,m=>m.layer)) {
    const i=cards.findIndex(c=>c.site===moves[0].site&&c.id===moves[0].from);
    const helpers=moves.map(m=>[can[i].find(j=>cards[j].id===m.to),m.experts]);
    if(helpers.length<=maxHelpers&&helpers.every(([j,count])=>j!==undefined&&priceCounts.includes(count)))
      request(i,layer,helpers);
  }
  const owners=new Map();
  for(const {cuts} of [incumbent,...candidates].filter(Boolean)) for(const [i,c] of cuts.entries()) if(can[i].length)
    for(let layer=c.start+1;layer<=c.end;layer++) {
      const key=i+'/'+layer,old=owners.get(key);
      if(!old||c.spare<old.spare) owners.set(key,{i,layer,spare:c.spare,cuts});
    }
  const need=o=>o.spare<(options.spare?nanoMargin:0);
  function singles({i,layer}) {
    for(const j of can[i]) for(const count of priceCounts) request(i,layer,[[j,count]]);
  }
  // First cover the cheapest single-helper search space. Then try groups
  // of up to four when no one card may have enough room. Rotating the first
  // helper also rotates which card gets the rarest experts.
  for(const o of owners.values()) if(need(o)) singles(o);
  for(const o of owners.values()) if(need(o)&&can[o.i].length>1) {
    const {i,layer,cuts}=o,byRoom=can[i].toSorted((a,b)=>cuts[b].spare-cuts[a].spare);
    for(const j of byRoom) for(const limit of priceCounts) {
      const group=[];
      let remaining=480;
      for(const target of [j,...byRoom.filter(k=>k!==j)].slice(0,maxHelpers)) {
        const count=priceCounts.findLast(n=>n<=limit&&n<=remaining&&
          cuts[target].spare>=nanoIpcBytes+nanoMargin+n*nanoExpertBytes);
        if(!count) break;
        group.push([target,count]);
        remaining-=count;
        if(group.length>1) request(i,layer,group.slice());
      }
    }
  }
  for(const o of owners.values()) if(!need(o)) singles(o);
  await Promise.all([...wanted].map(async([site,{list}])=>{
    const {query,ms}=terms.get(site),items=[...list.values()];
    const {splits}=await query({splits:items.map(a=>a.q)});
    for(const [p,quote] of splits.entries()) if(quote) {
      const {i,helpers,q:{layer}}=items[p];
      const value=(k,phase='prefill')=>ms(quote.us.map(v=>v[k]),phase);
      if(!prices[i].has(layer)) prices[i].set(layer,[]);
      prices[i].get(layer).push({i,layer,gen:value(0,'verify'),prompt:value(0),own:value(1),
        helpers:helpers.map(([j,experts],k)=>({j,experts,set:quote.sets[k],help:value(k+2)}))});
    }
  }));
  const alternatives=(cuts,i)=>Array.from({length:cuts[i].count},(_,k)=>prices[i].get(cuts[i].start+k+1)??[]).flat();
  let cushion=options.spare;
  function evaluate(layout,parts) {
    const {cuts}=layout,spare=cuts.map(c=>c.spare),ipc=cards.map(()=>0),pairs=new Set(),served=cards.map(()=>new Set());
    const gen=cuts.map(c=>c.gen),prompt=cuts.map(c=>c.prompt),service=prompt.slice();
    for(const {i,layer,helpers,gen:g,prompt:p,own} of parts.values()) {
      const before=assigned[i][layer-1];
      gen[i]+=g-before.gen;
      prompt[i]+=p-before.prompt;
      service[i]+=own-before.prompt;
      for(const {j,experts,help} of helpers) {
        // The owner's elapsed time already includes all copies and waits.
        // Only the helper's physical demand accumulates across owners.
        service[j]+=help;
        served[j].add(i);
        const pair=i+'/'+j;
        if(!pairs.has(pair)) {pairs.add(pair);ipc[i]+=nanoIpcBytes;ipc[j]+=nanoIpcBytes;}
        spare[i]+=experts*nanoExpertBytes;
        spare[j]-=experts*nanoExpertBytes;
      }
    }
    const left=spare.map((x,i)=>x-ipc[i]-(ipc[i]||cushion?nanoMargin:0));
    const shared=served.some((v,j)=>cards[j].worker?.backend==='hip'&&v.size>1);
    const layerCounts=cuts.map(c=>c.count);
    return {layout,parts,layerCounts,ipc,spare:spare.map((x,i)=>x-ipc[i]),left,shared,
      timing:time(gen,prompt,service,layerCounts)};
  }
  const best=(states)=>states.reduce((a,b)=>!a||b.timing.score<a.timing.score?b:a,undefined);
  function fit(layout,allowShared) {
    let state=evaluate(layout,new Map());
    for(;;) {
      let i=0;
      for(const [j,bytes] of state.left.entries()) if(bytes<state.left[i]) i=j;
      if(state.left[i]>=0) return state;
      let next;
      for(const p of alternatives(layout.cuts,i)) {
        if(state.parts.has(p.layer)) continue;
        const trial=evaluate(layout,new Map(state.parts).set(p.layer,p));
        if((trial.shared&&!allowShared)||trial.left[i]<=state.left[i]||p.helpers.some(({j})=>trial.left[j]<0)) continue;
        if(!next||Math.min(0,trial.left[i])>Math.min(0,next.left[i])||
          Math.min(0,trial.left[i])===Math.min(0,next.left[i])&&trial.timing.score<next.timing.score) next=trial;
      }
      if(!next) return;
      state=next;
    }
  }
  function faster(state) {
    for(;;) {
      let next;
      for(let i=0;i<cards.length;i++) for(const p of alternatives(state.layout.cuts,i)) {
        if(state.parts.has(p.layer)) continue;
        const trial=evaluate(state.layout,new Map(state.parts).set(p.layer,p));
        if(trial.shared||trial.left.some(b=>b<0)) continue;
        if(trial.timing.score<(next??state).timing.score-1e-6) next=trial;
      }
      if(!next) return state;
      state=next;
    }
  }
  function recheck() {
    if(!incumbent) return;
    const parts=new Map();
    for(const [layer,moves] of Map.groupBy(previous.moves,m=>m.layer)) {
      const i=cards.findIndex(c=>c.site===moves[0].site&&c.id===moves[0].from);
      const found=prices[i].get(layer)?.find(p=>p.helpers.length===moves.length&&p.helpers.every((h,k)=>
        h.set===moves[k].set&&h.experts===moves[k].experts&&cards[h.j].id===moves[k].to));
      if(!found) return;
      parts.set(layer,found);
    }
    const state=evaluate(incumbent,parts);
    if(state.left.every(x=>x>=0)) return state;
  }
  function select() {
    const old=recheck();
    let fits=candidates.map(c=>fit(c,false)).filter(Boolean);
    if(!fits.length&&!old) fits=candidates.map(c=>fit(c,true)).filter(Boolean);
    const baseline=best(fits.filter(s=>s.parts.size===0));
    const start=best(fits),better=start&&faster(start);
    const winner=baseline&&baseline.timing.score<=better.timing.score+keep?baseline:better;
    const chosen=old&&(!winner||old.timing.score<=winner.timing.score+keep)?old:winner;
    return chosen&&{chosen,kept:chosen===old,wholeRoundMs:baseline?.timing.roundMs??null};
  }
  let result=select();
  if(!result&&options.spare) {cushion=false;result=select();}
  const limits=budgetCheck.summary();
  requireCapacity(result,limits.quoteBudget?'split quote limit reached without finding a feasible layout':
    'no private layout fits the approved budgets',limits);
  const {chosen:{layout,parts,layerCounts,ipc,spare,timing},kept,wholeRoundMs}=result;
  const moves=[...parts.values()].sort((a,b)=>a.layer-b.layer).flatMap(({i,layer,helpers})=>
    helpers.map(({j,experts,set})=>({site:cards[i].site,from:cards[i].id,to:cards[j].id,layer,experts,set})));
  const route=validatePrivateRoute({version:1,modelSha256,...(inexact&&{inexact}),
    layers:cards.map((c,i)=>[c.name,layerCounts[i]]),moves},'nano',modelSha256);
  const devices=cards.map(({site,name,nanoSplit,...d},i)=>({...d,machine:site,
    estimatedVramBytes:d.budgetBytes-spare[i],spareBytes:spare[i],...(ipc[i]&&{ipcBytes:ipc[i]})}));
  const expertMoves=moves.map(m=>{
    const native=id=>cards.find(c=>c.site===m.site&&c.id===id).worker;
    return {...m,bytes:m.experts*nanoExpertBytes,...kernelPolicy(native(m.from),native(m.to),inexact)};
  });
  const {score,expertCostMs,expertPrefillMs,expertServiceMs,...estimates}=timing;
  const costs={expertCostMs,expertPrefillMs,expertServiceMs};
  const placement={ids:order,boxes,layerCounts,devices,expertMoves,fetch:layout.fetch,returnMode:head?'head':'full',
    ...estimates,unused:[],rough:true,policy:'private-experts'};
  return {route,placement,costs,network:{rows,k,tile:net.tile,depth,head},
    roundMs:timing.roundMs,batchMs:timing.batchMs,wholeRoundMs,kept,...counts(),...limits};
}
