// Each owner keeps its router and state. A helper serves whole layers of
// its own as well as selected experts. No peer opens another file.
import {largePoolPairs} from './hierarchical-placement.mjs';
import {routed} from './network.mjs';
import {isDeepStrictEqual} from 'node:util';
import {exactLayout} from './resident-exact.mjs';
import {applyResidentSplit,residentPeak,residentPeaks,residentPrices} from './resident-experts.mjs';
import {kernelPolicy} from './expert-pool.mjs';
import {compatibleNanoPair,nanoExpertBytes,nanoIpcBytes,nanoMargin} from './nano-split.mjs';

const tile=32,experts=512,maxTiles=experts/tile-1,unit=nanoExpertBytes*tile;
// A reload attempt may have already withheld this part of the probe budget.
function reserve(reserved,i) {
  const held=Array.isArray(reserved)?reserved[i]:reserved;
  return nanoIpcBytes+nanoMargin-Math.min(nanoMargin,Math.max(0,held??0));
}

// A fixed set constrains layer ownership, not just the final split. Its
// accounting is independent of the cut, so include it in the interval DP.
// The full range here only prices the requested sets; the resulting
// ownership constraint and actual memory are checked on every candidate.
export function nanoFixedCosts(cards,plan,reserved=0,partial=false) {
  if(!plan?.exact?.fixed.length) return;
  const priced=exactLayout({model:'nano',plan,partial,cards:cards.map(c=>({...c,
    firstLayer:1,lastLayer:routed.length,spareBytes:2**40}))});
  if(!priced?.fits) return;
  return cards.map(({site,id},i)=>{
    const layers=priced.moves.filter(m=>m.site===site&&m.from===id).map(m=>m.layer);
    const first=Math.min(...layers),last=Math.max(...layers);
    return {fits:(start,count)=>start<first&&start+count>=last,
      bytes:priced.deltas[i]+priced.ipc[i]+(priced.ipc[i]?reserve(reserved,i)-nanoIpcBytes:0),
      ms:priced.costUs[i]/1000,prefillMs:priced.prefillUs[i]/1000,serviceMs:priced.serviceDeltaUs[i]/1000};
  });
}

// Build exactly the card table being launched. Re-credit only margins
// already held back by the outer planner. The allocator charges the full
// physical margin on every participant, regardless of its partner count.
function exactPlacement(devices,layerCounts,plan,reserved,diagnostics=false) {
  let start=0;
  const cards=devices.map((d,i)=>{
    const firstLayer=start+1;
    start+=layerCounts[i];
    const held=nanoMargin+nanoIpcBytes-reserve(reserved,i);
    return {...d,firstLayer,lastLayer:start,spareBytes:d.budgetBytes-d.estimatedVramBytes+held};
  });
  const result=exactLayout({model:'nano',plan,cards,diagnostics});
  if(!result?.fits) return;
  const adjusted=devices.map((d,i)=>{
    const ipcBytes=result.ipc[i],estimatedVramBytes=d.estimatedVramBytes+result.deltas[i]+ipcBytes;
    return {...d,estimatedVramBytes,spareBytes:d.budgetBytes-estimatedVramBytes,...(ipcBytes&&{ipcBytes})};
  });
  if(adjusted.some((d,i)=>d.spareBytes<(d.ipcBytes?reserve(reserved,i)-nanoIpcBytes:0))) return;
  return {devices:adjusted,charge:result,moves:result.moves};
}

// Auto only. Several cards can share the same helper, so the disjoint
// suffix matching below is inapplicable. Bound the shortlist per endpoint.
// Give a deficit credit only for priced blocks in that interval, and
// require the actual grouped allocation to pass before admitting any cut.
function exactCuts(cards,stages,cut,vram,reserved) {
  const plan=stages.plan,{blocks,maxExperts,edges}=plan.exact;
  const index=cards.map(c=>plan.cards.findIndex(d=>c.site===d.site&&c.id===d.id));
  const enabled=cards.map((c,i)=>edges.some(([a,b])=>a===index[i]&&cards.some((d,j)=>
    b===index[j]&&compatibleNanoPair(c,d,stages.inexact))));
  if(!enabled.some(Boolean)) return;
  const cap=Math.floor(maxExperts/tile)*unit;
  const n=routed.length,relief=Array(n+1).fill(0);
  for(const b of blocks) relief[b.layer]=cap;
  for(let k=1;k<=n;k++) relief[k]+=relief[k-1];
  const choices=cards.map(()=>Array.from({length:n},()=>[]));
  for(let i=cards.length-1;i>=0;i--) for(let s=i;s<n;s++) {
    if(!cut(i,s)) continue;
    for(let end=s+1;end<=n;end++) {
      if(i===cards.length-1?end!==n:!choices[i+1][end]?.length) continue;
      const count=end-s,bytes=vram(i,s,count),spare=cards[i].budgetBytes-bytes;
      if(!Number.isFinite(bytes)||spare<0&&(!enabled[i]||spare+relief[end]-relief[s]<reserve(reserved,i))) continue;
      choices[i][s].push({count,end,bytes,spare,peak:residentPeak(stages,i,s,count),cost:stages.cost(i,s,count)});
    }
  }
  // Within a machine the sum of the released bytes is zero. No amount
  // of splitting can repair an aggregate shortfall in this address space.
  const rank=(a,b)=>a.peak-b.peak||a.cost-b.cost||a.short-b.short;
  let paths=[[{counts:[],needs:[],peak:0,cost:0,short:0,room:0}]];
  for(const [i,card] of cards.entries()) {
    const next=[],last=card.site!==cards[i+1]?.site;
    for(const [s,from] of paths.entries()) if(from) for(const choice of choices[i][s]) {
      for(const p of from) {
        const room=p.room+choice.spare;
        if(last&&room<0) continue;
        (next[choice.end]??=[]).push({counts:[...p.counts,choice.count],needs:[...p.needs,choice.bytes],
          peak:Math.max(p.peak,choice.peak),cost:p.cost+choice.cost,
          short:p.short+Math.max(0,-choice.spare),room:last?0:room});
      }
    }
    paths=next.map(group=>group.sort(rank).slice(0,96));
    if(!paths.length) return;
  }
  // The unsplit ranking cannot see the incoming demand required for
  // capacity relief. Compare actual loads on a bounded set of feasible
  // alternatives. Still search the full shortlist for the first fit.
  let best,feasible=0;
  for(const {counts,needs,short} of paths[n]??[]) {
    const devices=cards.map((d,i)=>({...d,estimatedVramBytes:needs[i]}));
    const result=exactPlacement(devices,counts,plan,reserved);
    if(!result) continue;
    const priced=residentPrices(stages,counts,result.charge);
    const candidate={counts,short,peak:Math.max(...residentPeaks(priced)),
      cost:priced.expertCostMs.reduce((s,v)=>s+v,0)};
    if(!best||rank(candidate,best)<0) best=candidate;
    if(++feasible===4) break;
  }
  return best?.counts;
}

function slot(card,i,end,need,reserved) {
  const spare=card.budgetBytes-need,room=spare-reserve(reserved,i);
  const min=Math.max(1,Math.ceil(-room/unit));
  const max=Math.min(maxTiles,Math.floor(room/unit));
  return {card,i,end,short:spare<0,min,max};
}

const exactSiteLimit=8;
// On small sites preserve the exact matching, including tie-breaking.
function match(slots,stages,previous,retain) {
  const old=Array.isArray(previous?.expertMoves)?previous.expertMoves:[];
  const edges=slots.map(()=>[]);
  const better=(a,b)=>!b||a.us<b.us||(a.us===b.us&&(a.kept>b.kept||a.kept===b.kept&&a.units<b.units));
  for(const [i,a] of slots.entries()) for(const [j,b] of slots.entries()) {
    if(i===j||a.min>b.max||!compatibleNanoPair(a.card,b.card,stages.inexact)) continue;
    const {site,id:from}=a.card,to=b.card.id,layer=a.end;
    const before=old.find(m=>m?.site===site&&m.from===from&&m.to===to&&m.layer===layer);
    if(retain&&!before) continue;
    let best;
    for(let units=a.min;units<=b.max;units++) {
      const n=units*tile;
      const kept=Number(before?.experts===n&&before.firstExpert===experts-n&&before.bytes===unit*units);
      if(retain&&!kept) continue;
      const ms=stages.split(a.i,b.i,layer,n);
      if(ms===undefined) continue;
      const option={us:Math.round(ms*1000),units,kept};
      if(better(option,best)) best=option;
    }
    if(!best) continue;
    const edge={...best,source:a,target:b};
    if(slots.length<=exactSiteLimit) edge.mask=(1<<i)|(1<<j);
    edges[i].push(edge);
    edges[j].push(edge);
  }
  if(slots.length>exactSiteLimit) {
    const pairs=largePoolPairs(slots,edges,{short:s=>s.short,retain});
    return pairs&&{pairs:pairs.sort((a,b)=>Math.min(a.source.i,a.target.i)-Math.min(b.source.i,b.target.i))};
  }
  const memo=new Map([[0,{us:0,units:0,kept:0,pairs:[]}]]);
  function solve(mask) {
    if(memo.has(mask)) return memo.get(mask);
    const i=31-Math.clz32(mask&-mask),s=slots[i];
    const fixed=retain&&old.some(m=>m?.site===s.card.site&&(m.from===s.card.id||m.to===s.card.id));
    let best=s.short||fixed?undefined:solve(mask^(1<<i));
    for(const edge of edges[i]) if((mask&edge.mask)===edge.mask) {
      const rest=solve(mask^edge.mask);
      if(!rest) continue;
      const x={us:edge.us+rest.us,units:edge.units+rest.units,kept:edge.kept+rest.kept};
      if(better(x,best)) best={...x,pairs:[edge,...rest.pairs]};
    }
    memo.set(mask,best);
    return best;
  }
  return solve((1<<slots.length)-1);
}

// Input estimates are the original whole-layer budgets, never an already
// adjusted plan. retain revalidates the exact incumbent for hysteresis.
export function nanoSplits({devices,layerCounts,stages,previous,retain=false,reserved=0}) {
  if(stages.plan?.exact) {
    const result=exactPlacement(devices,layerCounts,stages.plan,reserved,!stages.plan.exact.fixed.length);
    if(!result||retain&&!isDeepStrictEqual(previous?.expertMoves??[],result.moves)) return;
    const {hipDiagnostics}=result.charge;
    return {devices:result.devices,...residentPrices(stages,layerCounts,result.charge),
      ...(hipDiagnostics?.blockedOwners&&{hipDiagnostics}),
      ...(result.moves.length&&{expertMoves:result.moves})};
  }
  const groups=new Map(),prices=residentPrices(stages,layerCounts),expertMoves=[];
  let end=0;
  const adjusted=devices.map((d,i)=>{
    if(!groups.has(d.site)) groups.set(d.site,[]);
    end+=layerCounts[i];
    groups.get(d.site).push(slot(d,i,end,d.estimatedVramBytes,reserved));
    return {...d,spareBytes:d.budgetBytes-d.estimatedVramBytes};
  });
  for(const slots of groups.values()) {
    const result=match(slots,stages,previous,retain);
    if(!result) return;
    for(const {source:a,target:b,units} of result.pairs) {
      const bytes=units*unit,n=units*tile;
      expertMoves.push({site:a.card.site,from:a.card.id,to:b.card.id,layer:a.end,firstExpert:experts-n,experts:n,bytes,
        ...kernelPolicy(a.card.worker,b.card.worker,stages.inexact)});
      applyResidentSplit(prices,stages,a.i,b.i,a.end,n);
      for(const [i,delta] of [[a.i,-bytes],[b.i,bytes]]) {
        const d=adjusted[i];
        d.ipcBytes=nanoIpcBytes;
        d.estimatedVramBytes+=delta+nanoIpcBytes;
        d.spareBytes=d.budgetBytes-d.estimatedVramBytes;
        if(d.spareBytes<reserve(reserved,i)-nanoIpcBytes) throw Error('Invalid Nano expert transfer budget');
      }
    }
  }
  if(retain&&expertMoves.length!==(previous?.expertMoves?.length??0)) return;
  return {devices:adjusted,...prices,...(expertMoves.length&&{expertMoves})};
}

// Only called when no whole-layer route fits. A closest cut can be short
// on a GPU with no usable peer. Search other ordered cuts too. Reverse
// reachability discards suffixes that could not fit even with ideal peers.
// Within a site keep each deficit's exact layer and counterpart capacities
// in device order. Different directional links need not be interchangeable.
export function nanoSplitCuts({cards,stages,cut,vram,previous,reserved=0}) {
  if(stages.plan?.exact) return exactCuts(cards,stages,cut,vram,reserved);
  const n=routed.length,options=cards.map(()=>Array.from({length:n},()=>[]));
  const peers=cards.map(a=>cards.map((b,j)=>compatibleNanoPair(a,b,stages.inexact)?j:-1).filter(j=>j>=0));
  if(!peers.some(p=>p.length)) return;
  for(let i=cards.length-1;i>=0;i--) for(let start=i;start<n;start++) {
    if(!cut(i,start)) continue;
    for(let end=start+1;end<=n;end++) {
      if(i===cards.length-1?end!==n:!options[i+1][end]?.length) continue;
      const need=vram(i,start,end-start);
      if(!Number.isFinite(need)) continue;
      const s=slot(cards[i],i,end,need,reserved);
      if(s.short&&(s.min>maxTiles||!peers[i].some(j=>stages.split(i,j,end,s.min*tile)!==undefined))) continue;
      options[i][start].push({...s,ms:residentPeak(stages,i,start,end-start)});
    }
  }
  let paths=[{end:0,cost:0,counts:[]}];
  for(let begin=0;begin<cards.length;) {
    let last=begin;
    while(last+1<cards.length&&cards[last+1].site===cards[begin].site) last++;
    // At a site boundary only the next layer matters. Preserve exhaustive
    // search on small sites. For larger sites cap the number of distinct
    // partial allocations retained for each reachable end layer.
    const next=new Map(),memo=new Map();
    const bounded=last-begin+1>exactSiteLimit;
    let partial;
    function visit(i,path,slots) {
      for(const s of options[i][path.end]) {
        const group=[...slots,s];
        const short=group.reduce((n,x)=>n+Number(x.short),0);
        if(short*2>last-begin+1) continue;
        let cost=path.cost+s.ms*s.ms;
        const counts=[...path.counts,s.end-path.end];
        if(i<last) {
          const key=s.end+'|'+group.map(x=>x.short?(-x.end*(maxTiles+1)-x.min):Math.max(0,x.max)).join();
          if(memo.get(key)<=cost) continue;
          if(memo.size<8192) memo.set(key,cost);
          const candidate={end:s.end,cost,counts};
          if(bounded) {
            if(!partial.has(s.end)) partial.set(s.end,[]);
            partial.get(s.end).push({path:candidate,slots:group,short});
          } else visit(i+1,candidate,group);
          continue;
        }
        if(short) {
          const fit=match(group,stages,previous,false);
          if(!fit) continue;
          for(const {source:a,target:b,units,us} of fit.pairs) {
            const delta=stages.wholePhases?stages.split(a.i,b.i,a.end,units*tile,'prefill'):us/1000;
            cost+=(a.ms+delta)**2-a.ms**2;
          }
        }
        if(!next.has(s.end)||next.get(s.end).cost>cost) next.set(s.end,{end:s.end,cost,counts});
      }
    }
    if(bounded) {
      let frontier=Array.from(paths,path=>({path,slots:[]}));
      for(let i=begin;i<=last&&frontier.length;i++) {
        partial=new Map();
        memo.clear();
        for(const {path,slots} of frontier) visit(i,path,slots);
        frontier=[...partial.values()].flatMap(list=>list.sort((a,b)=>a.path.cost-b.path.cost||a.short-b.short).slice(0,32));
      }
    } else for(const path of paths) visit(begin,path,[]);
    if(!next.size) return;
    paths=next.values();
    begin=last+1;
  }
  return [...paths][0]?.counts;
}
