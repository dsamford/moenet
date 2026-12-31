// One owner keeps its router, state and a prefix of the last routed layer.
// The helper always owns whole layers as well. No peer opens another file.
import {routed} from './network.mjs';
import {compatibleNanoPair,nanoExpertBytes,nanoIpcBytes,nanoMargin} from './nano-split.mjs';

const tile=32,experts=512,maxTiles=experts/tile-1,unit=nanoExpertBytes*tile;
// A reload attempt may have already withheld this part of the probe budget.
function reserve(reserved,i) {
  const held=Array.isArray(reserved)?reserved[i]:reserved;
  return nanoIpcBytes+nanoMargin-Math.min(nanoMargin,Math.max(0,held??0));
}

function slot(card,i,end,need,reserved) {
  const spare=card.budgetBytes-need,room=spare-reserve(reserved,i);
  const min=Math.max(1,Math.ceil(-room/unit));
  const max=Math.min(maxTiles,Math.floor(room/unit));
  return {card,i,end,short:spare<0,min,max};
}

// For a fixed cut solve each site's matching exactly. The bit mask covers
// only that site's (at most eight) GPUs. A short card cannot be left alone.
// On ties keep existing pairs, then move the least weight.
function match(slots,stages,previous,retain) {
  const old=Array.isArray(previous?.expertMoves)?previous.expertMoves:[];
  const edges=slots.map(()=>[]);
  const better=(a,b)=>!b||a.us<b.us||(a.us===b.us&&(a.kept>b.kept||a.kept===b.kept&&a.units<b.units));
  for(const [i,a] of slots.entries()) for(const [j,b] of slots.entries()) {
    if(i===j||a.min>b.max||!compatibleNanoPair(a.card,b.card)) continue;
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
    const edge={...best,a,b,mask:(1<<i)|(1<<j)};
    edges[i].push(edge);
    edges[j].push(edge);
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
  const groups=new Map(),expertCostMs=stages.costs(layerCounts),expertMoves=[];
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
    for(const {a,b,us,units} of result.pairs) {
      const bytes=units*unit,n=units*tile;
      expertMoves.push({site:a.card.site,from:a.card.id,to:b.card.id,layer:a.end,firstExpert:experts-n,experts:n,bytes});
      expertCostMs[a.i]=(Math.round(expertCostMs[a.i]*1000)+us)/1000;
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
  return {devices:adjusted,expertCostMs,...(expertMoves.length&&{expertMoves})};
}

// Only called when no whole-layer route fits. A closest cut can be short
// on a GPU with no usable peer. Search other ordered cuts too. Reverse
// reachability discards suffixes that could not fit even with ideal peers.
// Within a site keep each deficit's exact layer and counterpart capacities
// in device order. Different directional links need not be interchangeable.
export function nanoSplitCuts({cards,stages,cut,vram,previous,reserved=0}) {
  const n=routed.length,options=cards.map(()=>Array.from({length:n},()=>[]));
  const peers=cards.map(a=>cards.map((b,j)=>compatibleNanoPair(a,b)?j:-1).filter(j=>j>=0));
  if(!peers.some(p=>p.length)) return;
  for(let i=cards.length-1;i>=0;i--) for(let start=i;start<n;start++) {
    if(!cut(i,start)) continue;
    for(let end=start+1;end<=n;end++) {
      if(i===cards.length-1?end!==n:!options[i+1][end]?.length) continue;
      const need=vram(i,start,end-start);
      if(!Number.isFinite(need)) continue;
      const s=slot(cards[i],i,end,need,reserved);
      if(s.short&&(s.min>maxTiles||!peers[i].some(j=>stages.split(i,j,end,s.min*tile)!==undefined))) continue;
      options[i][start].push({...s,ms:stages.cost(i,start,end-start)});
    }
  }
  let paths=[{end:0,cost:0,counts:[]}];
  for(let begin=0;begin<cards.length;) {
    let last=begin;
    while(last+1<cards.length&&cards[last+1].site===cards[begin].site) last++;
    // At a site boundary only the next layer matters. Inside the site
    // search depth first with a bounded memo, never dropping a feasible
    // branch when that cache fills. At most eight cards share a site.
    const next=new Map(),memo=new Map();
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
          visit(i+1,{end:s.end,cost,counts},group);
          continue;
        }
        if(short) {
          const fit=match(group,stages,previous,false);
          if(!fit) continue;
          for(const {a,us} of fit.pairs) cost+=(a.ms+us/1000)**2-a.ms**2;
        }
        if(!next.has(s.end)||next.get(s.end).cost>cost) next.set(s.end,{end:s.end,cost,counts});
      }
    }
    for(const path of paths) visit(begin,path,[]);
    if(!next.size) return;
    paths=next.values();
    begin=last+1;
  }
  return [...paths][0]?.counts;
}
