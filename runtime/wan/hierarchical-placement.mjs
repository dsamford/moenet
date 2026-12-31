// Shortlist rosters, never admit them. Both models run their actual
// interval solver, memory checks and expert placement on each candidate.
// Input order is canonical on both ends of a Flash assignment.
// Flash assignments are replayed independently. Keep the old descending
// subset order through the full inventory supported by earlier workers.
export const exhaustiveRemote=12;
const GiB=2**30;
const compare=(a,b)=>a-b;
const total=values=>values.reduce((s,n)=>s+n,0);

function* smallRosters(n,slots,chosen=[]) {
  if(!n||!slots) {
    if(chosen.length) yield [0,...chosen.toReversed()];
    return;
  }
  yield* smallRosters(n-1,slots-1,[...chosen,n]);
  yield* smallRosters(n-1,slots,chosen);
}

// Keep alternative ways to serve each cardinality. Neither the fastest
// nor the largest GPUs alone are enough when an extra site costs a hop.
function retain(bucket,candidate) {
  const scores=[candidate.capacity,candidate.speed,
    candidate.speed/(1+candidate.transit),candidate.capacity/(1+candidate.transit)];
  for(let i=0;i<scores.length;i++) {
    const old=bucket[i];
    if(!old||scores[i]>old.value||scores[i]===old.value&&
       (candidate.transit<old.item.transit||candidate.transit===old.item.transit&&
        candidate.speed+candidate.capacity>old.item.speed+old.item.capacity))
      bucket[i]={value:scores[i],item:candidate};
  }
}
const unique=bucket=>new Set(bucket.filter(Boolean).map(entry=>entry.item));
const empty={indices:[],capacity:0,speed:0,transit:0};

// First solve per-site portfolios. Device IDs are local to the site.
// Keep fixed endpoints, and use both effective free space and estimated
// prefill speed. These summaries are only for ranking the shortlist.
function localOptions(cards,required,slots,transit) {
  const fixed=cards.filter(c=>c.fixed),rest=cards.filter(c=>!c.fixed);
  const options=new Map();
  for(const metric of ['speed','capacity','balanced']) {
    const sorted=rest.toSorted((a,b)=>b[metric]-a[metric]||a.i-b.i);
    for(let k=0;k<=sorted.length&&k+fixed.length<=slots;k++) {
      const selected=[...fixed,...sorted.slice(0,k)];
      if(!selected.length&&required) continue;
      const indices=selected.map(c=>c.i).sort(compare),id=indices.join(',');
      if(!options.has(id)) options.set(id,{indices,transit:indices.length?transit:0,
        capacity:total(selected.map(c=>c.capacity)),speed:total(selected.map(c=>c.speed))});
    }
  }
  return [...options.values()];
}

// Dynamic programming over sites and active GPU count, independent of
// the number of bits in a JS integer. Retain at most four states per
// count, then let the model decide between them using actual layer costs.
export function* gpuRosters(inventory,layers,{requiredSites=new Set(),requiredIds=new Set(),
  previous,expertPlan,estimateCost,exhaustive=exhaustiveRemote}={}) {
  const n=inventory.length-1,slots=layers-1;
  if(n<=exhaustive) {
    yield* smallRosters(n,slots);
    return;
  }
  const emitted=new Set();
  function* offer(indices) {
    if(!indices.length||indices.length>slots) return;
    const ordered=indices.toSorted(compare),key=ordered.join(',');
    if(emitted.has(key)) return;
    emitted.add(key);
    yield [0,...ordered];
  }
  const all=inventory.slice(1).map((_,i)=>i+1);
  yield* offer(all);
  if(previous?.length) {
    const ids=new Set(previous);
    const indices=all.filter(i=>ids.has(inventory[i].id));
    if(indices.length===previous.length) yield* offer(indices);
  }
  const groups=new Map(),fixed=new Set(requiredIds);
  for(const {site,from,to} of expertPlan?.exact?.fixed??[]) for(const id of [from,to]) {
    if(expertPlan.model==='flash') fixed.add(site+'/'+id);
    else if(site==='remote') fixed.add(id);
  }
  const costs=new Map((expertPlan?.cards??[]).map(c=>[c.site+'/'+c.id,c]));
  // Approximate the fixed component only for shortlisting. The interval
  // solver charges it once at the actual cut for every candidate.
  const share=Math.max(1,layers/inventory.length);
  for(const i of all) {
    const d=inventory[i],site=d.site??'remote';
    const card=costs.get(site+'/'+(d.deviceId??d.id)),prices=card?.prefillUs??card?.us;
    const ms=prices?total(prices)/(1000*prices.length)+(card.prefillFixedUs??0)/(1000*share):d.layerMs??1;
    const capacity=Math.min(d.freeBytes,d.vramLimitBytes??Infinity)/GiB;
    const speed=capacity?1/ms:0;
    if(!groups.has(site)) groups.set(site,[]);
    groups.get(site).push({i,capacity,speed,balanced:Math.sqrt(speed*capacity),fixed:fixed.has(d.id)});
  }
  let frontier=[[{item:empty}]];
  for(const [site,cards] of groups) {
    const link=estimateCost?.([inventory[0],inventory[cards[0].i]],[0,0],{});
    const choices=localOptions(cards,requiredSites.has(site),slots,link?.linkMs??0);
    const next=[];
    for(const bucket of frontier) if(bucket) for(const a of unique(bucket)) for(const b of choices) {
      const k=a.indices.length+b.indices.length;
      if(k>slots) continue;
      retain(next[k]??=[],{indices:[...a.indices,...b.indices],capacity:a.capacity+b.capacity,
        speed:a.speed+b.speed,transit:a.transit+b.transit});
    }
    frontier=next;
  }
  for(let k=slots;k>0;k--) if(frontier[k]) for(const option of unique(frontier[k])) yield* offer(option.indices);

  // Single omissions help heterogeneous sites where the last stage
  // needs head weights. Also give each site a chance on its own.
  if(n-1<=slots) for(const omit of all) yield* offer(all.filter(i=>i!==omit));
  if(requiredSites.size<=1) for(const [site,cards] of groups)
    if(!requiredSites.size||requiredSites.has(site)) yield* offer(cards.map(c=>c.i));
}

// Large local suffix pools use a bipartite matching for mandatory relief.
// Reassign helpers when a constrained owner needs one already taken, then
// spend remaining endpoints on the best optional savings. The final set
// is disjoint and feasible, though not necessarily globally cheapest.
export function largePoolPairs(slots,edges,{short=s=>s.units<0,retain=false}={}) {
  const assigned=new Map(),used=new Set();
  const compare=(a,b)=>a.us-b.us||b.kept-a.kept||a.units-b.units;
  const choices=new Map(slots.map((slot,i)=>[slot,edges[i].filter(e=>e.source===slot).sort(compare)]));
  function augment(source,seen) {
    for(const edge of choices.get(source)) {
      if(seen.has(edge.target)) continue;
      seen.add(edge.target);
      const prior=assigned.get(edge.target);
      if(!prior||augment(prior.source,seen)) {
        assigned.set(edge.target,edge);
        return true;
      }
    }
    return false;
  }
  const mandatory=slots.filter(short).sort((a,b)=>choices.get(a).length-choices.get(b).length);
  for(const source of mandatory) if(!augment(source,new Set())) return;
  const pairs=[...assigned.values()];
  for(const e of pairs) {used.add(e.source);used.add(e.target);}
  for(const edge of Array.from(choices.values()).flat().sort(compare)) {
    if(!retain&&(edge.us>0||edge.us===0&&!edge.kept)||used.has(edge.source)||used.has(edge.target)) continue;
    pairs.push(edge);
    used.add(edge.source);used.add(edge.target);
  }
  return pairs;
}
