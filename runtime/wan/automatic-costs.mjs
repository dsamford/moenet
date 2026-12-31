// Only the coordinator keeps this history. Split observations cannot
// identify an ordinary layer rate. They can still measure dispatch and,
// with a matched control, the extra work at the end of the chain.
import {phaseHistory,phaseIdentity,phasePoints} from './phase-costs.mjs';
import {fitsResidentFrame,validResidentUs,validateExpertPlan} from './resident-experts.mjs';

function median(a) {
  const sorted=a.slice().sort((x,y)=>x-y),mid=sorted.length>>1;
  return Math.round((sorted[mid]+sorted[sorted.length-1-mid])/2);
}
const compatible=(a,b)=>Math.abs(a-b)<=.1*Math.max(a,b);
const valid=x=>x===0||validResidentUs(x);
const hardware=d=>[d.backend,d.arch,d.path,d.experts,d.driver,d.sha256?.library];

// Match counts, not expert IDs. Equal layer counts without comparable
// helper exposure would classify remote expert work as final blocks.
function exposure(d,devices) {
  const counts=list=>list.map(s=>s.experts).sort((a,b)=>a-b);
  const incoming=d.helperOwners.map(i=>counts(devices[i].splits.filter(s=>s.to===d.index)));
  return [d.layers,counts(d.splits),incoming.sort()];
}

export function automaticHistory() {
  const recent=new Map();
  const key=(scope,binding,d,phase)=>phaseIdentity(scope,binding,d,phase)+'/'+phase;
  function observe(scope,sites,{devices}) {
    const roster=sites.flatMap(({id,binding,devices})=>devices.map(d=>({d,binding:binding??id})));
    // Waiting for a neighbour's products and preparing a remote router
    // are not local dispatch or tail costs, even on identical hardware.
    const exposed=devices.filter(d=>!d.border&&(d.splits.length||d.helperOwners.length));
    if(!exposed.length) return;
    for(const [phase,field,width] of [['gen','generation',scope.verifyRows],['prompt','prefill',scope.joinRows?0:scope.rows]]) {
      const controls=new Map(),rows=[];
      for(const d of exposed) {
        const card=roster[d.index],w=card.d.worker;
        const points=phasePoints(d,field).filter(p=>!width||p.rows===width);
        const batches=points.reduce((n,p)=>n+p.batches,0);
        if(batches<8||points.some(p=>!p.workerRun&&(p.dispatchMs==null||p.dispatchMs<0||!(p.serviceMs>p.dispatchMs)))) continue;
        const shape=exposure(d,devices);
        const keys=points.map(p=>JSON.stringify([d.site,hardware(w),shape,p.rows]));
        const body=points.map(p=>Math.round(1000*(p.serviceMs-(p.dispatchMs??0))));
        if(!body.every(validResidentUs)) continue;
        if(!d.tail&&!d.coordinator&&w.arch&&w.backend) keys.forEach((k,i)=>{
          if(!controls.has(k)) controls.set(k,[]);
          controls.get(k).push(body[i]);
        });
        rows.push({d,card,points,batches,shape,keys,body});
      }
      for(const {d,card,points,batches,shape,keys,body} of rows) {
        const k=key(scope,card.binding,card.d,phase),old=recent.get(k);
        // Match the physical GPU width before amortizing a single dispatch
        // and the observed tail over the original wire frames.
        const frames=points.reduce((s,p)=>s+(p.frames??p.batches),0);
        const mean=fn=>Math.round(points.reduce((s,p,i)=>s+p.batches*fn(p,i),0)/frames);
        const fixedUs=mean(p=>1000*(p.dispatchMs??0));
        const tailUs=d.tail&&keys.every(k=>controls.has(k))?
          mean((p,i)=>Math.max(0,body[i]-median(controls.get(keys[i])))):undefined;
        if(!valid(fixedUs)||tailUs!==undefined&&!valid(tailUs)) continue;
        const role=JSON.stringify([shape,d.tail]),service=mean(p=>p.serviceMs*1000);
        const next={role,service,fixedUs,tailUs,confirmed:old?.confirmed};
        if(old?.role===role&&compatible(old.service,service)) {
          const confirmed={fixedUs:Math.round((old.fixedUs+fixedUs)/2)};
          if(tailUs!==undefined&&old.tailUs!==undefined&&compatible(old.tailUs,tailUs))
            confirmed.tailUs=Math.round((old.tailUs+tailUs)/2);
          next.confirmed=confirmed;
        }
        recent.delete(k);
        recent.set(k,next);
        if(recent.size>4096) recent.delete(recent.keys().next().value);
      }
    }
  }
  const extras=(scope,binding,d,phase)=>{
    const value=recent.get(key(scope,binding,d,phase))?.confirmed;
    return value&&{...value};
  };
  return {...phaseHistory({observe}),extras};
}

// Keep the operator's per-layer curves, exact maps, local transfer and
// split deltas. Only dispatch and the final blocks are additive. Never
// add an observed full stage to a price that already includes experts.
function calibratedRoster(history,scope,sites,{expertPlan,head=true,single},normal) {
  if(!expertPlan.cards.every(c=>c.prefillUs&&c.fixedUs===undefined)) return;
  const roster=[];
  for(const {id,devices,binding=id,tail=true} of sites) for(const d of devices) {
    const site=id===single?'remote':id;
    const index=expertPlan.cards.findIndex(c=>c.site===site&&c.id===(d.deviceId??d.id));
    if(index<0) return;
    const observed=history.lookup(scope,binding,d);
    const known=normal?.cards.find(c=>c.site===site&&c.id===expertPlan.cards[index].id);
    const row={site,index,tail:head&&tail,kind:JSON.stringify(hardware(d.worker))};
    for(const [phase,vector,fixed] of [['gen','us','fixedUs'],['prompt','prefillUs','prefillFixedUs']]) {
      const point=observed[phase];
      // A solitary head measurement spreads the final work across all
      // layers. Subtracting the first price from the last would produce
      // a false zero once the configured layer curve replaces that rate.
      if(point?.bundled||point?.nativeOnly||point?.headOnly&&!row.tail) return;
      const measured=known?{fixedUs:known[fixed],tailUs:known[vector].at(-1)-known[vector][0]}:
        point??history.extras?.(scope,binding,d,phase);
      if(!measured||!valid(measured.fixedUs)) return;
      row[phase]={...measured,rate:median(expertPlan.cards[index][vector])};
    }
    roster.push(row);
  }
  if(roster.length!==expertPlan.cards.length) return;
  const cards=expertPlan.cards.slice();
  for(const row of roster) {
    const c=cards[row.index]={...cards[row.index]};
    for(const [phase,vector,fixed] of [['gen','us','fixedUs'],['prompt','prefillUs','prefillFixedUs']]) {
      const point=row[phase];
      c[fixed]=point.fixedUs;
      if(!row.tail) continue;
      let charge=point.tailUs;
      if(charge===undefined) {
        const sources=roster.filter(r=>r[phase].tailUs!==undefined);
        if(!sources.length) continue;
        const peers=sources.filter(r=>r.kind===row.kind&&r.site===row.site);
        charge=peers.length?median(peers.map(r=>r[phase].tailUs)):
          median(sources.map(r=>r[phase].tailUs*point.rate/r[phase].rate));
      }
      if(!valid(charge)||!validResidentUs(c[vector].at(-1)+charge)) return;
      c[vector]=c[vector].slice();
      c[vector][c[vector].length-1]+=charge;
    }
  }
  return {...expertPlan,cards};
}

export function automaticCosts(history,scope,sites,options={}) {
  const {expertPlan,partial=false,fixed=true}=options;
  if(expertPlan&&(!partial||!fixed)) return expertPlan;
  const normal=history.prices(scope,sites,{...options,allowExposed:partial,
    extras:(binding,d,phase)=>history.extras?.(scope,binding,d,phase)});
  const plan=expertPlan?calibratedRoster(history,scope,sites,options,normal):normal;
  if(!plan) return expertPlan;
  const output=partial&&fixed&&scope.model==='flash'?{...plan,splitCosts:1}:plan;
  // A local measurement can exceed the wire budget or the range for an
  // already expensive layer plus its split delta. Retain the valid input.
  if(!fitsResidentFrame(output)) return expertPlan;
  try { return validateExpertPlan(output,scope.model,scope.digest); }
  catch { return expertPlan; }
}
