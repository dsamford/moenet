// Coordinator-local, request-bound calibration. Nothing is read from
// reports on disk. Only public whole-layer microsecond vectors can go on
// the wire, through the normal version and frame checks.
import {fitsResidentFrame,validResidentUs,validateExpertPlan} from './resident-experts.mjs';

const median=xs=>{
  const a=[...xs].sort((a,b)=>a-b),mid=a.length>>1;
  return (a[mid]+a[a.length-1-mid])/2;
};
const micros=ms=>Math.round(1000*ms);
const widthKey=(phase,rows)=>phase+'/'+rows;
const peerKey=d=>JSON.stringify([d.site,d.backend,d.arch,d.path]);
const clean=d=>!d.splits.length&&!d.helperOwners.length;
const positive=x=>Number.isFinite(x)&&x>0;

// Estimate the cost of the final two blocks independently at each width.
// The strongest control is the same card without the tail. Otherwise use
// the median of comparable, unsplit workers at this site. A lone final
// card supplies no independent estimate of that fixed work.
export function phaseRates(sample,prior=()=>undefined) {
  const peers=new Map(),results=[];
  const observations=[];
  for(const d of sample.devices) {
    if(!clean(d)) continue;
    for(const phase of ['prefill','generation']) for(const point of d[phase]) {
      const {rows,serviceMs,batches}=point;
      if(!positive(serviceMs)||!validResidentUs(micros(serviceMs))) continue;
      const key=peerKey(d)+'/'+widthKey(phase,rows),rate=serviceMs/d.layers;
      observations.push({d,phase,rows,batches,serviceMs,rate,key});
      if(!d.tail&&!d.coordinator&&d.backend&&d.arch) {
        if(!peers.has(key)) peers.set(key,[]);
        peers.get(key).push(rate);
      }
    }
  }
  for(const {d,phase,rows,batches,serviceMs,rate,key} of observations) {
    const controls=peers.get(key);
    const control=d.tail&&(prior(d,phase,rows)??(controls?.length>=2?median(controls):undefined));
    const extra=positive(control)?Math.max(0,serviceMs-control*d.layers):0;
    const layerUs=micros((serviceMs-extra)/d.layers),tailUs=micros(extra);
    if(validResidentUs(layerUs)&&validResidentUs(layerUs+tailUs))
      results.push({index:d.index,phase,rows,batches,layerUs,tailUs,tail:d.tail,isolated:!d.tail||positive(control)});
  }
  return results;
}

function identity(scope,site,d) {
  const w=d.worker??{};
  return JSON.stringify([scope,site,d.deviceId??d.id,d.pci??w.pci,w.backend,w.arch,w.path,w.experts,w.driver,w.sha256]);
}

// Adaptive drafting has no single verification width. Estimate one
// request's mix from verified batches after fitting each width's tail.
// The proposed tokens that were rejected still consumed GPU service.
function variableRates(rates) {
  const byDevice=new Map();
  for(const r of rates) if(r.phase==='generation'&&r.isolated) {
    if(!byDevice.has(r.index)) byDevice.set(r.index,[]);
    byDevice.get(r.index).push(r);
  }
  const combined=[];
  for(const widths of byDevice.values()) {
    const batches=widths.reduce((n,v)=>n+v.batches,0);
    const mean=k=>Math.round(widths.reduce((n,v)=>n+v.batches*v[k],0)/batches);
    combined.push({...widths[0],rows:0,batches,layerUs:mean('layerUs'),tailUs:mean('tailUs')});
  }
  return combined;
}

// Two independent completed requests must agree before they influence a
// cold placement. Keep a rolling pair so a sustained change can replace a
// stale measurement. Short last batches don't count as full-width work.
export function phaseHistory() {
  const recent=new Map();
  function key(scope,site,d,phase,rows) {
    return identity(scope,site,d)+'/'+widthKey(phase,rows);
  }
  function record(scope,sites,sample) {
    const roster=sites.flatMap(({id,binding,devices},site)=>devices.map(d=>({id,binding,d,site})));
    if(!sample||roster.length!==sample.devices.length||sample.model!==scope.model||
       sample.profile!==scope.profile||sample.rows!==scope.rows||sample.modelSha256!==scope.digest) return;
    for(const [i,{d,site}] of roster.entries()) {
      const v=sample.devices[i],w=d.worker;
      if(v.index!==i||v.site!==site||v.id!==(d.deviceId??d.id)||!w||
         ['backend','arch','path'].some(k=>w[k]&&w[k]!==v[k])) return;
    }
    const lookup=(i,phase,rows)=>key(scope,roster[i].binding??roster[i].id,roster[i].d,phase,rows);
    const rates=phaseRates(sample,(d,phase,rows)=>recent.get(lookup(d.index,phase,rows))?.plain);
    if(scope.verifyRows===0) rates.push(...variableRates(rates));
    for(const row of rates) {
      if(row.batches<8||!row.isolated) continue;
      const k=lookup(row.index,row.phase,row.rows),old=recent.get(k),prev=old?.last;
      // Test the observed stage at the current cut. Subtracting two
      // medians makes the small residual noisier than the stage itself.
      const stage=v=>v.layerUs*sample.devices[row.index].layers+v.tailUs;
      const stable=prev&&prev.tail===row.tail&&
        Math.abs(stage(prev)-stage(row))<=0.10*Math.max(stage(prev),stage(row))&&
        Math.abs(prev.layerUs-row.layerUs)<=0.10*Math.max(prev.layerUs,row.layerUs);
      const next={last:row,plain:old?.plain,confirmed:old?.confirmed};
      if(stable) {
        const layerUs=Math.round((prev.layerUs+row.layerUs)/2);
        if(!row.tail) next.plain=layerUs/1000;
        next.confirmed={layerUs,tailUs:row.tail?Math.round((prev.tailUs+row.tailUs)/2):old?.confirmed?.tailUs};
      }
      recent.delete(k);
      recent.set(k,next);
      if(recent.size>4096) recent.delete(recent.keys().next().value);
    }
  }
  function prices(scope,sites,{single,head=true}={}) {
    const cards=[],n=scope.model==='nano'?28:36,roster=[];
    for(const {id:site,devices,tail=true,binding} of sites) for(const d of devices) {
      const at=(phase,rows)=>recent.get(key(scope,binding??site,d,phase,rows))?.confirmed;
      const gen=at('generation',scope.verifyRows),prompt=at('prefill',scope.rows);
      // Never mix uncorrected prompt rates into a calibrated generation
      // comparison. Keep the ordinary automatic plan on a partial roster.
      if(!gen||!prompt) return;
      roster.push({d,site,tail,gen,prompt});
    }
    // In full-return sessions the decoder ran the final blocks. Keep
    // ordinary pricing for head return until both widths have observed
    // those blocks on a worker. A measured zero is still evidence.
    if(head&&roster.some(c=>c.tail)&&['gen','prompt'].some(phase=>
      !roster.some(r=>r[phase].tailUs!==undefined))) return;
    // The cut can make another GPU the terminal stage. Don't reward
    // an unobserved terminal just because it didn't run the final blocks
    // in the calibration requests. Transfer only the fixed term, scaling
    // by relative speed if a different architecture has to host it.
    const carry=(card,phase)=>{
      const point=card[phase];
      if(!head||!card.tail) return 0;
      if(point.tailUs!==undefined) return point.tailUs;
      const sources=roster.filter(r=>r[phase].tailUs!==undefined);
      const peers=sources.filter(r=>r.site===card.site&&r.d.worker.backend===card.d.worker.backend&&
        r.d.worker.arch===card.d.worker.arch&&r.d.worker.path===card.d.worker.path);
      if(peers.length) return Math.round(median(peers.map(r=>r[phase].tailUs)));
      return sources.length?Math.round(point.layerUs*median(sources.map(r=>r[phase].tailUs/r[phase].layerUs))):0;
    };
    for(const card of roster) {
      const {site,d}=card;
      const vector=phase=>{
        const v=Array(n).fill(card[phase].layerUs);
        v[n-1]+=carry(card,phase);
        return v;
      };
      const us=vector('gen'),prefillUs=vector('prompt');
      if(!validResidentUs(us.at(-1))||!validResidentUs(prefillUs.at(-1))) return;
      cards.push({site:site===single?'remote':site,id:d.deviceId??d.id,us,prefillUs});
    }
    const plan={model:scope.model,modelSha256:scope.digest,cards,splits:[],links:[]};
    if(cards.length&&fitsResidentFrame(plan)) return validateExpertPlan(plan,scope.model,scope.digest);
  }
  return {record,prices};
}

export function logHelperPressure(plan,log) {
  const d=plan?.hipDiagnostics;
  if(d) log('HIP helper sharing limited. Best skipped single change could save '+
    d.bestSingleSavingUs+' µs per round before queue contention ('+d.blockedOwners+' blocked).');
}
