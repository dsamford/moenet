// Coordinator-local, request-bound calibration. Nothing is read from
// reports on disk. Only public whole-layer microsecond vectors can go on
// the wire, through the normal version and frame checks.
import {fitsResidentFrame,validResidentUs,validateExpertPlan} from './resident-experts.mjs';
import {maxJoinedRows} from './lanes.mjs';

const median=xs=>{
  const a=[...xs].sort((a,b)=>a-b),mid=a.length>>1;
  return (a[mid]+a[a.length-1-mid])/2;
};
const micros=ms=>Math.round(1000*ms);
const widthKey=(phase,rows)=>phase+'/'+rows;
const peerKey=(d,worker=d)=>JSON.stringify([d.site,d.backend,d.arch,d.path,
  worker.experts??d.experts,worker.sha256?.library??d.librarySha256]);
const clean=d=>!d.border&&!d.splits.length&&!d.helperOwners.length;
const positive=x=>Number.isFinite(x)&&x>0;

// Keep wire-frame observations and native execution summaries separate
// until a consumer needs physical launch timings. 'frames' in the native
// list is per launch, whereas a pricing point carries total frames served.
export function phasePoints(d,phase) {
  if(phase!=='prefill'||!d.executions?.length) return d[phase];
  return [...d.prefill,...d.executions.map(p=>({
    rows:p.computeRows,batches:p.executions,frames:p.executions*p.frames,
    serviceMs:p.runMs,dispatchMs:p.dispatchMs??null,
    // MOENET_GPU_BATCH includes checks and terminal blocks in runMs.
    // Never subtract decodeMs or include gathering or queue intervals.
    workerRun:!Object.hasOwn(p,'dispatchMs')
  }))];
}

// Estimate the cost of the final two blocks independently at each width.
// The strongest control is the same card without the tail. Otherwise use
// the median of comparable, unsplit workers at this site. Estimate the
// dispatch component from paired observations, even with only one cut.
export function phaseRates(sample,prior=()=>undefined,group=peerKey) {
  const peers=new Map(),results=[];
  const observations=[];
  for(const d of sample.devices) {
    if(!clean(d)) continue;
    for(const phase of ['prefill','generation']) for(const point of phasePoints(d,phase)) {
      const {rows,serviceMs,batches,dispatchMs}=point;
      if(!positive(serviceMs)||!validResidentUs(micros(serviceMs))) continue;
      const fixedUs=positive(dispatchMs)&&micros(dispatchMs)<micros(serviceMs)?micros(dispatchMs):0;
      const bodyUs=micros(serviceMs)-fixedUs;
      const key=group(d)+'/'+widthKey(phase,rows),rate=bodyUs/d.layers;
      observations.push({d,phase,rows,batches,fixedUs,bodyUs,key,frames:point.frames,
        nativeOnly:point.frames>point.batches&&dispatchMs==null&&!point.workerRun});
      if(!d.tail&&!d.coordinator&&d.backend&&d.arch) {
        if(!peers.has(key)) peers.set(key,[]);
        peers.get(key).push(rate);
      }
    }
  }
  for(const {d,phase,rows,batches,fixedUs,bodyUs,key,frames,nativeOnly} of observations) {
    const controls=peers.get(key);
    const control=d.tail&&(prior(d,phase,rows)??(controls?.length?median(controls)/1000:undefined));
    const tailUs=positive(control)?Math.max(0,Math.round(bodyUs-1000*control*d.layers)):0;
    const layerUs=Math.round((bodyUs-tailUs)/d.layers);
    if(validResidentUs(layerUs)&&validResidentUs(layerUs+tailUs))
      results.push({index:d.index,phase,rows,batches,layerUs,tailUs,fixedUs,bodyUs,
        layers:d.layers,tail:d.tail,isolated:!d.tail||positive(control),
        ...(frames&&{frames}),...(nativeOnly&&{nativeOnly:true})});
  }
  return results;
}

export function phaseIdentity(scope,site,d,phase) {
  const w=d.worker??{};
  // Prompt coalescing changes the cost of a wire frame, never a draft.
  const {joinRows,joinWaitUs,joinPolicy,...base}=scope;
  const policy=phase==='generation'||phase==='gen'?base:scope;
  return JSON.stringify([policy,site,d.deviceId??d.id,d.pci??w.pci,w.backend,w.arch,w.path,w.experts,w.driver,w.sha256]);
}

// Fit the tail at matched GPU widths first. A verified draft is one
// frame, even after rejection. A joined prompt invocation serves several
// frames, so amortize its whole service once across the frames served.
function variableRates(rates,phase) {
  const byDevice=new Map();
  for(const r of rates) if(r.phase===phase) {
    if(!byDevice.has(r.index)) byDevice.set(r.index,[]);
    byDevice.get(r.index).push(r);
  }
  const combined=[];
  for(const widths of byDevice.values()) {
    const batches=widths.reduce((n,v)=>n+v.batches,0);
    const frames=widths.reduce((n,v)=>n+(v.frames??v.batches),0);
    const mean=k=>Math.round(widths.reduce((n,v)=>n+v.batches*v[k],0)/frames);
    if(!validResidentUs(mean('layerUs'))) continue;
    combined.push({...widths[0],rows:0,batches,isolated:widths.every(w=>w.isolated),
      ...(phase==='prefill'&&{frames,gpuRows:widths.length===1?widths[0].rows:0}),
      ...(widths.some(w=>w.nativeOnly)&&{nativeOnly:true}),
      bodyUs:mean('bodyUs'),fixedUs:mean('fixedUs'),layerUs:mean('layerUs'),tailUs:mean('tailUs')});
  }
  return combined;
}

const close=(a,b)=>Math.abs(a-b)<=0.10*Math.max(a,b);
const sameCut=(a,b)=>a.layers===b.layers&&a.tail===b.tail&&a.gpuRows===b.gpuRows&&a.nativeOnly===b.nativeOnly;
const stable=(a,b)=>close(a.bodyUs+a.fixedUs,b.bodyUs+b.fixedUs)&&close(a.layerUs,b.layerUs);

// Differences between cuts with the same terminal role cancel the
// worker's fixed work and the final blocks. Never fit across roles.
function marginal(points) {
  const slopes=[];
  // A one-layer change, or a small relative change on a large stage,
  // amplifies normal timing noise into a large apparent fixed cost.
  for(const a of points) for(const b of points) if(a.tail===b.tail&&a.layers-b.layers>=2&&a.layers>=1.5*b.layers)
    slopes.push((a.bodyUs-b.bodyUs)/(a.layers-b.layers));
  if(!slopes.length) return;
  const layerUs=Math.round(median(slopes));
  // Small differences between noisy clocks can produce an implausible
  // slope or a negative intercept. Keep the latest single-cut estimate
  // if the fit would reclassify most of the work as fixed overhead.
  if(!validResidentUs(layerUs)||points.some(p=>layerUs<p.layerUs/2)) return;
  const intercept=tail=>{
    const residuals=points.filter(p=>p.tail===tail).map(p=>p.bodyUs-layerUs*p.layers);
    if(residuals.length) return Math.round(median(residuals));
  };
  const plain=intercept(false),terminal=intercept(true);
  if(plain<0||terminal<(plain??0)||points.some(p=>
    !close(p.bodyUs,layerUs*p.layers+(p.tail?terminal:plain)))) return;
  return {layerUs,plain,terminal};
}

function confirm(old,row,prev,peerFixed) {
  const avg=k=>Math.round((prev[k]+row[k])/2);
  const point={...row,bodyUs:avg('bodyUs'),layerUs:avg('layerUs'),fixedUs:avg('fixedUs'),tailUs:avg('tailUs')};
  const prior=old.points??[];
  const changed=prior.some(p=>sameCut(p,point)&&!stable(p,point));
  // Different mixes of draft or prefill widths cannot establish a slope.
  const keep=changed||(!point.rows&&!point.gpuRows)?[]:prior.filter(p=>
    p.gpuRows===point.gpuRows&&p.nativeOnly===point.nativeOnly&&!sameCut(p,point)).slice(-5);
  const points=[...keep,point],fit=marginal(points);
  let {layerUs,fixedUs}=point;
  let tailUs=point.tail?point.tailUs:old.confirmed?.gpuRows===point.gpuRows?old.confirmed?.tailUs:undefined;
  if(!point.tail&&(!old.confirmed||old.confirmed.bundled||old.confirmed.headOnly)) {
    // A previous solitary head stage was never a measurement of zero
    // tail work. Match the plain cut or wait for a separable fit.
    const match=keep.find(p=>p.tail&&p.layers===point.layers);
    tailUs=match?Math.max(0,match.bodyUs-point.bodyUs):undefined;
  }
  const headOnly=!point.isolated&&fit?.terminal!==undefined&&fit.plain===undefined;
  if(fit) {
    layerUs=fit.layerUs;
    // Two supported terminal cuts distinguish the marginal rate from
    // the combined final-block intercept, even on a unique architecture.
    // Carry that intercept once at the last layer. Only the directly
    // observed dispatch is known to apply outside this role.
    const base=headOnly?0:fit.plain??Math.min(peerFixed??fit.terminal,fit.terminal);
    fixedUs+=base;
    if(fit.terminal!==undefined) tailUs=fit.terminal-base;
  }
  return {points,confirmed:{layerUs,fixedUs,tailUs,layers:point.layers,
    ...(point.gpuRows!==undefined&&{gpuRows:point.gpuRows}),...(point.nativeOnly&&{nativeOnly:true}),
    bodyFixedUs:fixedUs-point.fixedUs,bundled:!point.isolated&&!fit,...(headOnly&&{headOnly:true})}};
}

// The startup benchmark is per layer at the serving prompt width. Convert
// it separately for each phase using observed service on this site only.
// An estimate never becomes training evidence for another GPU.
function estimateStandby(scope,card,measured) {
  const local=measured.filter(r=>r.site===card.site&&!r.gen.bundled&&!r.prompt.bundled);
  const worker=card.d.worker;
  if(!local.length||!worker?.backend||!worker.arch) return;
  const comparable=local.filter(r=>peerKey(r.d.worker)===peerKey(worker)&&r.d.worker.driver===worker.driver);
  const valid=ms=>ms===undefined||positive(ms)&&validResidentUs(micros(ms));
  const ms=card.d.layerMs,pairs=local.filter(r=>r.d.layerMs!==undefined);
  if(!valid(ms)||!pairs.every(r=>valid(r.d.layerMs))) return;
  const scale=ms!==undefined&&pairs.length>0;
  const provisional=!scale&&!comparable.length;
  if(provisional&&(scope.model!=='flash'||card.exposed)) return;
  const controls=comparable.length?comparable:pairs;
  for(const phase of ['gen','prompt']) {
    // Flash does not run a synthetic benchmark at admission. An unseen
    // architecture gets the largest observed charges at this site until
    // selected. Neither these charges nor its identity enter the history.
    if(provisional) {
      card[phase]={layerUs:Math.max(...local.map(r=>r[phase].layerUs)),
        fixedUs:Math.max(...local.map(r=>r[phase].fixedUs))};
      continue;
    }
    const layerUs=scale?Math.round(ms*median(pairs.map(r=>r[phase].layerUs/r.d.layerMs))):
      Math.ceil(comparable.reduce((sum,r)=>sum+r[phase].layerUs,0)/comparable.length);
    if(!validResidentUs(layerUs)) return;
    card[phase]={layerUs,fixedUs:Math.round(median(controls.map(r=>r[phase].fixedUs)))};
  }
  return true;
}

// Two independent completed requests must agree before they influence a
// cold placement. Keep a rolling pair so a sustained change can replace a
// stale measurement. Short last batches don't count as full-width work.
export function phaseHistory({observe}={}) {
  const recent=new Map(),observed=new Map();
  const slot=(scope,site,d)=>JSON.stringify([scope,site,d.deviceId??d.id]);
  function key(scope,site,d,phase,rows) {
    return phaseIdentity(scope,site,d,phase)+'/'+widthKey(phase,rows);
  }
  // Give split pricing a detached view of confirmed measurements only.
  function lookup(scope,siteBinding,d) {
    const at=(phase,rows)=>{
      const point=recent.get(key(scope,siteBinding,d,phase,rows))?.confirmed;
      return point&&{...point};
    };
    return {gen:at('generation',scope.verifyRows),prompt:at('prefill',scope.joinRows?0:scope.rows)};
  }
  // A split can leave the owner or helper processing single frames while
  // a comparable clean card joins them. Replay only that clean card's
  // confirmed physical widths, weighted by the exposed card's own launches.
  // Never transfer the measured throughput of a different mix unchanged.
  function atWidths(scope,card,widths) {
    const points=widths.map(({rows})=>recent.get(key(scope,card.binding,card.d,'prefill',rows))?.confirmed);
    if(!points.length||points.some(p=>!p||p.bundled)) return;
    const frames=widths.reduce((n,w)=>n+w.frames,0);
    const mean=k=>Math.round(widths.reduce((n,w,i)=>n+w.batches*points[i][k],0)/frames);
    const layerUs=mean('layerUs');
    if(!validResidentUs(layerUs)) return;
    return {layerUs,fixedUs:mean('fixedUs'),gpuRows:widths.length===1?widths[0].rows:0,
      ...(points.every(p=>p.tailUs!==undefined)&&{tailUs:mean('tailUs')}),
      ...(points.some(p=>p.headOnly)&&{headOnly:true})};
  }
  function record(scope,sites,sample) {
    const roster=sites.flatMap(({id,binding,devices},site)=>devices.map(d=>({id,binding,d,site})));
    if(!sample||roster.length!==sample.devices.length||sample.model!==scope.model||
       sample.profile!==scope.profile||sample.rows!==scope.rows||sample.modelSha256!==scope.digest) return;
    if(scope.joinRows!==undefined&&(!Number.isSafeInteger(scope.joinRows)||scope.joinRows<=scope.rows||
       scope.joinRows>maxJoinedRows||!Number.isSafeInteger(scope.joinWaitUs??0)||(scope.joinWaitUs??0)<0||
       scope.joinPolicy!==undefined&&typeof scope.joinPolicy!=='string')) return;
    for(const [i,{d,site}] of roster.entries()) {
      const v=sample.devices[i],w=d.worker;
      if(v.index!==i||v.site!==site||v.id!==(d.deviceId??d.id)||!w||
         ['backend','arch','path'].some(k=>w[k]&&w[k]!==v[k])||
         (v.experts&&w.experts&&v.experts!==w.experts)||
         (v.librarySha256&&w.sha256?.library&&v.librarySha256!==w.sha256.library)) return;
      // Validate the binding of every participant. Border stages cannot
      // join frames, so their execution markers supply no cost evidence.
      if(v.border) continue;
      if(v.prefill.some(p=>p.rows!==scope.rows||p.frames!==undefined)) return;
      const widths=new Set();
      for(const p of v.executions??[]) {
        if(!scope.joinRows||p.phase!=='prefill'||p.rows!==scope.rows||widths.has(p.computeRows)||
           !Number.isSafeInteger(p.computeRows)||p.computeRows<=scope.rows||p.computeRows>scope.joinRows||
           !Number.isSafeInteger(p.executions)||p.executions<1||p.frames!==Math.ceil(p.computeRows/scope.rows)||
           !positive(p.runMs)||!validResidentUs(micros(p.runMs))) return;
        widths.add(p.computeRows);
      }
    }
    // Split-specific measurements use the same validated device binding.
    observe?.(scope,sites,sample);
    // A selected card with noisy, short or split-contaminated evidence
    // is not an idle spare. A replacement needs fresh samples as well.
    for(const [i,{id,binding,d}] of roster.entries()) {
      const k=slot(scope,binding??id,d);
      if(sample.devices[i].border) {
        // A forced singleton on this route must not reweight earlier
        // clean launches. Nor is a new endpoint an unmeasured spare
        // that could inherit a neighbouring card's joined throughput.
        if(!observed.has(k)) observed.set(k,{eligible:false});
        if(observed.size>4096) observed.delete(observed.keys().next().value);
        continue;
      }
      // Retain only the identity of a consistently split-exposed slot,
      // never any of its timings as a whole-layer estimate.
      const exposed=clean(sample.devices[i])?false:phaseIdentity(scope,binding??id,d);
      const eligible=!observed.has(k)||observed.get(k).eligible===exposed;
      // Counts only, no timings or expert identities from a split. A
      // missing or short mix cannot qualify for an unobserved estimate.
      const points=scope.joinRows&&exposed&&phasePoints(sample.devices[i],'prefill');
      const widths=points&&(points.reduce((s,p)=>s+p.batches,0)<8?[]:
        points.map(p=>({rows:p.rows,batches:p.batches,frames:p.frames??p.batches})));
      observed.delete(k);
      observed.set(k,{eligible:eligible&&exposed,widths});
      if(observed.size>4096) observed.delete(observed.keys().next().value);
    }
    const rowKey=(i,phase,rows)=>key(scope,roster[i].binding??roster[i].id,roster[i].d,phase,rows);
    const group=d=>peerKey(d,roster[d.index].d.worker);
    const rates=phaseRates(sample,(d,phase,rows)=>{
      const own=recent.get(rowKey(d.index,phase,rows))?.plain;
      if(own) return (own.layerUs+own.bodyFixedUs/d.layers)/1000;
    },group);
    if(scope.verifyRows===0) rates.push(...variableRates(rates,'generation'));
    if(scope.joinRows) rates.push(...variableRates(rates,'prefill'));
    // Plain cards precede the terminal card. Use only matching, confirmed
    // controls from this request to separate a fitted terminal intercept.
    const bases=new Map();
    for(const row of rates) {
      if(row.batches<8) continue;
      const k=rowKey(row.index,row.phase,row.rows),old=recent.get(k),prev=old?.last;
      const next={...old,last:row};
      if(prev&&sameCut(prev,row)&&prev.isolated===row.isolated&&stable(prev,row)) {
        const device=sample.devices[row.index],control=group(device)+'/'+widthKey(row.phase,row.rows)+'/'+row.gpuRows;
        const peers=bases.get(control);
        Object.assign(next,confirm(old,row,prev,peers?.length?Math.round(median(peers)):undefined));
        // Remember this cut for a future fit, without letting a solitary
        // observation on a mixed roster price a movable terminal stage.
        if(next.confirmed.bundled&&roster.length!==2) delete next.confirmed;
        if(!row.tail) {
          next.plain=next.confirmed;
          if(!device.coordinator&&device.arch&&device.backend) {
            if(!peers) bases.set(control,[]);
            bases.get(control).push(next.confirmed.bodyFixedUs);
          }
        }
      }
      recent.delete(k);
      recent.set(k,next);
      if(recent.size>4096) recent.delete(recent.keys().next().value);
    }
  }
  function prices(scope,sites,{single,head=true,fixed=true,partial=false,allowExposed=false,extras}={}) {
    const cards=[],n=scope.model==='nano'?28:36,roster=[],measured=[],standby=[];
    for(const {id:site,devices,tail=true,binding} of sites) for(const d of devices) {
      const card={d,site,tail,binding:binding??site,...lookup(scope,binding??site,d)};
      const seen=observed.get(slot(scope,card.binding,d));
      if(seen?.widths&&card.prompt) card.prompt=atWidths(scope,card,seen.widths);
      if(card.gen&&card.prompt) measured.push(card);
      else {
        // Legacy workers need a measured layer count to amortize dispatch.
        if(partial!==true||!fixed||card.gen||card.prompt) return;
        if(seen!==undefined) {
          if(allowExposed!==true||seen.eligible!==phaseIdentity(scope,card.binding,d)) return;
          card.exposed=true;
          card.widths=seen.widths;
        }
        standby.push(card);
      }
      roster.push(card);
    }
    for(const card of standby) {
      const controls=card.widths?measured.filter(r=>r.site===card.site)
        .map(r=>({...r,prompt:atWidths(scope,r,card.widths)})).filter(r=>r.prompt):measured;
      if(!estimateStandby(scope,card,controls)) return;
      if(card.widths) card.prompt.gpuRows=card.widths.length===1?card.widths[0].rows:0;
      if(card.exposed&&extras) for(const phase of ['gen','prompt']) {
        const extra=extras(card.binding,card.d,phase);
        for(const key of ['tailUs','fixedUs']) {
          const us=extra?.[key];
          if(us===undefined) continue;
          if(us!==0&&!validResidentUs(us)) return;
          card[phase][key]=us;
        }
      }
    }
    // A single terminal cut is only replayable in the two-GPU head
    // role. A well-supported terminal fit generalizes to larger head
    // routes, but needs a plain control before pricing full return.
    if(roster.some((r,i)=>[r.gen,r.prompt].some(p=>p.bundled?
      !head||!r.tail||i!==1||roster.length!==2:p.headOnly&&(!head||!r.tail)))) return;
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
      const sources=roster.filter(r=>!r[phase].bundled&&r[phase].tailUs!==undefined);
      const group=peerKey(card.d.worker);
      const peers=sources.filter(r=>r.site===card.site&&peerKey(r.d.worker)===group&&
        point.gpuRows!==0&&point.gpuRows===r[phase].gpuRows);
      if(peers.length) return Math.round(median(peers.map(r=>r[phase].tailUs)));
      return sources.length?Math.round(point.layerUs*median(sources.map(r=>r[phase].tailUs/r[phase].layerUs))):0;
    };
    for(const card of roster) {
      const {site,d}=card;
      const vector=phase=>{
        const {layerUs,fixedUs,layers}=card[phase];
        // Older Flash workers replay the previous per-layer format,
        // anchored at the most recently confirmed layer count.
        const v=Array(n).fill(layerUs+(fixed?0:Math.round(fixedUs/layers)));
        v[n-1]+=carry(card,phase);
        return v;
      };
      const us=vector('gen'),prefillUs=vector('prompt');
      if(!validResidentUs(us.at(-1))||!validResidentUs(prefillUs.at(-1))) return;
      cards.push({site:site===single?'remote':site,id:d.deviceId??d.id,us,prefillUs,
        ...(fixed&&{fixedUs:card.gen.fixedUs,prefillFixedUs:card.prompt.fixedUs})});
    }
    const plan={model:scope.model,modelSha256:scope.digest,cards,splits:[],links:[]};
    if(cards.length&&fitsResidentFrame(plan)) return validateExpertPlan(plan,scope.model,scope.digest);
  }
  return {record,prices,lookup};
}

export function logHelperPressure(plan,log) {
  const d=plan?.hipDiagnostics;
  if(d) log('HIP helper sharing limited. Best skipped single change could save '+
    d.bestSingleSavingUs+' µs per round before queue contention ('+d.blockedOwners+' blocked).');
}
