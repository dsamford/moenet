// Private, coordinator-side input to resident placement. A worker snapshot
// contains all selected jobs, including those executed on a helper and later
// rejected drafts. Keep counts per native block, phase and actual batch width.
import {routed} from '../runtime/wan/network.mjs';
import {flashId,flashRouted} from '../runtime/wan/flash-model.mjs';
import {inspectDemand} from './expert-inspect.mjs';

const digest=x=>typeof x==='string'&&/^[0-9a-f]{64}$/.test(x);
const run=x=>typeof x==='string'&&/^[0-9a-f]{32}$/i.test(x);
function check(valid) {
  if(!valid) throw Error('Invalid resident expert profile or model identity');
}

// Accumulate integer counts, then divide once. Never average averages or
// substitute a bound for an observed dispatch probability.
function add(bucket,b,cuts) {
  bucket.count+=b.count;
  bucket.jobs+=b.selections;
  bucket.distinct+=b.distinctExpertSum;
  check(Number.isSafeInteger(bucket.jobs));
  if(!bucket.cuts) return;
  if(cuts[0].source!=='histograms') {
    bucket.cuts=null;
    return;
  }
  for(const [i,c] of cuts.entries()) {
    const split=bucket.cuts[i];
    split.jobs+=c.jobs;
    split.distinct+=c.distinctHelperTouches;
    split.touch+=c.batches.lo;
    split.rows+=c.rows.lo;
  }
}

export function residentDemand(model,modelSha256,profiles) {
  check((model==='nano'||model==='flash')&&digest(modelSha256)&&Array.isArray(profiles));
  const native=model==='nano'?routed:flashRouted;
  const name=model==='nano'?'mistral-5-nano-mxfp4':flashId;
  const seen=new Set(),groups=new Map();
  for(const p of profiles) {
    check(p?.model===name&&p.modelSha256===modelSha256&&run(p.runId)&&
      (p.run==null||p.run===p.runId)&&(p.modelDigest==null||p.modelDigest===p.modelSha256));
    if(p.complete!==true||p.droppedBatches!==0)
      throw Error('Resident placement requires a complete profile with no dropped batches');
    const id=p.runId.toLowerCase();
    if(seen.has(id)) throw Error('Supply just one cumulative snapshot per native worker run');
    seen.add(id);
    // The same reader as expert-inspect validates all 512 counters, their
    // histograms and the measured helper split before estimating any cuts.
    for(const {block,phase,cuts} of inspectDemand(p).blocks) {
      check(native.includes(block));
      if(phase==='warmup') continue;
      if(!groups.has(block)) groups.set(block,new Map());
      const byWidth=groups.get(block);
      for(const b of p.blocks.filter(b=>b.block===block&&b.phase===phase)) {
        const key=phase+'/'+b.rows;
        if(!byWidth.has(key)) byWidth.set(key,{phase,rows:b.rows,count:0,distinct:0,jobs:0,
          cuts:cuts.map(()=>({jobs:0,distinct:0,touch:0,rows:0}))});
        add(byWidth.get(key),b,cuts.map(c=>c.byWidth.find(w=>w.width===b.rows)));
      }
    }
  }
  const result=new Map();
  for(const block of native) {
    if(!groups.has(block)) continue;
    const entries=[...groups.get(block).values()];
    for(const b of entries) {
      b.jobs/=b.count;
      b.distinct/=b.count;
      for(const c of b.cuts??[]) {
        c.jobs/=b.count;
        c.distinct/=b.count;
        c.touch/=b.count;
        c.rows/=b.count;
      }
    }
    result.set(block,entries.sort((a,b)=>a.phase===b.phase?a.rows-b.rows:a.phase<b.phase?-1:1));
  }
  return result;
}
