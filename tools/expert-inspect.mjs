// Counterfactual analysis of a private segment profile. No network, placement
// changes, kernels or access to weights. Jobs include rejected proposals.
import {isDeepStrictEqual,parseArgs} from 'node:util';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import nano from './nano-profile.json' with {type:'json'};
import {flashGeometry as flash} from '../runtime/wan/flash-model.mjs';
import {IncompleteProfile,requireCompleteProfile,summarizeProfile} from './expert-profile.mjs';
import {inspectPairs} from './expert-pairs.mjs';
import {ComparisonError,compareDemand,smallSampleLimit} from './expert-stability.mjs';

const sum=xs=>xs.reduce((a,b)=>a+b,0);
const integer=n=>Number.isSafeInteger(n)&&n>=0;
function check(condition) {if(!condition) throw Error('Invalid expert snapshot or estimation settings');}
const range=(lo,hi)=>{check(integer(lo)&&integer(hi)&&lo<=hi);return {lo,hi};};
const known=n=>range(n,n);

// Maxima are sufficient statistics for a high-ID suffix. Batch minima
// distinguish a mixed batch from one using only the helper.
function validateHistograms(b) {
  const {rowMaxCounts:r,batchMaxCounts:m,batchMinCounts:l,batchPresence:p,
    activationCounts:a,count,rows}=b;
  if([r,m,l,p].every(x=>x===undefined)) return false;
  for(const h of [r,m,l,p]) check(Array.isArray(h)&&h.length===512&&h.every(integer));
  check(sum(r)===rows*count&&sum(m)===count&&sum(l)===count&&sum(p)===b.distinctExpertSum);
  let jobs=0,hitRows=0,batches=0,only=0,distinct=0;
  for(let i=511;i>=0;i--){
    check(p[i]<=count&&p[i]<=a[i]&&p[i]*rows>=a[i]&&m[i]<=p[i]&&l[i]<=p[i]&&r[i]<=a[i]);
    check((i>=9||!r[i])&&(i<=502||!l[i]));
    jobs+=a[i];hitRows+=r[i];batches+=m[i];only+=l[i];distinct+=p[i];
    check(only<=batches&&batches<=hitRows&&hitRows<=batches*rows&&hitRows<=jobs&&
      jobs<=hitRows*Math.min(10,512-i)&&a[i]<=hitRows&&p[i]<=batches&&batches<=distinct&&
      only*rows<=hitRows&&only*rows*10<=jobs&&count-only<=b.selections-jobs);
  }
  return true;
}

function exposure(b,first,measured,histograms) {
  const suffix=v=>sum(v.slice(first)),jobs=suffix(b.activationCounts),n=b.rows*b.count;
  // Without maxima every row can contribute at most min(k, suffixSize)
  // products and at most one product per individual expert ID.
  const lower=Math.max(...b.activationCounts.slice(first),Math.ceil(jobs/Math.min(10,512-first)));
  const upper=Math.min(jobs,n);
  if(histograms){
    const rows=suffix(b.rowMaxCounts),batches=suffix(b.batchMaxCounts),only=suffix(b.batchMinCounts);
    if(measured) check(rows===b.helperRows&&batches===b.helperBatches&&jobs===b.helperSelections);
    return {source:'histograms',jobs,rows:known(rows),batches:known(batches),mixedBatches:known(batches-only)};
  }
  if(measured) {
    check(b.helperRows>=lower&&b.helperRows<=upper);
    return {source:'recorded split',jobs,rows:known(b.helperRows),batches:known(b.helperBatches),mixedBatches:null};
  }
  return {source:'bounds',jobs,rows:range(lower,upper),
    batches:range(Math.ceil(lower/b.rows),Math.min(b.count,upper)),mixedBatches:null};
}

// Min/max IDs have no meaning after reordering. Bound the union of
// selected rows and batches from individual counts and batch presence.
// Each row has ten distinct IDs. Each touched batch contains at least
// one touched row and at most b.rows of them.
function groupBounds(b,ids) {
  const counts=ids.map(id=>b.activationCounts[id]),jobs=sum(counts);
  let minRows=Math.max(...counts,Math.ceil(jobs/Math.min(10,ids.length)));
  const maxRows=Math.min(jobs,b.count*b.rows);
  let lo=Math.ceil(minRows/b.rows),hi=Math.min(b.count,maxRows),touches=null;
  if(b.batchPresence) {
    const hits=ids.map(id=>b.batchPresence[id]);
    touches=sum(hits);
    lo=Math.max(lo,...hits,Math.ceil(touches/Math.min(ids.length,10*b.rows)));
    hi=Math.min(hi,touches);
    minRows=Math.max(minRows,lo);
  }
  return {jobs,rows:range(minRows,Math.min(maxRows,hi*b.rows)),batches:range(lo,hi),
    distinctHelperTouches:touches};
}

function rankedExposure(b,ranking,first) {
  const helper=groupBounds(b,ranking.slice(first)),owner=groupBounds(b,ranking.slice(0,first));
  // The union of the two sets of dispatched batches is every batch.
  const mixedBatches=range(Math.max(0,helper.batches.lo+owner.batches.lo-b.count),
    helper.batches.hi+owner.batches.hi-b.count);
  return {source:'bounds',...helper,mixedBatches};
}

function profileWindow(profile,block,phase) {
  const widths=profile.blocks.filter(b=>b.block===block&&b.phase===phase);
  if(!widths.length) return null;
  const histograms=widths.map(validateHistograms);
  return {widths,histograms,selections:sum(widths.map(b=>b.selections)),batches:sum(widths.map(b=>b.count)),
    firstExpert:profile.helper?.block===block?profile.helper.firstExpert:null};
}

function estimate(w,first,isFlash,copyGbps,ranking) {
  const geometry=isFlash?flash:nano;
  const byWidth=w.widths.map((b,i)=>{
    const e=ranking?rankedExposure(b,ranking,first):exposure(b,first,w.firstExpert===first,w.histograms[i]);
    return {width:b.rows,count:b.count,...e,
      distinctHelperTouches:ranking?e.distinctHelperTouches:w.histograms[i]?sum(b.batchPresence.slice(first)):null,
      hipStaging:staging(geometry,b.rows*b.count,e.jobs,copyGbps)};
  });
  const bounds=key=>range(sum(byWidth.map(e=>e[key].lo)),sum(byWidth.map(e=>e[key].hi)));
  const jobs=sum(byWidth.map(e=>e.jobs)),batches=bounds('batches'),rows=bounds('rows');
  // Counterfactual helper input only. One FP32 latent per affected row,
  // one expert ID and one row index per job. Returns stay in routing order.
  const indexedBytes=n=>n*geometry.latent*4+jobs*8;
  return {jobs,jobFraction:jobs/w.selections,rows,batches,
    batchFraction:{lo:batches.lo/w.batches,hi:batches.hi/w.batches},
    helperInput:{expandedBytes:sum(byWidth.map(e=>e.hipStaging.helperH2D)),
      indexedBytes:range(indexedBytes(rows.lo),indexedBytes(rows.hi))},
    mixedBatches:byWidth.every(e=>e.mixedBatches)?bounds('mixedBatches'):null,
    distinctHelperTouches:byWidth.every(e=>e.distinctHelperTouches!==null)?sum(byWidth.map(e=>e.distinctHelperTouches)):null,
    byWidth};
}

function scoreRanking(w,first,isFlash,copyGbps,ranking,byId) {
  // Order within a partition makes no difference. Preserve exact dispatch
  // counts when the ranking gives the same membership as an ID cut.
  if(ranking.slice(first).every(id=>id>=first)) return byId;
  return estimate(w,first,isFlash,copyGbps,ranking);
}

// Current HIP split_routed() reads ALL latents and IDs, expands by
// job, gathers both sides' products and writes the whole merged matrix.
// These are host/device payloads, excluding observer copies and control.
function staging(geometry,rows,jobs,copyGbps){
  const bytes=4*geometry.latent,total=rows*geometry.topK,owner=total-jobs;
  const ownerD2H=rows*bytes+4*total+owner*bytes,ownerH2D=owner*(bytes+4)+total*bytes;
  const helperD2H=jobs*bytes,helperH2D=jobs*(bytes+4);
  const totalBytes=ownerD2H+ownerH2D+helperD2H+helperH2D;
  return {ownerD2H,ownerH2D,helperD2H,helperH2D,totalBytes,
    serializedMs:copyGbps===undefined?null:totalBytes*8/(copyGbps*1e6)};
}

export function inspectDemand(p,{move,top=5,copyGbps,holdout,keep=32}={}) {
  requireCompleteProfile(p);
  const summary=summarizeProfile(p,64),isFlash=summary.model==='mistral-5-flash-mxfp4';
  check(isFlash||summary.model==='mistral-5-nano-mxfp4');
  check(integer(top)&&top>=1&&top<=64&&integer(keep)&&keep>=1&&keep<=512);
  check(copyGbps===undefined||Number.isFinite(copyGbps)&&copyGbps>=0.001&&copyGbps<=1e6);
  check(move===undefined||integer(move)&&move>0&&move<512&&move%32===0);
  const sizes=move?[move]:Array.from({length:15},(_,i)=>32*(i+1));
  const stability=holdout===undefined?null:compareDemand(p,holdout,keep);
  const matrix=isFlash?flash.latent*flash.expertWidth:nano.latent*nano.expertHidden;
  const weightBytes=2*matrix*17/32,opsPerJob=4*matrix;
  const blocks=summary.blocks.map(group=>{
    const {block,phase,observedRows,selections}=group;
    const train=profileWindow(p,block,phase),{widths}=train;
    const test=holdout&&profileWindow(holdout,block,phase);
    const counts=Array.from({length:512},(_,id)=>sum(widths.map(b=>b.activationCounts[id])));
    // Freeze both rankings across widths before scoring on B. One
    // measures work, the other counts repeated uses in a batch just once.
    const ranking=counts.map((_,id)=>id).sort((a,b)=>counts[b]-counts[a]||a-b);
    const ranked=ranking.map(id=>counts[id]);
    const presence=train.histograms.every(Boolean)?
      counts.map((_,id)=>sum(widths.map(b=>b.batchPresence[id]))):null;
    const byBatch=presence&&[...ranking].sort((a,b)=>presence[b]-presence[a]||counts[b]-counts[a]||a-b);
    const entropyBits=-sum(counts.filter(Boolean).map(n=>(n/selections)*Math.log2(n/selections)));
    const cuts=sizes.map(experts=>{
      const first=512-experts;
      const original=estimate(train,first,isFlash,copyGbps);
      const byId=test&&estimate(test,first,isFlash,copyGbps);
      const minimumJobsIfReordered=sum(ranked.slice(first));
      return {first,experts,movedWeightBytes:experts*weightBytes,...original,helperOps:opsPerJob*original.jobs,
        minimumJobsIfReordered,minimumJobFraction:minimumJobsIfReordered/selections,
        holdout:test?{selections:test.selections,batches:test.batches,tieAtCut:ranked[first-1]===ranked[first],
          batchTieAtCut:byBatch?presence[byBatch[first-1]]===presence[byBatch[first]]:null,
          unobservedInTraining:ranked.slice(first).filter(x=>!x).length,
          byId,byPopularity:scoreRanking(test,first,isFlash,copyGbps,ranking,byId),
          byBatchPresence:byBatch?scoreRanking(test,first,isFlash,copyGbps,byBatch,byId):null}:null};
    });
    return {block,phase,observedRows,selections,batches:sum(widths.map(b=>b.count)),
      smallSample:group.meanSelections<smallSampleLimit,entropyBits,effectiveExperts:2**entropyBits,
      topShare:sum(ranked.slice(0,keep))/selections,
      uniqueWeightBytesAcrossBatches:sum(widths.map(b=>b.distinctExpertSum))*weightBytes,
      pairs:inspectPairs(p,group,top),cuts};
  });
  check(blocks.length>0);
  return {model:summary.model,backend:summary.backend,device:summary.device,keep,weightBytes,opsPerJob,
    complete:summary.complete,droppedBatches:summary.droppedBatches,
    split:isFlash?'same-host Flash HIP cost model':'same-host Nano HIP cost model',copyGbps:copyGbps??null,
    blocks,stability};
}

const show=r=>r.lo===r.hi?String(r.lo):r.lo+'..'+r.hi;
const percent=f=>(100*f).toFixed(2)+'%';
function demandLine(e,selections,batches) {
  const {lo,hi}=e.batchFraction;
  return 'jobs '+e.jobs+'/'+selections+' ('+percent(e.jobFraction)+')  helper batches '+show(e.batches)+'/'+batches+
    ' ('+(lo===hi?percent(lo):percent(lo)+'..'+percent(hi))+')'+
    (e.helperInput?'  helper input '+e.helperInput.expandedBytes+' B, if indexed '+show(e.helperInput.indexedBytes)+' B':'');
}
export function renderDemand(s) {
  const text=[s.model+'  '+s.backend+' '+s.device+'  '+s.split,
    'Profile complete '+(s.complete??'unknown')+'  dropped batches '+(s.droppedBatches??'unknown'),
    'Recorded rows include speculative work. Counts describe this workload. No placement changes.'];
  for(const b of s.blocks) {
    text.push('Block '+b.block+'  '+b.phase+'  '+b.observedRows+' rows  '+b.batches+' batches  effective experts '+
      b.effectiveExperts.toFixed(1)+'  top '+s.keep+' share '+(100*b.topShare).toFixed(1)+'%'+(b.smallSample?'  small sample':''));
    if(!b.pairs) text.push('  Same-row pairs unavailable');
    else {
      const c=b.pairs.coverage;
      text.push('  Exported pair events '+c.exportedEvents+'/'+c.pairs+'  across devices '+c.crossDeviceEvents);
      for(const e of b.pairs.pairs) text.push('  Pair '+e.experts.join('+')+'  observed '+e.observed+
        '  expected '+e.expected.toFixed(2)+'  lift '+e.lift.toFixed(2)+'  Jaccard '+e.jaccard.toFixed(3));
    }
    for(const cut of b.cuts){
      const io=cut.byWidth.map(w=>w.hipStaging);
      text.push('  Move last '+cut.experts+'  weights '+(cut.movedWeightBytes/2**20).toFixed(1)+' MiB  '+
        demandLine(cut,b.selections,b.batches)+'  rows '+show(cut.rows)+
        '  minimum jobs in hindsight '+cut.minimumJobsIfReordered+' ('+percent(cut.minimumJobFraction)+')'+
        (io[0]?'  host staging '+sum(io.map(e=>e.totalBytes))+' B'+
          (s.copyGbps?'  serialized '+sum(io.map(e=>e.serializedMs)).toFixed(3)+' ms':''):''));
      if(cut.holdout) {
        const {byId,byPopularity,byBatchPresence,batches,selections,tieAtCut,batchTieAtCut,unobservedInTraining}=cut.holdout;
        text.push('    Holdout by ID          '+demandLine(byId,selections,batches),
          '    Holdout by popularity  '+demandLine(byPopularity,selections,batches)+
          '  unseen in training '+unobservedInTraining+(tieAtCut?'  tied cutoff':''));
        if(byBatchPresence) text.push('    Holdout by batch use   '+demandLine(byBatchPresence,selections,batches)+
          (batchTieAtCut?'  tied cutoff':''));
      }
    }
  }
  if(s.stability) {
    text.push('Ranked layouts are hypothetical. Ranges bound helper demand when batch membership is unknown.');
    for(const b of s.stability.blocks) text.push('Holdout block '+b.block+'  '+b.phase+'  JS bits '+b.jsBits.toFixed(4)+
      (b.chanceJsBits===null?'  chance unavailable':'  chance '+b.chanceJsBits.toFixed(4)+'  observed minus chance '+b.excessJsBits.toFixed(4))+
      '  shared IDs '+b.shared+'/'+b.k+'  selection coverage '+(100*b.retained).toFixed(1)+'%  best '+(100*b.oracle).toFixed(1)+'%');
    text.push(...s.stability.cautions);
  }
  return text.join('\n');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const help='node tools/expert-inspect.mjs PROFILE [--move 32..480] [--keep 32] [--top 5] [--holdout PROFILE] [--copy-gbps N] [--json]';
  let reason='Unknown or invalid option.';
  try {
    const {values:v,positionals:args}=parseArgs({allowPositionals:true,options:{move:{type:'string'},keep:{type:'string'},
      top:{type:'string'},holdout:{type:'string'},'copy-gbps':{type:'string'},json:{type:'boolean'},help:{type:'boolean'}}});
    if(v.help) console.log(help);
    else {
      reason='Provide one profile and a separate, optional holdout.';
      check(args.length===1&&args[0]!==v.holdout);
      const load=async file=>{
        reason='Could not read a private profile.';
        const contents=await readFile(file,'utf8');
        reason='Invalid private profile JSON.';
        const p=JSON.parse(contents);
        reason='Expected a native Nano or Flash MXFP4 expert profile.';
        check(p?.kind==='moenet-expert-stats-v1'&&['mistral-5-nano-mxfp4','mistral-5-flash-mxfp4'].includes(p.model));
        return p;
      };
      const number=v=>v===undefined?undefined:Number(v);
      const profile=await load(args[0]),holdout=v.holdout===undefined?undefined:await load(v.holdout);
      if(holdout) {
        reason='Use a fresh holdout. These profiles appear to be from the same run.';
        check(!isDeepStrictEqual(profile,holdout));
      }
      reason='Check counter consistency, matching model and phase, and option ranges.';
      const result=inspectDemand(profile,{move:number(v.move),keep:number(v.keep),top:number(v.top),
        copyGbps:number(v['copy-gbps']),holdout});
      console.log(v.json?JSON.stringify(result,null,2):renderDemand(result));
    }
  }catch(error){
    if(error instanceof IncompleteProfile||error instanceof ComparisonError) reason=error.message;
    console.error(reason+'\n'+help);
    process.exitCode=1;
  }
}
