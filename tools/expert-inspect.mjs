// Counterfactual analysis of a private segment profile. No network, placement
// changes, kernels or access to weights. Jobs include rejected proposals.
import {parseArgs} from 'node:util';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import nano from './nano-profile.json' with {type:'json'};
import {flashGeometry as flash} from '../runtime/wan/flash-model.mjs';
import {summarizeProfile} from './expert-profile.mjs';
import {inspectPairs} from './expert-pairs.mjs';
import {compareDemand} from './expert-stability.mjs';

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

// Current Flash HIP split_routed() reads ALL latents and IDs, expands by
// job, gathers both sides' products and writes the whole merged matrix.
// These are host/device payloads, excluding observer copies and control.
function staging(rows,jobs,copyGbps){
  const bytes=4*flash.latent,total=rows*flash.topK,owner=total-jobs;
  const ownerD2H=rows*bytes+4*total+owner*bytes,ownerH2D=owner*(bytes+4)+total*bytes;
  const helperD2H=jobs*bytes,helperH2D=jobs*(bytes+4);
  const totalBytes=ownerD2H+ownerH2D+helperD2H+helperH2D;
  return {ownerD2H,ownerH2D,helperD2H,helperH2D,totalBytes,
    serializedMs:copyGbps===undefined?null:totalBytes*8/(copyGbps*1e6)};
}

export function inspectDemand(p,{move,top=5,copyGbps,holdout,keep=32}={}) {
  const summary=summarizeProfile(p,64),isFlash=summary.model==='mistral-5-flash-mxfp4';
  check(isFlash||summary.model==='mistral-5-nano-mxfp4');
  check(integer(top)&&top>=1&&top<=64&&integer(keep)&&keep>=1&&keep<=512);
  check(copyGbps===undefined||Number.isFinite(copyGbps)&&copyGbps>=0.001&&copyGbps<=1e6);
  check(move===undefined||integer(move)&&move>0&&move<512&&move%32===0);
  const sizes=move?[move]:Array.from({length:15},(_,i)=>32*(i+1));
  const matrix=isFlash?flash.latent*flash.expertWidth:nano.latent*nano.expertHidden;
  const weightBytes=2*matrix*17/32,opsPerJob=4*matrix;
  const blocks=summary.blocks.map(group=>{
    const {block,phase,observedRows,selections}=group;
    const widths=p.blocks.filter(b=>b.block===block&&b.phase===phase);
    const counts=Array.from({length:512},(_,id)=>sum(widths.map(b=>b.activationCounts[id])));
    const ranked=[...counts].sort((a,b)=>b-a);
    const entropyBits=-sum(counts.filter(Boolean).map(n=>(n/selections)*Math.log2(n/selections)));
    const checked=widths.map(validateHistograms);
    const cuts=sizes.map(experts=>{
      const first=512-experts;
      const measured=summary.helper?.block===block&&summary.helper.firstExpert===first;
      const byWidth=widths.map((b,i)=>{
        const e=exposure(b,first,measured,checked[i]);
        return {width:b.rows,count:b.count,...e,
          distinctHelperTouches:checked[i]?sum(b.batchPresence.slice(first)):null,
          hipStaging:isFlash?staging(b.rows*b.count,e.jobs,copyGbps):null};
      });
      const bounds=key=>range(sum(byWidth.map(e=>e[key].lo)),sum(byWidth.map(e=>e[key].hi)));
      const jobs=sum(byWidth.map(e=>e.jobs));
      return {first,experts,movedWeightBytes:experts*weightBytes,jobs,jobFraction:jobs/selections,
        helperOps:opsPerJob*jobs,rows:bounds('rows'),batches:bounds('batches'),
        minimumJobsIfReordered:sum(ranked.slice(-experts)),byWidth};
    });
    return {block,phase,observedRows,selections,batches:sum(widths.map(b=>b.count)),
      smallSample:group.meanSelections<2,entropyBits,effectiveExperts:2**entropyBits,
      topShare:sum(ranked.slice(0,keep))/selections,
      uniqueWeightBytesAcrossBatches:sum(widths.map(b=>b.distinctExpertSum))*weightBytes,
      pairs:inspectPairs(p,group,top),cuts};
  });
  check(blocks.length>0);
  return {model:summary.model,backend:summary.backend,device:summary.device,keep,weightBytes,opsPerJob,
    split:isFlash?'same-host Flash HIP cost model':'hypothetical Nano split',copyGbps:copyGbps??null,
    blocks,stability:holdout?compareDemand(p,holdout,keep):null};
}

const show=r=>r.lo===r.hi?String(r.lo):r.lo+'..'+r.hi;
export function renderDemand(s) {
  const text=[s.model+'  '+s.backend+' '+s.device+'  '+s.split,
    'Recorded rows include speculative work. Counts describe this workload. No placement changes.'];
  for(const b of s.blocks) {
    text.push('Block '+b.block+'  '+b.phase+'  '+b.observedRows+' rows  '+b.batches+' batches  effective experts '+
      b.effectiveExperts.toFixed(1)+'  top '+s.keep+' share '+(100*b.topShare).toFixed(1)+'%'+(b.smallSample?'  small sample':''));
    const c=b.pairs.coverage;
    text.push('  Exported pair events '+c.exportedEvents+'/'+c.pairs+'  across devices '+c.crossDeviceEvents);
    for(const e of b.pairs.pairs) text.push('  Pair '+e.experts.join('+')+'  observed '+e.observed+
      '  expected '+e.expected.toFixed(2)+'  lift '+e.lift.toFixed(2)+'  Jaccard '+e.jaccard.toFixed(3));
    for(const cut of b.cuts){
      const io=cut.byWidth.map(w=>w.hipStaging);
      text.push('  Move last '+cut.experts+'  weights '+(cut.movedWeightBytes/2**20).toFixed(1)+' MiB  jobs '+cut.jobs+
        '/'+b.selections+'  rows '+show(cut.rows)+'  helper batches '+show(cut.batches)+'/'+b.batches+
        '  minimum jobs with arbitrary IDs '+cut.minimumJobsIfReordered+
        (io[0]?'  host staging '+sum(io.map(e=>e.totalBytes))+' B'+
          (s.copyGbps?'  serialized '+sum(io.map(e=>e.serializedMs)).toFixed(3)+' ms':''):''));
    }
  }
  if(s.stability) {
    for(const b of s.stability.blocks) text.push('Holdout block '+b.block+'  '+b.phase+'  JS bits '+b.jsBits.toFixed(4)+
      '  shared IDs '+b.shared+'/'+b.k+'  selection coverage '+(100*b.retained).toFixed(1)+'%  best '+(100*b.oracle).toFixed(1)+'%');
    text.push(...s.stability.cautions);
  }
  return text.join('\n');
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const help='node tools/expert-inspect.mjs PROFILE [--move 32..480] [--keep 32] [--top 5] [--holdout PROFILE] [--copy-gbps N] [--json]';
  try {
    const {values:v,positionals:args}=parseArgs({allowPositionals:true,options:{move:{type:'string'},keep:{type:'string'},
      top:{type:'string'},holdout:{type:'string'},'copy-gbps':{type:'string'},json:{type:'boolean'},help:{type:'boolean'}}});
    if(v.help) console.log(help);
    else {
      check(args.length===1&&args[0]!==v.holdout);
      const load=async file=>JSON.parse(await readFile(file,'utf8'));
      const number=v=>v===undefined?undefined:Number(v);
      const result=inspectDemand(await load(args[0]),{move:number(v.move),keep:number(v.keep),top:number(v.top),
        copyGbps:number(v['copy-gbps']),holdout:v.holdout===undefined?undefined:await load(v.holdout)});
      console.log(v.json?JSON.stringify(result,null,2):renderDemand(result));
    }
  }catch{console.error('Invalid private profile or options.\n'+help);process.exitCode=1;}
}
