// Local analysis only. Each input represents a separate, cumulative snapshot.
// Retain all observed IDs for divergence, including those outside either ranking.
import {requireCompleteProfile,summarizeProfile} from './expert-profile.mjs';

// Advisory, not a threshold for declaring a workload stable.
export const smallSampleLimit=20;

function histogram(raw) {
  // Validate counts, helper attribution, shapes and co-activation consistency
  // with the ordinary reader. Reconstruct the complete marginal distribution
  // from the native counters rather than its bounded list of popular IDs.
  const {experts,topK,model}=summarizeProfile(raw,1);
  const groups=new Map();
  for(const {block,phase,activationCounts,selections} of raw.blocks) {
    const key=block+'/'+phase;
    if(!groups.has(key)) groups.set(key,{block,phase,counts:new Float64Array(experts),total:0});
    const g=groups.get(key);
    g.total+=selections;
    for(let id=0;id<experts;id++) g.counts[id]+=activationCounts[id];
  }
  return {groups,experts,topK,model};
}

// Use only for consistency checks. Never put identity values, layer
// fingerprints or timestamps into the public shape of the comparison.
export class ComparisonError extends Error {}
function identity(p) {
  // The recorder writes runId and modelSha256. Also accept the original
  // proposal's field names without allowing aliases to hide a conflict.
  const run=p.runId??p.run,digest=p.modelSha256??p.modelDigest;
  const opaque=x=>typeof x==='string'&&x.length>0&&x.length<=256&&!/\s/.test(x);
  if((p.run!=null&&p.runId!=null&&p.run!==p.runId)||
     (p.modelSha256!=null&&p.modelDigest!=null&&p.modelDigest!==p.modelSha256)||
     (p.run!==undefined&&(!opaque(run)||!/^[0-9a-f]{32}$/i.test(run)))||
     (run!=null&&!opaque(run))||(digest!=null&&!opaque(digest)))
    throw new ComparisonError('Invalid run or model identity.');
  return {run:run&&/^[0-9a-f]{32}$/i.test(run)?run.toLowerCase():run,
    digest:digest&&/^[0-9a-f]{64}$/i.test(digest)?digest.toLowerCase():digest};
}

// Equal weight per window, even for very different observation counts.
function term(p,q) {
  const m=(p+q)/2;
  return ((p?p*Math.log2(p/m):0)+(q?q*Math.log2(q/m):0))/2;
}

// Keep the observed rows intact and randomly assign A of the A+B rows
// to the first window. An ID occurs at most once per row, so a pooled
// count m has a hypergeometric split. Expectation is additive over IDs
// even when they co-activate. No independence between IDs is assumed.
function divergence(a,b,topK) {
  const A=a.total/topK,B=b.total/topK;
  const multiplicity=new Map();
  let observed=0;
  for(let id=0;id<a.counts.length;id++) {
    const x=a.counts[id],y=b.counts[id];
    observed+=term(x/a.total,y/b.total);
    if(x+y) multiplicity.set(x+y,(multiplicity.get(x+y)??0)+1);
  }
  const jsBits=Math.min(1,Math.max(0,observed));
  const unavailable={jsBits,chanceJsBits:null,excessJsBits:null};
  let expected=0,budget=4_000_000; // bound work on untrusted cumulative counts
  for(const [m,frequency] of multiplicity) {
    if(m===A+B) continue;
    const lo=Math.max(0,m-B),hi=Math.min(A,m);
    // Ratios of adjacent probabilities moving out from a mode avoid
    // factorials, underflow at the endpoints and random simulation noise.
    const mode=Math.max(lo,Math.min(hi,Math.floor((A+1)*(m+1)/(A+B+2))));
    const contribution=x=>term(x/a.total,(m-x)/b.total);
    let weight=1,mass=1,total=contribution(mode);
    for(let x=mode;x<hi;x++) {
      if(--budget<0) return unavailable;
      weight*=(m-x)*(A-x)/((x+1)*(B-m+x+1));
      mass+=weight;
      total+=weight*contribution(x+1);
      if(weight<1e-18) break;
    }
    weight=1;
    for(let x=mode;x>lo;x--) {
      if(--budget<0) return unavailable;
      weight*=x*(B-m+x)/((m-x+1)*(A-x+1));
      mass+=weight;
      total+=weight*contribution(x-1);
      if(weight<1e-18) break;
    }
    expected+=frequency*total/mass;
  }
  const chanceJsBits=Math.min(1,Math.max(0,expected));
  return {jsBits,chanceJsBits,excessJsBits:jsBits-chanceJsBits};
}

const ranked=g=>Array.from(g.counts.keys()).filter(id=>g.counts[id]>0)
  .sort((a,b)=>g.counts[b]-g.counts[a]||a-b);
const tied=(g,ids,k)=>ids.length>k&&g.counts[ids[k-1]]===g.counts[ids[k]];

function compareGroup(a,b,top,topK) {
  const left=ranked(a),right=ranked(b);
  // Do not backfill A with unobserved IDs. If B has fewer than k active
  // experts, its remaining oracle slots have zero mass and cannot match A.
  const k=Math.min(top,left.length),keep=left.slice(0,k),best=right.slice(0,k);
  const target=new Set(best),shared=keep.filter(id=>target.has(id)).length;
  const count=ids=>ids.reduce((n,id)=>n+b.counts[id],0);
  const covered=count(keep),oracleCovered=count(best);
  return {block:a.block,phase:a.phase,rowsA:a.total/topK,rowsB:b.total/topK,
    selectionsA:a.total,selectionsB:b.total,usedA:left.length,usedB:right.length,
    ...divergence(a,b,topK),k,shared,overlap:shared/k,covered,oracleCovered,
    retained:covered/b.total,oracle:oracleCovered/b.total,retention:covered/oracleCovered,
    smallSample:Math.min(a.total,b.total)<smallSampleLimit*a.counts.length,
    tieA:tied(a,left,k),tieB:tied(b,right,k)};
}

// A is the selection window, B is the evaluation window. No files, ordinal,
// identities, expert lists or individual rows leave this local comparison.
export function compareDemand(a,b,top=10) {
  requireCompleteProfile(a);
  requireCompleteProfile(b);
  const left=histogram(a),right=histogram(b);
  const first=identity(a),second=identity(b);
  if(left.model!==right.model) throw new ComparisonError('Demand comparison needs the same model.');
  if(first.run&&first.run===second.run) throw new ComparisonError('Use a fresh holdout from a different run.');
  if(first.digest&&second.digest&&first.digest!==second.digest)
    throw new ComparisonError('Different model digests. Use the same weights for both profiles.');
  const {experts,topK}=left;
  if(experts!==right.experts||topK!==right.topK) throw Error('Expert geometry mismatch');
  if(!Number.isSafeInteger(top)||top<1||top>experts) throw Error('Invalid expert ranking size');
  const blocks=[];
  for(const [key,g] of left.groups) {
    const h=right.groups.get(key);
    if(h) blocks.push(compareGroup(g,h,top,topK));
  }
  if(!blocks.length) throw Error('No shared native block and phase');
  blocks.sort((x,y)=>x.block-y.block||(x.phase<y.phase?-1:x.phase>y.phase?1:0));
  const unmatchedA=left.groups.size-blocks.length,unmatchedB=right.groups.size-blocks.length;
  const complete=!unmatchedA&&!unmatchedB;
  const cautions=['Use separate runs. Cumulative snapshots can share observations and overstate stability.',
    'Counts include speculative work. Selection coverage does not predict execution speed.',
    'Chance JS assumes exchangeable rows. Correlated rows can raise noise. The difference is not a significance test.',
    'Top-set overlap has no row-permutation baseline from marginals alone. The best holdout ranking benefits from hindsight.'];
  if(blocks.some(g=>g.chanceJsBits===null))
    cautions.push('Chance JS exceeded the computation limit for one or more groups and is unavailable there.');
  if(!first.run||!second.run) cautions.push('Run identity is unavailable. Check the profiles came from independent runs.');
  if(!first.digest||!second.digest) cautions.push('Model digest is unavailable. Verify the same weights were used.');
  if(!complete) cautions.push('Only matching block and phase combinations are compared.');
  if(blocks.some(g=>g.smallSample))
    cautions.push('Small samples average fewer than '+smallSampleLimit+' selections per expert in at least one window.');
  if(blocks.some(g=>g.tieA||g.tieB)) cautions.push('Ties at the ranking cutoff favor lower expert IDs.');
  if(blocks.some(g=>g.k<top||g.usedB<g.k)) cautions.push('Hot-set overlap counts only observed IDs.');
  return {top,experts,topK,chanceMethod:'pooled-row-permutation',complete,unmatchedA,unmatchedB,blocks,cautions};
}
