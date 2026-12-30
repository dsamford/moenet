// Local analysis only. Each input represents a separate, cumulative snapshot.
// Retain all observed IDs for divergence, including those outside either ranking.
import {summarizeProfile} from './expert-profile.mjs';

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

// Base 2 with equal weight for each normalized distribution, independent
// of the different numbers of rows that may have been observed.
function jsBits(a,b) {
  let sum=0;
  for(let id=0;id<a.counts.length;id++) {
    const p=a.counts[id]/a.total,q=b.counts[id]/b.total,m=(p+q)/2;
    if(p) sum+=p*Math.log2(p/m);
    if(q) sum+=q*Math.log2(q/m);
  }
  return Math.min(1,Math.max(0,sum/2));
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
    jsBits:jsBits(a,b),k,shared,overlap:shared/k,covered,oracleCovered,
    retained:covered/b.total,oracle:oracleCovered/b.total,retention:covered/oracleCovered,
    smallSample:Math.min(a.total,b.total)<2*a.counts.length,
    tieA:tied(a,left,k),tieB:tied(b,right,k)};
}

// A is the selection window, B is the evaluation window. No files, ordinal,
// identities, expert lists or individual rows leave this local comparison.
export function compareDemand(a,b,top=10) {
  const left=histogram(a),right=histogram(b);
  if(left.model!==right.model) throw Error('Demand comparison needs the same model');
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
    'Counts include speculative work. Selection coverage does not predict execution speed.'];
  if(!complete) cautions.push('Only matching block and phase combinations are compared.');
  if(blocks.some(g=>g.smallSample))
    cautions.push('Small samples average fewer than two selections per expert in at least one window.');
  if(blocks.some(g=>g.tieA||g.tieB)) cautions.push('Ties at the ranking cutoff favor lower expert IDs.');
  if(blocks.some(g=>g.k<top||g.usedB<g.k)) cautions.push('Only observed IDs can occupy ranking slots.');
  return {top,experts,topK,complete,unmatchedA,unmatchedB,blocks,cautions};
}
