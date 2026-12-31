// Private, offline diagnostics for one native block and phase. Pass the raw
// snapshot and one block from summarizeProfile(snapshot,64). Pool row widths
// within that block only. No rows, expert IDs or filenames leave the caller.
//
// Ranking is descriptive. For a and b selected on A and B of N rows, A*B/N
// is the independent-marginals reference. Rank positive excess rows, shrinking
// by observed/(observed+5) so a singleton's large lift carries little weight.
// Five is a display heuristic (half weight at five observations). Rows can be
// correlated and routing is constrained to top-k. This is no significance test.
//
// coverage partitions only the EXPORTED events by the current GPU assignment.
// truncated describes the native pair export, independent of the requested
// display limit. An omitted pair cannot be treated as a zero co-selection.
import {requireCompleteProfile} from './expert-profile.mjs';

const valid=n=>Number.isSafeInteger(n)&&n>=0;
function check(ok) {if(!ok) throw Error('Invalid or mismatched expert pair summary');}

export function inspectPairs(p,block,top=10) {
  check(valid(top)&&top>=1&&top<=64&&p?.kind==='moenet-expert-stats-v1'&&valid(p.device));
  requireCompleteProfile(p);
  const {block:id,phase,observedRows:rows,coactivation:co}=block??{};
  check(valid(id)&&valid(rows)&&rows>0);
  if(co===null) {
    check(p.coactivations==null||Array.isArray(p.coactivations)&&!p.coactivations.length);
    return null;
  }
  check(Array.isArray(p.coactivations)&&Array.isArray(co?.top)&&co.top.length===co.exportedPairs&&
    co.exportedPairs>0&&co.exportedPairs<=64&&valid(co.pairs)&&valid(co.distinctPairs)&&
    co.exportedPairs===Math.min(co.distinctPairs,64));
  const matches=b=>b.block===id&&b.phase===phase;
  const source=p.coactivations.find(matches);
  check(source?.pairs===co.pairs&&source.distinctPairs===co.distinctPairs&&source.top.length===co.exportedPairs);
  const counts=new Float64Array(512);
  let n=0;
  for(const b of p.blocks) if(matches(b)) {
    n+=b.rows*b.count;
    for(let i=0;i<counts.length;i++) counts[i]+=b.activationCounts[i];
  }
  check(n===rows&&counts.every(x=>valid(x)&&x<=rows));
  const lists=(p.placed??[]).filter(x=>x.block===id);
  const owner=e=>lists.length?lists.map((x,i)=>x.experts.includes(e)?x.backend+' helper '+(i+1):undefined).find(Boolean)??p.device:p.helper?.block===id&&e>=p.helper.firstExpert?p.helper.device:p.device;
  const exported=new Map(source.top.map(([a,b,count])=>[a*512+b,count]));
  let sameDeviceEvents=0,crossDeviceEvents=0;
  const ranked=co.top.map(({experts:[a,b],devices,count:observed,jaccard})=>{
    const A=counts[a],B=counts[b];
    check(valid(a)&&valid(b)&&a<b&&b<512&&valid(observed)&&observed>0&&observed<=Math.min(A,B)&&
      A-observed<=rows-B&&exported.get(a*512+b)===observed&&exported.delete(a*512+b));
    const left=owner(a),right=owner(b);
    const coLocated=lists.length?left===right:p.helper?.block!==id||(a<p.helper.firstExpert)===(b<p.helper.firstExpert);
    check(devices[0]===left&&devices[1]===right&&jaccard===observed/(A+B-observed));
    if(coLocated) sameDeviceEvents+=observed;
    else crossDeviceEvents+=observed;
    const expected=A*B/rows,excess=observed-expected;
    return {experts:[a,b],devices:[left,right],coLocated,marginals:[A,B],
      ...(p.helper?.backend&&{backends:[a,b].map(e=>p.helper.block===id&&e>=p.helper.firstExpert?p.helper.backend:p.backend)}),
      observed,expected,excess,lift:observed/expected,jaccard,bGivenA:observed/A,aGivenB:observed/B,
      score:Math.max(0,excess)*observed/(observed+5)};
  });
  ranked.sort((a,b)=>b.score-a.score||b.excess-a.excess||b.observed-a.observed||
    a.experts[0]-b.experts[0]||a.experts[1]-b.experts[1]);
  const pairs=ranked.slice(0,top),exportedEvents=sameDeviceEvents+crossDeviceEvents;
  check(exportedEvents===co.exportedEvents&&exportedEvents<=co.pairs);
  const truncated=co.exportedPairs<co.distinctPairs;
  const coverage={rows,pairs:co.pairs,distinctPairs:co.distinctPairs,exportedPairs:co.exportedPairs,exportedEvents,
    eventFraction:exportedEvents/co.pairs,pairFraction:co.exportedPairs/co.distinctPairs,
    sameDeviceEvents,crossDeviceEvents,returnedPairs:pairs.length,returnedEvents:pairs.reduce((s,x)=>s+x.observed,0)};
  const cautions=['Top-k routing and dependent rows limit interpretation of the independence reference.'];
  if(truncated) cautions.push('The export ranks pairs by count. Unlisted pairs have unknown counts and can have higher excess.');
  if(pairs.some(x=>x.observed<5)) cautions.push('Some displayed pairs have fewer than five observations. Lift can be unstable.');
  if(!pairs[0].score) cautions.push('No exported pair exceeds its independent-marginals reference.');
  if(phase==='warmup') cautions.push('Warm-up rows do not represent workload demand.');
  return {pairs,coverage,truncated,cautions};
}
