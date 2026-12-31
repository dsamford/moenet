// The coordinator sees one stream's aggregate top-10 selections. Never pass a
// private snapshot, or even a whole entry from it, through the report channel.
import {maxContext,routed} from '../runtime/wan/network.mjs';
import {flashId,flashRouted,flashGeometry} from '../runtime/wan/flash-model.mjs';
import {maxGpuDraft} from '../runtime/wan/context.mjs';

const {experts,topK}=flashGeometry; // Both target models use 10 of 512.
const phases=['prefill','verify','inference'];
const fields=['block','phase','evaluatedRows','keptRows','undecidedRows','evaluated','kept'];
const nat=(v,limit)=>Number.isSafeInteger(v)&&v>=0&&v<=limit;
const check=ok=>{if(!ok) throw Error('Invalid expert totals');};
const streamId=n=>nat(n,0xffffffff)&&n>0;
const schema=(v,keys)=>v&&typeof v==='object'&&!Array.isArray(v)&&
  Object.keys(v).length===keys.length&&keys.every(k=>Object.hasOwn(v,k));
const array=(v,max)=>Array.isArray(v)&&v.length<=max&&Object.keys(v).length===v.length;
const routes=model=>model==='flash'?flashRouted:model==='nano'?routed:null;

// A worker can supply at most one counter vector per native block and phase.
// Validation also checks the rows *not* kept. No individual expert can appear
// more than once in any row, including a pending or rejected one.
export function validateExpertTotals(totals,model) {
  const allowed=model===undefined?null:routes(model);
  check((model===undefined||allowed)&&schema(totals,['stream','complete','blocks']));
  const {stream,complete,blocks}=totals;
  check(streamId(stream)&&typeof complete==='boolean'&&array(blocks,(allowed??flashRouted).length*phases.length));
  const seen=new Set(),rows=new Map(),clean=[];
  // Before the enclosing report supplies its model, the entire worker must
  // still describe one geometry. For example, 10 and 49 cannot coexist.
  let possible=allowed?[allowed]:[routed,flashRouted];
  for(const b of blocks) {
    check(schema(b,fields));
    const {block,phase,evaluatedRows,keptRows,undecidedRows}=b;
    possible=possible.filter(ids=>ids.includes(block));
    check(possible.length&&phases.includes(phase));
    const key=block+'/'+phase;
    check(!seen.has(key));
    seen.add(key);
    check(nat(evaluatedRows,0xffffffff)&&nat(keptRows,maxContext)&&nat(undecidedRows,maxGpuDraft)&&
      keptRows+undecidedRows<=evaluatedRows);
    const r=rows.get(block)??{kept:0,pending:0};
    r.kept+=keptRows;
    r.pending+=undecidedRows;
    check(r.kept+r.pending<=maxContext&&r.pending<=maxGpuDraft);
    rows.set(block,r);
    check(array(b.evaluated,experts)&&b.evaluated.length===experts&&array(b.kept,experts)&&b.kept.length===experts);
    let sum=0,keptSum=0;
    const evaluated=[],kept=[];
    for(let i=0;i<experts;i++) {
      const e=b.evaluated[i],k=b.kept[i];
      check(nat(e,evaluatedRows)&&nat(k,keptRows)&&k<=e&&e-k<=evaluatedRows-keptRows);
      sum+=e;
      keptSum+=k;
      evaluated.push(e);
      kept.push(k);
    }
    check(sum===evaluatedRows*topK&&keptSum===keptRows*topK);
    clean.push({block,phase,evaluatedRows,keptRows,undecidedRows,evaluated,kept});
  }
  return {stream,complete,blocks:clean};
}

// Older writers and evicted streams have no attributable counters. Lifetime
// totals would mix prompts, and subtracting two files may cross a restart.
export function extractExpertTotals(profile,stream) {
  check(streamId(stream)&&profile?.kind==='moenet-expert-stats-v1');
  if(profile.streams===undefined) return null;
  const model=profile.model===flashId?'flash':profile.model==='mistral-5-nano-mxfp4'?'nano':null;
  check(model&&array(profile.streams,5));
  const matching=profile.streams.filter(s=>s?.stream===stream);
  if(!matching.length) return null;
  const [s]=matching;
  check(matching.length===1&&array(s.blocks,routes(model).length*phases.length));
  const complete=profile.complete===true&&!profile.droppedBatches&&s.complete===true&&s.open===false;
  const blocks=s.blocks.map(b=>{
    check(b&&typeof b==='object');
    return Object.fromEntries(fields.map(k=>[k,b[k]]));
  });
  return validateExpertTotals({stream,complete,blocks},model);
}

const counts=()=>({evaluatedRows:0,keptRows:0,undecidedRows:0,rejectedRows:0});
const add=(sum,b)=>{
  sum.evaluatedRows+=b.evaluatedRows;
  sum.keptRows+=b.keptRows;
  sum.undecidedRows+=b.undecidedRows;
  sum.rejectedRows+=b.evaluatedRows-b.keptRows-b.undecidedRows;
};
const selections=c=>({evaluated:c.evaluatedRows*topK,kept:c.keptRows*topK,
  undecided:c.undecidedRows*topK,rejected:c.rejectedRows*topK});

// Stream numbers belong to individual worker processes. Attribution to the
// same request must be established by the collector. A same-host helper has
// no separate vote for the donor's block. Exclude *all* ambiguous owners.
export function summarizeExpertTotals(totalsList,model) {
  const expected=routes(model);
  check(expected&&array(totalsList,256)); // Bound decoded entries even for incomplete reports.
  const owners=new Map();
  let missingWorkers=0,incompleteWorkers=0;
  for(const worker of totalsList) {
    if(worker===null) {missingWorkers++;continue;}
    const {complete,blocks}=validateExpertTotals(worker,model);
    if(!complete||!blocks.length) incompleteWorkers++;
    const local=new Map();
    for(const b of blocks) {
      if(!local.has(b.block)) local.set(b.block,[]);
      local.get(b.block).push(b);
    }
    for(const [block,entries] of local) owners.set(block,owners.has(block)?null:entries);
  }
  const missingBlocks=expected.filter(id=>!owners.has(id));
  const duplicateBlocks=expected.filter(id=>owners.get(id)===null);
  const observedBlocks=owners.size-duplicateBlocks.length;
  const blocks=[],byPhase=[],total=counts();
  for(const phase of phases) {
    const sum=counts(),patterns=new Set();
    let coverage=0;
    for(const id of expected) {
      const b=owners.get(id)?.find(x=>x.phase===phase);
      if(!b) continue;
      coverage++;
      patterns.add([b.evaluatedRows,b.keptRows,b.undecidedRows].join('/'));
      add(sum,b);
      add(total,b);
      blocks.push(b);
    }
    if(coverage) byPhase.push({phase,coverage,consistent:coverage===observedBlocks&&patterns.size===1,
      ...sum,selections:selections(sum)});
  }
  const complete=!missingWorkers&&!incompleteWorkers&&observedBlocks===expected.length&&
    total.evaluatedRows>0&&!total.undecidedRows&&byPhase.every(p=>p.consistent);
  return {model,complete,expectedBlocks:expected.length,observedBlocks,missingBlocks,duplicateBlocks,
    missingWorkers,incompleteWorkers,...total,selections:selections(total),phases:byPhase,blocks};
}

function leaders(values) {
  return values.map((n,id)=>[id,n]).filter(([,n])=>n).sort((a,b)=>b[1]-a[1]||a[0]-b[0])
    .slice(0,3).map(([id,n])=>id+' × '+n).join(', ')||'-';
}

export function renderExpertTotals(summary) {
  const s=summary;
  const line=c=>'evaluated '+c.evaluated+'  kept '+c.kept+'  rejected '+c.rejected+'  pending '+c.undecided;
  const lines=[s.model+'  routed blocks '+s.observedBlocks+'/'+s.expectedBlocks+'  '+(s.complete?'complete':'incomplete'),
    'Workers missing '+s.missingWorkers+'  incomplete '+s.incompleteWorkers];
  if(s.missingBlocks.length) lines.push('Missing native blocks  '+s.missingBlocks.join(', '));
  if(s.duplicateBlocks.length) lines.push('Duplicate owners excluded for blocks  '+s.duplicateBlocks.join(', '));
  if(!s.blocks.length) return [...lines,'No attributable expert counts.'].join('\n');
  lines.push('Observed expert selections  '+line(s.selections),'Counts include each routed block. Draft model work is excluded.');
  for(const p of s.phases) {
    lines.push(p.phase+'  blocks '+p.coverage+'/'+s.expectedBlocks+'  '+line(p.selections)+
      (p.consistent?'':'  unequal or missing rows across blocks'));
    for(const b of s.blocks) if(b.phase===p.phase) lines.push('  Block '+b.block+'  evaluated rows '+b.evaluatedRows+
      '  kept '+b.keptRows+'  pending '+b.undecidedRows+'  top evaluated '+leaders(b.evaluated)+'  top kept '+leaders(b.kept));
  }
  return lines.join('\n');
}
