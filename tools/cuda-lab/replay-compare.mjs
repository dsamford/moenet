// Offline comparison of the exact rows sent to the target, discarded guesses
// included. A replay's predictions never become its next input.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {makeReplay} from '../../runtime/wan/gpu-experiment.mjs';
import {gpuLayout,targetByHash} from '../../runtime/wan/gpu-model.mjs';
import {validatePrefixes} from '../native-long.mjs';

const free='moenet-strict-gpu-v2',replay='moenet-prefix-replay-v1';
const token=t=>Number.isSafeInteger(t)&&t>=0&&t<262144;
const hash=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
const same=(a,b,label)=>assert.ok(isDeepStrictEqual(a,b),label);

function freeTape(row) {
  assert.equal(row.kind,free,'expected free generation');
  assert.ok(!row.sendAhead,'Use tools/gpu-replay-compare.mjs for send-ahead traces with discarded batches');
  const n=row.tokens.length;
  assert.equal(row.generatedTokens,n,'free generation length');
  assert.equal(row.outputTokens,n,'expected full free generation');
  const tape=makeReplay(row,row,n-1);
  assert.equal(row.steps.length,tape.batches.length,'extra free generation batches');
  for(const [i,{rows,keep}] of tape.batches.entries()) {
    const s=row.steps[i];
    assert.equal(s.committed,keep,'free generation commit count');
    assert.equal(s.accepted,keep-1,'free generation acceptance');
    assert.equal(s.trimmed,i+1===row.steps.length?0:rows.length-keep,'free generation rollback');
    if(rows.length>keep) assert.notEqual(rows[keep],row.tokens[s.position-row.promptTokens+keep],'rejected token');
  }
  return tape;
}

function checkReplay(row,tape,digest) {
  const d=row.diagnostic;
  same(d.batches,tape.batches,'replay changed target rows or rollback boundaries');
  assert.equal(d.prefixSha256,digest,'replay prefix hash');
  assert.equal(d.prefixLength,tape.prefix.length,'replay prefix length');
  // firstMismatch describes the forced input only. The last prediction
  // has no forced counterpart and must be compared to the source below.
  const i=tape.prefix.findIndex((t,j)=>row.predictions[j]!==t);
  assert.equal(d.firstMismatch,i<0?null:i+1,'incorrect prefix mismatch');
  assert.equal(d.ranking.length,tape.prefix.length,'incomplete replay ranking');
  for(const [j,entry] of d.ranking.entries()) {
    const [winner,x,second,y]=entry;
    assert.ok(entry.length===4&&winner===row.predictions[j+1]&&token(second)&&winner!==second&&
      Number.isFinite(x)&&Number.isFinite(y)&&x>=y,'invalid replay ranking at output '+(j+2));
  }
  same(d.finalRow,d.ranking.at(-1),'replay final row');
  if(d.shadowProposals===undefined) return null;
  assert.ok(Array.isArray(d.shadowProposals)&&d.shadowProposals.length===tape.batches.length,'shadow batch count');
  for(const [j,guesses] of d.shadowProposals.entries()) {
    const width=tape.batches[j].rows.length-1;
    assert.ok(Array.isArray(guesses)&&guesses.length<=width&&(!width||guesses.length>0)&&guesses.every(token),
      'invalid shadow proposals at batch '+(j+1));
  }
  return d.shadowProposals;
}

function inspect(row,source,tape,digest) {
  const forced=row.kind===replay,n=tape.prefix.length+1;
  assert.equal(row.strictGpu,true);
  // Alpha.12 always sent float32. Its replays omitted the return mode,
  // so leave it unknown instead of assuming the source used the same mode.
  const {linkFormat='float32',returnMode}=row;
  assert.ok(typeof linkFormat==='string'&&/^(?:float32|bf16|int8)(?::(?:float32|bf16|int8))?$/.test(linkFormat),'invalid linkFormat');
  assert.ok(returnMode==='head'||returnMode==='full'||
    (returnMode===undefined&&row.linkFormat===undefined),'invalid or missing returnMode');
  for(const k of ['modelSha256','headSha256','promptSha256','context','promptTokens','prefillRows','pipeline'])
    assert.equal(row[k],source[k],k);
  same(row.coverage,source.coverage,'different routed coverage or worker order');
  same(row.workers,source.workers,'different segment workers or binaries');
  if(row.placement) same(row.placement.layerCounts,tape.layerCounts,'placement');
  const predictions=forced?row.predictions:row.tokens;
  assert.ok(Array.isArray(predictions)&&predictions.length===n&&predictions.every(token),'missing or invalid target predictions');
  assert.ok(Array.isArray(row.logitHashes)&&row.logitHashes.length===n&&row.logitHashes.every(hash),'incomplete output hashes');
  validatePrefixes({...row,tokens:predictions},row.promptTokens);
  if(!forced&&row!==source) same(freeTape(row),tape,'free generation used a different tape');
  const guesses=forced?checkReplay(row,tape,digest):row.steps.map(s=>s.proposals);
  const backend=row.coordinator?.backend??'vulkan'; // Older reports predate CUDA coordinators.
  const info={kind:row.kind,linkFormat,returnMode:returnMode??null,targetBackend:backend,legacyCoordinator:!row.coordinator,
    draftKernels:row.coordinator?.draftKernels??null,
    draftEvidence:!forced?'free generation':guesses?'shadow proposals':'target only, no shadow predictions',
    proposalCount:guesses?.reduce((n,g)=>n+g.length,0)??null};
  return {info,predictions,hashes:row.logitHashes,prefixes:row.prefixes,guesses};
}

function diff(a,b,field) {
  let matching=0,firstMismatch=null;
  for(const [i,x] of a.entries()) {
    if(field===undefined?x===b[i]:x[field]===b[i][field]) matching++;
    else firstMismatch??=field===undefined?i+1:x[0];
  }
  return {compared:a.length,matching,firstMismatch};
}

function compare(a,b) {
  assert.equal(a.info.linkFormat,b.info.linkFormat,'different linkFormat');
  if(a.info.returnMode!==null&&b.info.returnMode!==null)
    assert.equal(a.info.returnMode,b.info.returnMode,'different returnMode');
  let proposals=null;
  if(a.guesses&&b.guesses) {
    let matching=0,firstMismatch=null;
    for(const [i,left] of a.guesses.entries()) {
      const right=b.guesses[i];
      let j=0;
      while(j<left.length&&left[j]===right[j]) j++;
      if(j===left.length&&j===right.length) matching++;
      else firstMismatch??={batch:i+1,proposal:j+1};
    }
    proposals={batches:a.guesses.length,matching,firstMismatch};
  }
  return {sameTargetBackend:a.info.targetBackend===b.info.targetBackend,
    promptHashes:diff(a.prefixes,b.prefixes,2),promptChoices:diff(a.prefixes,b.prefixes,1),
    outputHashes:diff(a.hashes,b.hashes),outputTokens:diff(a.predictions,b.predictions),proposals};
}

export function compareReplays(source,a,b) {
  assert.equal(a.kind,replay,'A must be a prefix replay');
  const tape=freeTape(source),model=targetByHash(tape.modelSha256);
  assert.equal(tape.headSha256,model.head.sha256,'model head');
  assert.ok(hash(tape.promptSha256),'prompt hash');
  const layout=gpuLayout(tape.layerCounts.length-1,model.id,tape.layerCounts);
  assert.equal(source.workers.length,layout.length,'worker count');
  for(const [index,{segments,blocks}] of layout.entries()) {
    const g=source.coverage[index],w=source.workers[index];
    assert.equal(g.index,index,'coverage index');
    assert.equal(g.site,index?'linux':'windows','coverage site');
    for(const key of ['index','site','device']) assert.equal(w[key],g[key],'worker '+key);
    same(g.blocks,blocks,'routed block order');
    same(g.segments,segments,'segment indices');
    assert.equal(g.calls,Math.ceil(source.promptTokens/source.prefillRows)+tape.batches.length,'worker calls');
  }
  const prefixSha256=createHash('sha256').update(JSON.stringify(tape.prefix)).digest('hex');
  const read=row=>inspect(row,source,tape,prefixSha256);
  const ref=read(source),left=read(a);
  const runs={source:ref.info,A:left.info},comparisons={'source:A':compare(ref,left)};
  if(b!==undefined) {
    const right=read(b);
    runs.B=right.info;
    comparisons['source:B']=compare(ref,right);
    comparisons['A:B']=compare(left,right);
  }
  return {prefixSha256,layerCounts:tape.layerCounts,batches:tape.batches.length,
    positions:'one-based input or output token positions, batch and proposal numbers',runs,comparisons};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const files=process.argv.slice(2);
  if(files.length<2||files.length>3) throw Error('Usage: node tools/cuda-lab/replay-compare.mjs SOURCE_FREE_JSON REPLAY_A_JSON [REPLAY_B_JSON]');
  const rows=await Promise.all(files.map(async file=>JSON.parse(await readFile(file,'utf8'))));
  console.log(JSON.stringify(compareReplays(...rows),null,2));
}
