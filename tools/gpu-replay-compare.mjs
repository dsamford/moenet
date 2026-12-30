// Crossover of two serial target replays. Each label names the source
// schedule before and after a common boundary, in committed input rows.
// No discarded send-ahead batch is run by a forced-prefix replay.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual,parseArgs} from 'node:util';
import {makeReplay} from '../runtime/wan/gpu-experiment.mjs';
import {gpuLayout,targetByHash} from '../runtime/wan/gpu-model.mjs';
import {phaseFormats} from '../runtime/wan/link-format.mjs';
import {validatePrefixes} from './native-long.mjs';

const token=t=>Number.isInteger(t)&&t>=0&&t<262144;
const hash=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
const same=(a,b,msg)=>assert.ok(isDeepStrictEqual(a,b),msg);
const labels=['FF','AA','FA','AF'];

function verifyRoute(row,base,layout,expectedCalls) {
  assert.equal(row.strictGpu,true,'strict GPU report required');
  for(const key of ['modelSha256','headSha256','promptSha256','promptTokens','context','prefillRows','pipeline',
    'linkFormat','returnMode','workers','coordinator','prefixes'])
    same(row[key],base[key],'different '+key);
  assert.equal(row.coverage.length,layout.length,'worker count');
  if(row.placement) same(row.placement.layerCounts,layout.map(x=>x.blocks.length),'placement');
  for(const [i,{segments,blocks}] of layout.entries()) {
    const c=row.coverage[i],w=row.workers[i];
    assert.equal(c.index,i,'coverage index');
    assert.equal(c.site,i?'linux':'windows','worker site');
    for(const key of ['site','device','index']) assert.equal(c[key],w[key],'worker '+key);
    same(c.blocks,blocks,'layer order');
    same(c.segments,segments,'segment grouping');
    assert.equal(c.calls,expectedCalls,'worker calls');
  }
  const tokens=row.predictions??row.tokens;
  assert.ok(Array.isArray(tokens)&&tokens.every(token)&&Array.isArray(row.logitHashes)&&
    row.logitHashes.length===tokens.length&&row.logitHashes.every(hash),'invalid output evidence');
  validatePrefixes({...row,tokens},row.promptTokens);
}

function verifyReplay(row,tape,digest) {
  const {diagnostic:d,predictions:p}=row,n=tape.prefix.length;
  assert.equal(row.kind,'moenet-prefix-replay-v1','expected prefix replay');
  assert.equal(p.length,n+1,'prediction count');
  assert.equal(d.prefixLength,n,'prefix length');
  assert.equal(d.prefixSha256,digest,'forced prefix hash');
  same(d.batches,tape.batches,'different target rows or retained boundaries');
  const mismatch=tape.prefix.findIndex((t,i)=>t!==p[i]);
  assert.equal(d.firstMismatch,mismatch<0?null:mismatch+1,'prefix mismatch evidence');
  assert.equal(d.ranking.length,n,'missing target ranking');
  for(const [i,entry] of d.ranking.entries()) {
    const [winner,x,second,y]=entry;
    assert.ok(entry.length===4&&winner===p[i+1]&&token(second)&&second!==winner&&
      Number.isFinite(x)&&Number.isFinite(y)&&x>=y,'invalid ranking at token '+(i+2));
  }
  same(d.finalRow,d.ranking.at(-1),'inconsistent final ranking');
  const [winner,score,runnerUp,secondScore]=d.finalRow;
  return {winner,score,runnerUp,secondScore,margin:score-secondScore,
    widths:d.batches.map(b=>b.rows.length),kept:d.batches.map(b=>b.keep),firstMismatch:d.firstMismatch};
}

function differences(a,b) {
  let first=null,matches=0;
  for(const [i,t] of a.entries()) {
    if(t===b[i]) matches++;
    else first??=i+1;
  }
  return {matches,first};
}

function compare(a,b) {
  const tokens=differences(a.predictions,b.predictions??b.tokens);
  const hashes=differences(a.logitHashes,b.logitHashes);
  return {tokens,hashes,identical:tokens.first===null&&hashes.first===null};
}

export function compareCrossover(fixed,ahead,runs,splitAt) {
  const n=runs.FF.diagnostic.prefixLength;
  assert.ok(Number.isInteger(splitAt)&&splitAt>0&&splitAt<n,'expected an interior split in committed rows');
  assert.ok(fixed.draftMode==='fixed'&&!fixed.sendAhead&&ahead.sendAhead,'expected fixed and send-ahead sources');
  const model=targetByHash(fixed.modelSha256);
  assert.equal(fixed.headSha256,model.head.sha256,'wrong head');
  assert.ok(hash(fixed.promptSha256),'invalid prompt hash');
  assert.ok(['head','full'].includes(fixed.returnMode)&&typeof fixed.linkFormat==='string','missing transport');
  phaseFormats(fixed.linkFormat);
  const counts=fixed.coverage.map(c=>c.blocks.length);
  const layout=gpuLayout(fixed.workers.length-1,model.id,counts);
  const prefill=Math.ceil(fixed.promptTokens/fixed.prefillRows);
  const sources={F:fixed,A:ahead};
  for(const s of Object.values(sources)) {
    assert.equal(s.generatedTokens,s.tokens.length,'generation length');
    verifyRoute(s,fixed,layout,prefill+s.steps.length+(s.sendAhead?.discarded??0));
  }
  const digest=createHash('sha256').update(JSON.stringify(fixed.tokens.slice(0,n))).digest('hex');
  const decisions={};
  for(const label of labels) {
    const tape=makeReplay(sources[label[0]],sources[label[1]],n,undefined,splitAt);
    const r=runs[label];
    verifyRoute(r,fixed,layout,prefill+tape.batches.length);
    decisions[label]=verifyReplay(r,tape,digest);
  }
  // firstMismatch describes the forced inputs only. Include the next
  // prediction and all of its logits in both control comparisons.
  const controls={FF:compare(runs.FF,fixed),AA:compare(runs.AA,ahead)};
  const comparisons={};
  for(const [a,b] of [['FF','AA'],['FF','FA'],['AF','AA'],['FF','AF'],['FA','AA']])
    comparisons[a+'-'+b]=compare(runs[a],runs[b]);
  return {prefixLength:n,prefixSha256:digest,splitAt,decisionToken:n+1,layerCounts:counts,
    linkFormat:fixed.linkFormat,positions:'one-based output tokens, null if no difference',
    controlsMatch:controls.FF.identical&&controls.AA.identical,controls,decisions,comparisons};
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const {values,positionals}=parseArgs({options:{'split-at':{type:'string'}},allowPositionals:true});
  if(positionals.length!==6||!values['split-at'])
    throw Error('Usage: node tools/gpu-replay-compare.mjs --split-at N FIXED AHEAD FF AA FA AF');
  const [fixed,ahead,...replays]=await Promise.all(positionals.map(async file=>JSON.parse(await readFile(file,'utf8'))));
  const runs=Object.fromEntries(labels.map((k,i)=>[k,replays[i]]));
  const result=compareCrossover(fixed,ahead,runs,Number(values['split-at']));
  console.log(JSON.stringify(result,null,2));
  if(!result.controlsMatch) process.exitCode=1;
}
