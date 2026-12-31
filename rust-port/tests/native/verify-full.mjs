// Cross-device check using public input metadata and digests only.
// A trace is evidence from a trusted comparator. It does not carry the
// actual residuals. The complete binary32 logits are checked independently.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {summarize} from './compare-full.mjs';
import {pins} from './full-case.mjs';

function read(file){
  return readFileSync(file,'utf8').replace(/^\uFEFF/,'');
}
const baseline=JSON.parse(read(new URL('./full-vectors.json',import.meta.url)));

export function verifyVectors(trace,spec){
  assert(['nano','flash'].includes(spec.family),'Unknown family');
  const ref=baseline[spec.family],n=spec.family==='nano'?1:3;
  assert.equal(spec.prompt,baseline.prompt,'Use the exact full-case prompt');
  assert.deepEqual(spec.shards.map(s=>s.sha256),pins(n).map(s=>s.sha256),'Wrong checkpoints');
  assert.deepEqual(trace[n].tokens,baseline.tokens,'Tokenization differs from RTX 5090');
  const records=trace.slice(n+1,-1);
  assert.equal(records.length,ref.blocks.length,'Incomplete block series');
  for(const [i,digest] of ref.blocks.entries()){
    assert.equal(records[i].block,i);
    assert.equal(records[i].digest,digest,`${spec.family} first residual mismatch at block ${i}`);
  }
  assert.equal(trace.at(-1).logits_sha256,ref.logits,'Final logits differ from RTX 5090');
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [plan,file,output]=process.argv.slice(2);
  assert(plan&&file&&output,'Expected CASE.json TRACE.jsonl LOGITS.f32');
  const spec=JSON.parse(read(plan));
  const trace=read(file).trim().split(/\r?\n/).map(line=>JSON.parse(line));
  const result=summarize(trace,spec,readFileSync(output));
  verifyVectors(trace,spec);
  console.log(JSON.stringify({control:baseline.device,family:spec.family,blocks:result.end.verified_blocks,
    logits:result.end.logits,meanNll:result.meanNll,exact:true}));
}
