// Offline audit of matching greedy runs from dflash2-card-link.mjs. Refuse
// to compare different drafters, targets, prompts, caps or hardware plans.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {audit} from './round-audit.mjs';

const [template,...args]=process.argv.slice(2);
assert(template && args.length===6,'Give REQUEST and three SITE RESULTS pairs for FP32, INT8 features, and full INT8');
const text=file=>readFileSync(file,'utf8').replace(/^\uFEFF/,'');
const hash=file=>createHash('sha256').update(readFileSync(file)).digest('hex');
const request=JSON.parse(text(template));
assert(!request.sampling && request.return_completion && request.draft?.dflash2);
const formats=[['float32','float32'],['float32','int8'],['int8','int8']];
let control;
const rows=formats.map(([residual,features],i)=>{
  const path=args[2*i],dir=args[2*i+1];
  const site=JSON.parse(text(path));
  const {network,link_format,feature_format,...common}=site;
  const s=JSON.parse(text(join(dir,'summary.json')));
  const r=JSON.parse(text(join(dir,'result.json')));
  assert.equal(s.request,hash(template));
  assert.equal(s.admission,hash(path));
  const peer={first:site.stage.first,end:site.stage.end,network,link_format,feature_format};
  const result=audit({...request,remote:[peer]},r,text(join(dir,'coordinator.log')));
  assert.equal(result.tokenSha,s.tokenSha);
  assert.equal(result.logitSha,s.logitSha);
  const l=r.remote[0];
  assert.deepEqual(l,s.link);
  assert.deepEqual(s.speculation,r.speculation);
  assert.equal(l.link_format,residual);
  assert.equal(l.feature_format,features);
  assert.equal(l.tap_mask,15);
  assert(l.rewound>0,'Use a prompt that exercises rollback');
  const setup=JSON.stringify([common,s.worker,s.transport]);
  control??={setup,result,ids:r.completion.ids};
  assert(setup===control.setup,'unmatched worker or admission');
  const samePrefix=JSON.stringify(result.prefixes)===JSON.stringify(control.result.prefixes);
  const sameLogits=result.logitSha===control.result.logitSha;
  const sameTokens=result.tokenSha===control.result.tokenSha;
  if(residual==='float32')assert(samePrefix && sameLogits && sameTokens,
    'Changing draft features alone altered the target');
  const diff=r.completion.ids.findIndex((t,j)=>t!==control.ids[j]);
  const firstDifferent=diff>=0?diff:r.generated===control.ids.length?null:r.generated;
  const payload=l.feature_bytes+2*l.residual_bytes_each_way;
  assert.equal(payload/l.rows,[122880,87552,34560][i]);
  return {residual,features,rows:l.rows,frames:l.frames,payload,perRow:payload/l.rows,
    accepted:r.speculation.accepted,guesses:r.speculation.guesses,rewound:l.rewound,
    samePrefix,sameLogits,sameTokens,firstDifferentZeroBased:firstDifferent};
});
console.log(JSON.stringify(rows,null,2));
