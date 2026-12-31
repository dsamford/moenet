// Compare outputs of generate with identical requests apart from the
// drafter, GPU layout and coordinator width. Supply each matching plan.
import assert from 'node:assert/strict';
import {auditTransfer} from './transfer-audit.mjs';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
const hex = /^[0-9a-f]{64}$/;
const integer = n => Number.isSafeInteger(n) && n > 0;

export function audit(plan, result, log) {
  const {family, shards, stages, capacity, tile} = plan.plan;
  assert.equal(result.family, family);
  assert.equal(result.batchRows, tile);
  assert.equal(result.capacity, capacity ?? 4096);
  assert.equal(result.cap, plan.cap ?? result.capacity - result.prompt_tokens);
  assert(integer(result.prompt_tokens) && integer(result.generated));
  assert(result.generated <= result.cap && (result.generated === result.cap || result.eog));
  assert.equal(result.last_input_exclusive, result.generated + result.prompt_tokens - 1);
  assert.equal(typeof result.eog, 'boolean');
  assert(hex.test(result.token_sha256) && hex.test(result.decode_logits_sha256));
  const c = result.completion;
  assert.equal(c !== undefined, plan.return_completion === true);
  if (c !== undefined) {
    assert(Array.isArray(c.ids) && c.ids.length === result.generated);
    assert(typeof c.text === 'string' && typeof c.valid_utf8 === 'boolean');
    const bytes = Buffer.alloc(c.ids.length * 4);
    c.ids.forEach((id, i) => {
      assert(Number.isInteger(id) && id >= 0 && id < 262144, 'invalid completion token');
      bytes.writeUInt32LE(id, i * 4);
    });
    assert.equal(createHash('sha256').update(bytes).digest('hex'), result.token_sha256,
      'completion differs from generated stream');
  }
  assert.equal(result.prefixes.length, Math.ceil(result.prompt_tokens / 64));
  result.prefixes.forEach(([at,id,hash],i) => {
    assert.equal(at, Math.min((i + 1) * 64,result.prompt_tokens));
    assert(Number.isInteger(id) && id >= 0 && id < 262144 && hex.test(hash));
  });
  assert.equal(Boolean(plan.sampling),Boolean(result.sampling));
  if (plan.sampling) {
    for(const key of ['temperature','top_p','top_k']) assert.equal(Math.fround(plan.sampling[key]),Math.fround(result.sampling[key]));
    assert(Number.isSafeInteger(plan.sampling.seed) && plan.sampling.seed >= 0, 'use a JSON-safe integer seed for this audit');
    assert.equal(plan.sampling.seed,result.sampling.seed);
  }
  const s=result.speculation;
  assert.equal(Boolean(plan.draft),Boolean(s));
  if(s){
    const d=plan.draft;
    const kind = d.strategy && d.strategy !== 'auto' ? d.strategy : family==='nano' && d.dflash2 ? 'dflash2':'mtp';
    assert.equal(s.drafter,kind);
    assert.equal(s.depth,d.depth);
    for(const k of ['accepted','guesses','rewound','rounds']) assert(Number.isSafeInteger(s[k])&&s[k]>=0);
    assert(s.accepted<=s.guesses && s.guesses<=s.rounds*d.depth);
    assert.equal(s.rounds+s.guesses-s.rewound,result.generated-1);
    const eogMatch=s.accepted+s.rewound-s.guesses;
    assert(eogMatch===0 || (eogMatch===1 && result.eog));
  }
  const records=log.trim().split(/\r?\n/);
  const entries=records.filter(line=>line.startsWith('column_parallel,'));
  const relays=records.filter(line=>line.startsWith('stage_exchange,'));
  const experts=records.filter(line=>line.startsWith('expert_exchange,'));
  assert.equal(relays.length,stages.length-1,'missing or extra stage transfer');
  let assignments=0;
  const blocks=new Set();
  for (const [i,stage] of stages.entries()) {
    if(i>0){
      const relay=/^stage_exchange,first,(\d+),peer_bytes,(\d+),staged_bytes,(\d+)$/.exec(relays[i-1]);
      assert(relay,'malformed stage transfer');
      const [,first,peer,staged]=relay.map(Number);
      assert(first===stage.first && integer(peer+staged),'invalid stage transfer');
      auditTransfer(stages[i-1].device.backend,stage.device.backend,stage.transfer,peer,staged);
    }
    const helpers = stage.helpers ?? [];
    for(const [h,helper] of helpers.entries()){
      for(const block of Object.keys(helper.blocks??{})){
        const evidence=experts.filter(s=>s.startsWith('expert_exchange,block,'+block+',helper,'+h+','));
        assert.equal(evidence.length,1,'missing or duplicate expert transfer');
        const counters=/^expert_exchange,block,\d+,helper,\d+,tiles,(\d+),peer_bytes,(\d+),staged_bytes,(\d+),product_bytes_saved,\d+$/.exec(evidence[0]);
        assert(counters,'malformed expert transfer');
        const [,tiles,peer,staged]=counters.map(Number);
        assert.equal(tiles>0,peer+staged>0,'inconsistent expert activity');
        auditTransfer(stage.device.backend,helper.device.backend,helper.transfer,peer,staged);
        assignments++;
      }
    }
    const index=helpers.findIndex(h=>h.tensor_parallel);
    if(index<0)continue;
    for(let i=stage.first;i<stage.end;i++){
      const lines=entries.filter(x=>x.startsWith('column_parallel,block,'+i+','));
      assert.equal(lines.length,1,'missing or duplicate tensor-parallel block '+i);
      const row=/^column_parallel,block,\d+,helper,(\d+),matrices,(\d+),calls,(\d+),peer_bytes,(\d+),staged_bytes,(\d+)$/.exec(lines[0]);
      assert(row,'malformed tensor transfer');
      const [,helper,matrices,calls,direct,staged]=row.map(Number);
      assert.equal(helper,index);
      assert(integer(matrices)&&integer(calls)&&calls>=matrices&&integer(direct+staged));
      auditTransfer(stage.device.backend,helpers[index].device.backend,helpers[index].transfer,direct,staged);
      blocks.add(i);
    }
  }
  assert.equal(entries.length,blocks.size);
  assert.equal(experts.length,assignments,'unexpected expert transfer');
  return {family,shards:shards.map(x=>x.sha256),prompt:plan.prompt,cap:result.cap,
    sampling:plan.sampling,promptTokens:result.prompt_tokens,generated:result.generated,
    eog:result.eog,tokenSha:result.token_sha256,logitSha:result.decode_logits_sha256,prefixes:result.prefixes};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const args=process.argv.slice(2);
  assert(args.length>=6&&args.length%3===0,'Give PLAN RESULT LOG for the control and each candidate');
  const read=p=>readFileSync(p,'utf8').replace(/^\uFEFF/,'');
  let reference;
  for(let i=0;i<args.length;i+=3){
    const p=JSON.parse(read(args[i])),r=JSON.parse(read(args[i+1]));
    const actual=audit(p,r,read(args[i+2]));
    if(i===0){
      assert(!p.draft,'first run must be target only');
      reference=actual;
    }else{
      // Do not print the prompt or local model paths on failure.
      assert(JSON.stringify(actual)===JSON.stringify(reference),'unmatched request or output at candidate '+i/3);
    }
    console.log(JSON.stringify({index:i/3,generated:r.generated,matched:true,speculation:r.speculation}));
  }
}
