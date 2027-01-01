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
    const asked={top_p:1,top_k:0,min_p:0,...plan.sampling},used={min_p:0,...result.sampling};
    for(const key of ['temperature','top_p','top_k','min_p']) assert.equal(Math.fround(asked[key]),Math.fround(used[key]));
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
  const planned=plan.remote??[], replies=result.remote??[];
  assert(Array.isArray(planned)&&Array.isArray(replies));
  assert.equal(replies.length,planned.length,'remote evidence missing or unexpected');
  const flash=family==='flash';
  const routes=flash?[3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49]
    :[3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37];
  const offloaded=new Set();
  let endOfLast=0;
  for(const [i,{first,end,residual_only=false,network="lan",link_format,feature_format}] of planned.entries()){
    const r=replies[i];
    assert.equal(typeof residual_only,'boolean');
    assert(['lan','wan'].includes(network));
    const wan=network==='wan';
    const link=link_format===undefined?(wan?'int8':'float32'):link_format;
    const features=feature_format===undefined?(wan&&!residual_only?'int8':'float32'):feature_format;
    assert([link,features].every(f=>f==='int8'||f==='float32'));
    assert(!(residual_only && features==='int8'));
    assert.equal(r.link_format===undefined?'float32':r.link_format,link,'wrong link format');
    assert.equal(r.feature_format===undefined?'float32':r.feature_format,features,'wrong feature format');
    assert.equal(r.residual_only===undefined?false:r.residual_only,residual_only,'wrong remote readout mode');
    assert(!residual_only || s?.drafter!=='dflash2','DFlash2 requires all trained readouts');
    assert(flash ? residual_only && shards.length===3 : family==='nano');
    assert(tile>=16 && tile<=1024 && tile%16===0 && routes.includes(first) && (end===(flash?50:38)||routes.includes(end)));
    assert(first>=endOfLast && first<end && stages.some(s=>s.first<=first && end<=s.end));
    endOfLast=end;
    assert(r.first===first && r.end===end && r.retained===result.last_input_exclusive);
    const taps=[3,12,22,32].map(b=>!residual_only && first<=b && b<end);
    const mask=taps.reduce((m,live,k)=>live ? m|(1<<k) : m,0);
    assert.equal(r.tap_mask,mask);
    assert(integer(r.depth) && r.depth<=128 && r.depth<=(plan.pipeline??128));
    if(result.remote_prompt!==undefined){
      assert.equal(result.remote_prompt.length,planned.length);
      const q=result.remote_prompt[i];
      assert.equal(q.first,first);
      assert.equal(q.end,end);
      assert.equal(q.frame_rows,16);
      assert.equal(q.window_frames,r.depth);
      assert.equal(q.worker_tile_rows,r.tile);
      assert.equal(q.effective_tile_rows,Math.min(result.coordinatorRows,...replies.map(x=>x.tile)));
      assert.equal(q.tile_window_frames,Math.max(r.depth,Math.ceil(q.effective_tile_rows/16)));
      assert.equal(q.link_format,link);
      assert.equal(q.feature_format,features);
      assert.equal(q.residual_only,residual_only);
      assert(['exact','precise'].includes(q.attention));
      assert.equal(q.attention,result.remote_prompt[0].attention);
      if(flash||link==='int8'||features==='int8')assert.equal(q.attention,'exact');
    }else assert(r.depth<=(result.pipeline??1));
    assert(integer(r.rows) && integer(r.frames) && r.frames<=r.rows && r.rows<=16*r.frames);
    assert(Number.isSafeInteger(r.rewound)&&r.rewound>=0);
    assert(Number.isSafeInteger(r.discarded)&&r.discarded>=0&&r.discarded<=7);
    assert.equal(r.rewound+r.discarded,result.speculation?.rewound??0);
    assert.equal(r.rows,r.retained+r.rewound+r.discarded);
    assert.equal(r.feature_bytes,r.rows*(features==='int8'?3456:12288)*taps.filter(Boolean).length);
    if(flash||link==='int8'||features==='int8'||r.residual_bytes_each_way!==undefined)
      assert.equal(r.residual_bytes_each_way,r.rows*(flash?5632:3072)*3*(link==='int8'?36/32:4));
    for(let b=first;b<end;b++)offloaded.add(b);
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
      if(offloaded.has(i))continue;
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
