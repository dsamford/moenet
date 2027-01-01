// Compare local Nano/Flash sessions on one fixed placement, using each
// native backend's own exact control. Inputs can contain private prompts.
// Only emit counters, never paths, text, device identifiers or digests.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual as equal} from 'node:util';
import {audit} from './round-audit.mjs';

const pos = n => Number.isSafeInteger(n) && n>0;
const lines = (log,key) => log.split(/\r?\n/).filter(l=>l.startsWith(key+','));
const digest = /^[0-9a-f]{64}$/;

function placement(request, result, log) {
  const {tile,stages,family,shards}=request.plan;
  const width=result.batchRows;
  assert(['nano','flash'].includes(family) && !request.remote?.length && request.pipeline===undefined);
  assert(Array.isArray(shards) && shards.length && shards.every(s=>digest.test(s.sha256)));
  assert(pos(width) && width===result.coordinatorRows && result.pipeline===1,'unexpected coordinator width');
  const auto=tile===undefined || tile===0;
  assert((result.batchRowsAutomatic??false)===auto && (auto || width===tile),'width mismatch');
  assert(equal(lines(log,'prompt_rows'),auto?['prompt_rows,'+width+',automatic']:[]),'selection missing');
  const segments=lines(log,'native_rust_segment');
  assert(stages.length && segments.length===stages.length,'missing stage');
  const cards=lines(log,'rust_gpu');
  let first=0,dispatches=0;
  for(const stage of stages) {
    const {backend,index,product}=stage.device;
    assert(['hip','cuda','intel'].includes(backend) && stage.first===first && stage.end>first);
    assert(cards.includes(['rust_gpu',backend,index,product].join(',')),'missing expected device');
    const found=segments.filter(l=>l.startsWith(['native_rust_segment',stage.first,stage.end-1,''].join(',')));
    assert(found.length===1,'wrong segment');
    const m=/,dispatches,(\d+),device_bytes,\d+$/.exec(found[0]);
    assert(m,'missing dispatch count');
    const calls=Number(m[1]);
    assert(pos(calls)); dispatches+=calls;
    first=stage.end;
  }
  assert(first===(family==='nano'?40:52),'incomplete target');
  const usage=lines(log,'expert_residency').map(l=>{
    const m=/^expert_residency,block,(\d+),slots,(\d+),waves,(\d+),hits,(\d+),misses,(\d+),upload_bytes,(\d+)$/.exec(l);
    assert(m,'invalid expert counters');
    const [block,slots,waves,hits,misses,bytes]=m.slice(1).map(Number);
    assert([block,slots,waves,hits,misses,bytes].every(Number.isSafeInteger));
    return {block,slots,waves,hits,misses,bytes};
  });
  const keys=['native_policy','matrix_path','kernel_fusion','rust_gfx1201','rust_gfx1201_kernel','cuda_mixer16','prompt_rows_refused'];
  return {width,dispatches,usage,profile:keys.map(k=>lines(log,k))};
}

function windows(r) {
  // Bin by absolute position. A partial tile never gets prorated.
  if(!r.prefill_tiles_ns)return null;
  let at=0,until=r.setup_ms*1e6;
  const out=[];
  for (const [position,n,start,ns] of r.prefill_tiles_ns) {
    assert(position===at && n===Math.min(r.batchRows,r.prompt_tokens-at) && pos(n) &&
      pos(start) && start>=until && pos(ns) && start+ns<=r.ttft_ns,'invalid prefill trace');
    const i=Math.floor(at/16384);
    assert(at+n<=(i+1)*16384,'a tile straddles a reporting boundary');
    const w=out[i]??={first:at,rows:0,ns:0};
    w.rows+=n;w.ns+=ns;
    until=start+ns;at+=n;
  }
  assert(at===r.prompt_tokens,'incomplete prefill trace');
  return out.map(({first,rows,ns})=>({first,rows,tileTokensPerSec:rows*1e9/ns}));
}

export function compare(runs) {
  assert(runs.length>=2,'supply a control and a candidate');
  const control=runs[0];
  const fixed=request=>{const {tile,...plan}=request.plan;return {...request,plan}};
  let gold;
  return runs.map(({request,checked,checkedLog,timedRequest,timed,timedLog},i)=>{
    assert(equal(request,timedRequest),'timed request changed');
    assert(equal(fixed(request),fixed(control.request)),'changed plan, placement, draft or prompt');
    assert(request.return_completion===true && pos(request.cap));
    const a=placement(request,checked,checkedLog),b=placement(request,timed,timedLog);
    assert(a.width===b.width && equal(a.profile,b.profile),'different native path during timing');
    assert(equal(a.usage,b.usage),'different paging counters during timing');
    const run=audit({...request,plan:{...request.plan,tile:a.width}},checked,checkedLog);
    assert(run.generated===request.cap && run.promptTokens+run.generated<=checked.capacity,'incomplete workload');
    assert(run.prefixes.at(-1)[1]===checked.completion.ids[0],'first token mismatch');
    const counters=r=>['drafter','depth','guesses','accepted','rewound','rounds'].map(k=>r.speculation?.[k]);
    const identity={run,counters:counters(checked)};
    gold??=identity;
    assert(equal(identity,gold),'checkpoint, token, retained logit or draft divergence at run '+i);
    assert(!timed.prefixes && !timed.decode_logits_sha256,'audit included in timing');
    for(const k of ['family','prompt_tokens','generated','cap','capacity','eog','last_input_exclusive','token_sha256','device_bytes']){
      assert(equal(checked[k],timed[k]),'timing mismatch in '+k);
    }
    assert(equal(counters(timed),identity.counters) && equal(timed.completion?.ids,checked.completion.ids),
      'timed decisions or tokens differ');
    assert(pos(timed.prefill_ms) && pos(timed.ttft_ns) && pos(timed.decode_ns) && timed.generated>1);
    const total=k=>b.usage.length ? b.usage.reduce((s,r)=>s+r[k],0) : null;
    return {index:i,backend:request.plan.stages[0].device.backend,width:b.width,
      prompt:timed.prompt_tokens,generated:timed.generated,refusals:b.profile.at(-1).length,
      targetBytes:timed.device_bytes,draftBoundBytes:timed.speculation?.draft_device_bytes_upper_bound??0,
      setupMs:timed.setup_ms,firstTokenMs:timed.ttft_ns/1e6,dispatches:b.dispatches,
      prefillTPS:timed.prompt_tokens*1000/timed.prefill_ms,decodeTPS:(timed.generated-1)*1e9/timed.decode_ns,
      prefillPlusDecodeMs:timed.prefill_ms+timed.decode_ns/1e6,
      expertUploads:total('bytes'),expertMisses:total('misses'),tileWindows:windows(timed)};
  });
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const args=process.argv.slice(2);
  assert(args.length>=12 && !(args.length%6),'repeat AUDIT_REQUEST AUDIT_JSON AUDIT_LOG TIME_REQUEST TIME_JSON TIME_LOG');
  const read=p=>readFileSync(p,'utf8').replace(/^\uFEFF/,'');
  const runs=[];
  for(let i=0;i<args.length;i+=6){
    const [plan,a,b,time,c,d]=args.slice(i,i+6).map(read);
    runs.push({request:JSON.parse(plan),checked:JSON.parse(a),checkedLog:b,timedRequest:JSON.parse(time),timed:JSON.parse(c),timedLog:d});
  }
  console.log(JSON.stringify(compare(runs),null,2));
}
