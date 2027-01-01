import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {test} from 'node:test';
import {qualify} from './cuda-prefill.mjs';

const digest = 'f'.repeat(64);
const card = {backend:'cuda',index:0,pci:'0000:01:00.0',product:'NVIDIA GeForce RTX 5090',budget_mib:23000};
const ids = [3,7,1,12];
const token = createHash('sha256').update(Buffer.from(ids.flatMap(id=>[id,0,0,0]))).digest('hex');

function run(mode,tile) {
  const width = tile ?? 512;
  const plan = {family:'nano',shards:[{file:'private.gguf',sha256:digest}],logits:true,tokens:[],
    stages:[{first:0,end:40,device:{...card},expert_slots:128}],capacity:8192};
  if (tile) plan.tile = tile;
  const request = {prompt:'private prompt',cap:4,return_completion:true,plan};
  // A last partial tile produces an additional absolute checkpoint.
  const result = {family:'nano',batchRows:width,batchRowsAutomatic:!tile,coordinatorRows:width,pipeline:1,
    prompt_tokens:513,generated:4,cap:4,eog:false,last_input_exclusive:516,capacity:8192,device_bytes:[2048],
    token_sha256:token,decode_logits_sha256:digest,completion:{ids:[...ids],text:'private output',valid_utf8:true},
    prefixes:Array.from({length:9},(_,i)=>[Math.min(64*(i+1),513),3,digest])};
  const log = ['generation_allocations,[2048]','cuda_image,sm_120,cubin','native_policy,auto,sm_120,matrix',
    'kernel_fusion,Decode','matrix_path,cuda-imma-s8,64,128','rust_gpu,cuda,0,'+card.product];
  if (!tile) log.unshift('prompt_rows,512,automatic');
  if (mode !== 'target') {
    request.draft = {device:{...card,budget_mib:4800},depth:3,
      ...(mode==='mtp'?{checkpoint:'private-mtp'}:{dflash2:'private-dflash'})};
    result.speculation = {drafter:mode,depth:3,rounds:2,accepted:1,guesses:2,rewound:1,
      draft_device_bytes_upper_bound:1024};
    log.push('rust_gpu,cuda,0,'+card.product,mode==='mtp'
      ? 'native_draft,block,40,device_bytes,1024'
      : 'native_draft,dflash2,device_bytes_upper_bound,1024,confirmed_window,2048');
    if (mode==='mtp' && width>16) log.push(`draft_prefill,rows,${width},frame,16`);
  }
  log.push('native_rust_segment,0,39,dispatches,99,device_bytes,512');
  return {request,result,log:log.join('\r\n')};
}

const suite = () => ['target','dflash2','mtp'].flatMap(m=>[16,256,512,undefined].map(w=>run(m,w)));
function reject(change, pattern) {
  const runs = suite();
  change(runs);
  assert.throws(()=>qualify(runs),pattern);
}

test('all local widths, clean older controls, repeats and non-multiple tails',()=>{
  const runs = suite();
  delete runs[0].result.batchRowsAutomatic;
  runs.push(run('target',16),run('dflash2',64),run('mtp',128));
  const report = qualify(runs.reverse());
  assert.equal(report.cases.length,15);
  assert.equal(report.checkpoints,9);
  assert.equal(report.cases.filter(x=>x.auto).length,3);
  assert.equal(report.cases.find(x=>x.mode==='mtp').counters.rewound,1);
  assert(!JSON.stringify(report).includes('private'));
});

test('require all twelve arms and distinguish auto from explicit or coordinator-only width',()=>{
  for (let i=0;i<12;i++) reject(r=>r.splice(i,1),/missing/);
  reject(r=>r[3].result.batchRowsAutomatic=false,/automatic/);
  reject(r=>r[3].result.batchRows=256,/width/);
  reject(r=>r[2].result.coordinatorRows=16,/coordinator-only/);
  reject(r=>r[2].request.pipeline=16,/local generate/);
  reject(r=>r[7].log=r[7].log.replace('512,automatic','256,automatic'));
  reject(r=>r[11].log=r[11].log.replace('512,frame','256,frame'));
  reject(r=>r[11].log+='\nprompt_rows_refused,512,too large',/refusal/);
  reject(r=>r[2].result.prompt_tokens=511,/shorter/);
});

test('check actual tile boundaries and monotonic clocks including a one-row tail',()=>{
  const set = rows => Object.assign(rows[3].result,{
    setup_ms:1,ttft_ns:3000000,prefill_tiles_ns:[[0,512,1000000,1000000],[512,1,2000001,9]]
  });
  const rows=suite();
  set(rows);
  qualify(rows);
  reject(r=>set(r).prefill_tiles_ns.pop(),/missing prefill tiles/);
  reject(r=>set(r).prefill_tiles_ns[0][1]=256,/wrong prefill tile/);
  reject(r=>set(r).prefill_tiles_ns[1][0]--,/wrong prefill tile/);
  reject(r=>set(r).prefill_tiles_ns[1][2]=1900000,/invalid prefill timing/);
  reject(r=>set(r).prefill_tiles_ns[1][3]=2000000,/invalid prefill timing/);
});

test('reject mismatched hardware, placement, inputs and pins',()=>{
  reject(r=>r[2].request.prompt+='!',/unmatched target/);
  reject(r=>r[2].request.plan.shards[0].sha256='0'.repeat(64),/unmatched target/);
  reject(r=>r[6].request.draft.dflash2='other',/unmatched draft/);
  reject(r=>r[8].request.draft.checkpoint='other',/unmatched draft/);
  reject(r=>r[5].request.draft.device.index=1,/target card/);
  reject(r=>r[1].request.plan.stages[0].end=39,/complete Nano/);
  reject(r=>r[1].request.plan.stages[0].expert_slots=192,/unmatched target/);
  reject(r=>r[1].log=r[1].log.replace('0,39,dispatches','0,38,dispatches'));
  reject(r=>r[1].log=r[1].log.replace('kernel_fusion,Decode','kernel_fusion,Off'),/different CUDA/);
  reject(r=>r[1].log=r[1].log.replace('[2048]','[4096]'));
});

test('require every prefix, first pick, retained logits, emitted IDs and exact rollback accounting',()=>{
  reject(r=>r[3].result.prefixes[1][2]='e'.repeat(64),/logit mismatch/);
  reject(r=>r[3].result.prefixes.pop());
  reject(r=>r[6].result.prefixes.at(-1)[1]++,/first pick/);
  reject(r=>r[4].result.completion.ids[2]++,/generated stream/);
  reject(r=>r[6].result.decode_logits_sha256='e'.repeat(64),/logit mismatch/);
  reject(r=>r[7].result.speculation.rewound=0);
  reject(r=>r[11].result.speculation.guesses=0);
});
