import assert from 'node:assert/strict';
import test from 'node:test';
import {audit} from './round-audit.mjs';

function example() {
  const hash = 'f'.repeat(64);
  const request = {prompt:'test',cap:4,plan:{family:'nano',tile:16,shards:[{sha256:hash}],
    stages:[{first:0,end:1,device:{backend:'hip'},helpers:[{
      device:{backend:'hip'},tensor_parallel:true,transfer:'peer'}]}]},
    draft:{depth:3,dflash2:'/draft'}};
  const result = {family:'nano',capacity:4096,prompt_tokens:64,batchRows:16,generated:4,cap:4,eog:false,
    last_input_exclusive:67,token_sha256:hash,decode_logits_sha256:hash,prefixes:[[64,11,hash]],
    speculation:{drafter:'dflash2',depth:3,accepted:1,guesses:2,rewound:1,rounds:2}};
  const log='column_parallel,block,0,helper,0,matrices,3,calls,9,peer_bytes,10240,staged_bytes,0';
  return {request,result,log};
}
test('decoded prefix and column-parallel proof must cover every block',()=>{
  const {request,result,log}=example();
  assert.equal(audit(request,result,log).generated,4);
  for (const bad of ['',log+'\n'+log, log.replace('staged_bytes,0','staged_bytes,32'),log.replace('calls,9','calls,0')]){
    assert.throws(()=>audit(request,result,bad));
  }
  result.speculation.rewound=0;
  assert.throws(()=>audit(request,result,log));
});
test('HIP requires opt-in on each separate stage, expert and column link',()=>{
  const {request,result,log}=example();
  const helper=request.plan.stages[0].helpers[0];
  const inbound={first:1,end:3,device:{backend:'hip'}};
  request.plan.stages.push(inbound);
  helper.blocks={0:[1,2]};
  const relay='stage_exchange,first,1,peer_bytes,1024,staged_bytes,0';
  const expert='expert_exchange,block,0,helper,0,tiles,1,peer_bytes,1024,staged_bytes,0,product_bytes_saved,0';
  const peer=[log,expert,relay];
  const staged=peer.map(s=>s.replace(/peer_bytes,(\d+),staged_bytes,0/,'peer_bytes,0,staged_bytes,$1'));
  const check=lines=>audit(request,result,lines.join('\n'));
  for(const mode of [undefined,'auto','staged']){
    helper.transfer=inbound.transfer=mode;
    check(staged);
    for(const i of [0,1,2]){
      assert.throws(()=>check(staged.with(i,peer[i])),/unexpected direct/);
      assert.throws(()=>check(staged.toSpliced(i,1)));
    }
  }
  helper.transfer='peer';
  check(peer.with(2,staged[2]));
  assert.throws(()=>check(peer),/unexpected direct/);
  inbound.transfer='peer';
  check(peer);
  assert.throws(()=>check(staged),/unexpected host staging/);
});
test('accept the matching EOG only on a genuine target stop',()=>{
  const {request,result,log}=example();
  result.speculation.accepted++;
  assert.throws(()=>audit(request,result,log));
  result.eog=true;
  audit(request,result,log);
  result.decode_logits_sha256=undefined;
  assert.throws(()=>audit(request,result,log));
});
test('private completions must be requested and match the emitted token hash',()=>{
  const {request,result,log}=example();
  result.completion={ids:[1,2,3,4],text:'private answer',valid_utf8:true};
  result.token_sha256='cf97adeedb59e05bfd73a2b4c2a8885708c4f4f70c84c64b27120e72ab733b72';
  assert.throws(()=>audit(request,result,log));
  request.return_completion=true;
  const publicReport=JSON.stringify(audit(request,result,log));
  assert(!publicReport.includes('private answer'));
  result.completion.ids[2]=4;
  assert.throws(()=>audit(request,result,log),/generated stream/);
  delete result.completion;
  assert.throws(()=>audit(request,result,log));
});

test('remote taps, rollback and local matrix evidence must partition the target',()=>{
  const {request,result,log}=example();
  request.plan.stages[0].end=5;
  request.remote=[{first:3,end:5}];
  const lines=[0,1,2].map(n=>log.replace('block,0','block,'+n)).join('\n');
  const r={first:3,end:5,tap_mask:1,frames:6,rows:68,retained:67,rewound:1,discarded:0,
           feature_bytes:68*3072*4,depth:1};
  assert.throws(()=>audit(request,result,lines));
  result.remote=[r];
  audit(request,result,lines);
  assert.throws(()=>audit(request,result,lines+'\n'+log.replace('block,0','block,3')));
  for(const bad of [{tap_mask:5},{frames:1},{depth:8},{feature_bytes:0},{retained:68},{discarded:1},{end:7}]){
    assert.throws(()=>audit(request,{...result,remote:[{...r,...bad}]},lines));
  }
});

test('residual-only controls require a matching admission and no DFlash2',()=>{
  const {request,result,log}=example();
  request.plan.stages[0].end=5;
  request.remote=[{first:3,end:5,residual_only:true}];
  const lines=[0,1,2].map(n=>log.replace('block,0','block,'+n)).join('\n');
  const r={first:3,end:5,tap_mask:0,frames:6,rows:68,retained:67,rewound:1,discarded:0,
           feature_bytes:0,depth:1,residual_only:true};
  result.remote=[r];
  assert.throws(()=>audit(request,result,lines),/trained readouts/);
  request.draft={strategy:'mtp',depth:3};
  result.speculation.drafter='mtp';
  audit(request,result,lines);
  delete request.draft;
  delete result.speculation;
  Object.assign(r,{rows:67,rewound:0,frames:7});
  audit(request,result,lines);
  for(const bad of [{tap_mask:1},{feature_bytes:12288},{residual_only:false},{residual_only:undefined}]){
    assert.throws(()=>audit(request,{...result,remote:[{...r,...bad}]},lines));
  }
  request.remote[0].residual_only=false;
  assert.throws(()=>audit(request,result,lines),/readout mode/);
});

test('INT8 accounting includes rejected rows and pins both formats independently',()=>{
  const {request,result,log}=example();
  request.plan.stages[0].end=5;
  request.remote=[{first:3,end:5,network:'wan'}];
  const lines=[0,1,2].map(n=>log.replace('block,0','block,'+n)).join('\n');
  const r={first:3,end:5,tap_mask:1,frames:6,rows:68,retained:67,rewound:1,discarded:0,
           feature_bytes:68*3456,depth:1,feature_format:'int8',link_format:'int8',residual_bytes_each_way:68*10368};
  result.remote=[r];
  audit(request,result,lines);
  for(const bad of [{feature_bytes:67*3456},{link_format:'float32'},{feature_format:undefined},
    {residual_bytes_each_way:undefined},{residual_bytes_each_way:67*10368}]){
    assert.throws(()=>audit(request,{...result,remote:[{...r,...bad}]},lines));
  }
  request.remote[0].link_format='float32';
  assert.throws(()=>audit(request,result,lines));
  Object.assign(r,{link_format:'float32',residual_bytes_each_way:68*36864});
  audit(request,result,lines);
});

test('Flash budgets all three residual streams with WAN defaults and an exact override',()=>{
  const {request,result}=example();
  const plan=request.plan;
  result.family=plan.family='flash';
  plan.stages=[{first:0,end:52,device:{backend:'cuda'}}];
  plan.shards=Array(3).fill(plan.shards[0]);
  result.batchRows=plan.tile=256;
  request.draft={strategy:'mtp',depth:3};
  result.speculation.drafter='mtp';
  request.remote=[{first:3,end:50,network:'wan',residual_only:true}];
  const r={first:3,end:50,tap_mask:0,frames:6,rows:68,retained:67,rewound:1,discarded:0,depth:1,
    residual_only:true,feature_bytes:0,link_format:'int8',residual_bytes_each_way:68*19008};
  result.remote=[r];
  audit(request,result,'');
  r.tile=64;
  result.coordinatorRows=256;
  const q={first:3,end:50,frame_rows:16,worker_tile_rows:64,effective_tile_rows:64,window_frames:1,
    tile_window_frames:4,attention:'exact',link_format:'int8',feature_format:'float32',residual_only:true};
  result.remote_prompt=[q];
  audit(request,result,'');
  for(const bad of [{attention:'precise'},{tile_window_frames:1},{effective_tile_rows:256},{frame_rows:64}])
    assert.throws(()=>audit(request,{...result,remote_prompt:[{...q,...bad}]},''));
  for(const bad of [{residual_bytes_each_way:68*10368},{feature_bytes:1},{tap_mask:1},{residual_only:false},
    {residual_bytes_each_way:undefined}])assert.throws(()=>audit(request,{...result,remote:[{...r,...bad}]},''));
  request.remote[0].link_format='float32';
  assert.throws(()=>audit(request,result,''));
  Object.assign(r,{link_format:'float32',residual_bytes_each_way:68*67584});
  q.link_format='float32';
  audit(request,result,'');
  request.remote[0]={first:3,end:50,residual_only:true};
  audit(request,result,'');
  plan.shards.pop();
  assert.throws(()=>audit(request,result,''));
});
