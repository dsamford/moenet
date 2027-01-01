import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {compare} from './local-prefill.mjs';

function example(backend,wide=false,family='nano') {
  const end=family==='nano'?40:52;
  const width=wide?256:16, device={backend,index:0,product:'card'};
  const hash='f'.repeat(64);
  const request={plan:{family,capacity:262144,shards:[{sha256:hash}],
    stages:[{device,first:0,end}]},prompt:'sensitive prompt',return_completion:true,cap:2};
  if(!wide) request.plan.tile=width;
  const log=['rust_gpu,'+backend+',0,card','native_rust_segment,0,'+(end-1)+',dispatches,789,device_bytes,456',
    'expert_residency,block,3,slots,128,waves,2,hits,1,misses,3,upload_bytes,96',
    ...(wide?['prompt_rows,256,automatic']:[])].join('\n');
  const n=131072;
  const timed={family,coordinatorRows:width,batchRows:width,batchRowsAutomatic:wide,pipeline:1,
    capacity:262144,prompt_tokens:n,cap:2,generated:2,eog:false,last_input_exclusive:n+1,
    completion:{ids:[0,0],text:'private',valid_utf8:true},
    token_sha256:createHash('sha256').update(Buffer.alloc(8)).digest('hex'),
    device_bytes:[456],setup_ms:10,prefill_ms:8192,ttft_ns:8202e6,decode_ns:20e6};
  const checked={...timed,decode_logits_sha256:hash,
    prefixes:Array.from({length:n/64},(_,i)=>[(i+1)*64,0,hash])};
  timed.prefill_tiles_ns=Array.from({length:n/width},(_,i)=>[i*width,width,10e6+i*width*62500,width*62500]);
  return {request,timedRequest:structuredClone(request),checked,checkedLog:log,timed,timedLog:log};
}

test('separate timing and parity for each native placement at 128K',()=>{
  for(const backend of ['cuda','hip','intel']){
    const runs=[example(backend),example(backend,backend!=='intel')];
    const out=compare(runs);
    assert.equal(out[1].expertUploads,96);
    assert.equal(out[0].tileWindows.length,8);
    assert.equal(out[1].tileWindows[7].first,114688);
    assert.equal(out[0].tileWindows[7].tileTokensPerSec,16000);
    assert.equal(out[1].decodeTPS,50);
    assert(!JSON.stringify(out).includes('private'));
    assert(!JSON.stringify(out).includes('sensitive'));
  }
  const older=example('hip',false,'flash');
  delete older.timed.prefill_tiles_ns;
  assert.equal(compare([older,older])[1].tileWindows,null);
});

test('reject changes to the workload, timing, execution or exact output',()=>{
  for(const corrupt of [
    r=>r.request.prompt='other',
    r=>r.timedRequest.plan.stages[0].device.backend='hip',
    r=>r.checked.prefixes[800][2]='a'.repeat(64),
    r=>r.timed.decode_logits_sha256=r.checked.decode_logits_sha256,
    r=>r.timed.prefill_tiles_ns[5][0]++,
    r=>r.timed.prefill_tiles_ns.pop(),
    r=>r.timed.completion.ids=[3,4],
    r=>r.timedLog=r.timedLog.replace('bytes,96','bytes,99'),
    r=>r.timedLog=r.timedLog.replace('0,39','0,37'),
    r=>r.timedLog+='\nkernel_fusion,Off',
    r=>r.checked.batchRowsAutomatic=false,
    r=>r.checked.decode_logits_sha256='a'.repeat(64),
  ]) {
    const second=example('cuda',true);
    corrupt(second);
    assert.throws(()=>compare([example('cuda'),second]));
  }
});
