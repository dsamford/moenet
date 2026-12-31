import assert from 'node:assert/strict';
import test from 'node:test';
import {dispatched} from './native/compare-full.mjs';
import {loadBreakdown} from './native/bench-report.mjs';
import {pairedLoad} from './native/paired-load.mjs';

function run(reverse){
  const spec={family:'nano',shards:[{file:'private'}],path:'matrix',
    reference:{arch:'sm_120',path:'matrix',product:'A',index:0}};
  if(reverse)spec.reverse_load=true;
  const summary={family:'nano',runner:'same',reference:'fixed',verifiedBlocks:5,qualified:true,
    logitsSha256:'exact',reverseLoad:reverse};
  const blocks=['dense','no_ffn','routed_recurrent','routed_attention','routed_recurrent'].map((name,i)=>({
    class:name,block:i,digest:String(i),first_loader:(i%2===Number(reverse))?'rust':'fork',
    load_ns:[(i+1+(reverse?10:0))*1e6,(i+21+(reverse?10:0))*1e6],
  }));
  return {spec,summary,identity:{uuid:'private',driver:1},blocks,traceSha256:(reverse?'a':'b').repeat(64)};
}

test('complementary loads cover each block once per engine and order',()=>{
  const a=run(false),b=run(true),both=pairedLoad(a,b);
  assert.deepEqual(both.all.first.rust,{count:5,totalSeconds:0.035,medianMs:5});
  assert.deepEqual(both.all.second.rust,{count:5,totalSeconds:0.045,medianMs:11});
  assert.deepEqual(both.byClass.routed_recurrent.first.fork,{count:2,totalSeconds:0.068,medianMs:34});
  assert.deepEqual(both.byClass.routed_attention.second.fork,{count:1,totalSeconds:0.034,medianMs:34});
  assert.equal(both.routed.first.rust.count,3);
  assert.equal(loadBreakdown(b.blocks)[1].firstCount,3);
  assert(!JSON.stringify(both).includes('private'));
});

test('paired report rejects stale, incomplete, busy, changed or noncomplementary runs',()=>{
  const a=run(false);
  for(const mutate of [x=>delete x.traceSha256,x=>x.blocks.pop(),x=>x.summary.qualified=false,
    x=>x.summary.runner='other',x=>x.summary.reference='other',x=>x.identity.driver++,
    x=>x.spec.shards[0].file='changed',x=>x.spec.reverse_load=false,x=>x.blocks[0].digest='changed',
    x=>x.blocks[1].first_loader='fork',x=>x.blocks[2].class='dense',x=>x.blocks[3].load_ns[0]=0]){
    const b=run(true);mutate(b);
    assert.throws(()=>pairedLoad(a,b));
  }
});

test('worker logs must independently agree with the requested first loader',()=>{
  const spec=run(true).spec;
  const rust=['cuda_device,0,sm_120,A','rust_gpu,cuda,0,A','matrix_path,cuda-imma-s8,64,128'];
  const fork='native,cuda,sm_120,matrix,0,CUDA 13.3';
  const log=['loading_block,0',fork,...rust,'native_rust_segment,0,0,dispatches,12,device_bytes,10'].join('\r\n');
  assert.equal(dispatched(log,spec,1,true),12);
  assert.throws(()=>dispatched(log,run(false).spec,1,true));
});
