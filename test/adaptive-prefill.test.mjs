import test from 'node:test';
import assert from 'node:assert/strict';
import {checkWindow,joinScope,nativeWindow,prefillOffer,prefillWindow,readOffer} from '../runtime/wan/prefill-capacity.mjs';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {nanoDecoderTarget} from '../tools/gpu-sites.mjs';
import {pipelineDepth,lanes,orderedReader,stageLane} from '../runtime/wan/lanes.mjs';

const ample={available:64*2**30,queueMiB:2048};
for(const model of ['nano','flash']) for(const rows of [8,16]) {
  test(model+' adaptive queue at '+rows+' rows respects all endpoints and decoder',()=>{
    const local=prefillOffer(model,ample),decoder=128;
    const plan=opts=>prefillWindow({model,rows,offers:[local],local,decoder,...opts});
    assert.deepEqual(plan({}),{prefill:1,depth:decoder,maxDepth:decoder});
    assert.equal(plan({requested:12}).depth,12);
    assert.deepEqual(plan({decoder:16}),{depth:16});
    for(const config of [{},{decoder:16},{offers:[local,undefined]},{offers:[undefined],legacy:8},
      {offers:[{v:1,rows:rows*3},undefined]},{local:{v:1,rows:rows*6}}])
      assert.deepEqual(plan(config),plan({...config,requested:'auto'}));
    assert.deepEqual(plan({offers:[{v:1,rows:rows*3},undefined]}),{depth:3});
    assert.deepEqual(plan({requested:5,decoder:16}),{depth:5});
    assert.deepEqual(plan({requested:'auto',offers:[local,undefined]}),{depth:16});
    assert.deepEqual(plan({requested:'auto',offers:[undefined],legacy:8}),{depth:8});
    assert.equal(plan({offers:[local,{v:1,rows:344}]}).depth,Math.floor(344/rows));
    assert.throws(()=>plan({requested:decoder+1}),/depth/);
    const small=prefillOffer(model,{...ample,available:256*2**20});
    assert.ok(small.rows>0&&small.rows<1024);
    assert.equal(plan({local:small}).depth,Math.floor(small.rows/rows));
    assert.equal(plan({offers:[small],requested:decoder}).depth,Math.floor(small.rows/rows));
    assert.throws(()=>plan({offers:[{v:1,rows:0}]}),/memory/);
    assert.doesNotThrow(()=>checkWindow(rows,decoder,1,local));
    assert.throws(()=>checkWindow(rows,decoder,1,small),/window/);
    assert.throws(()=>checkWindow(rows,decoder,undefined,local),/window/);
    assert.throws(()=>checkWindow(rows,decoder+1,1,local),/depth/);
    assert.throws(()=>checkWindow(rows,4,2,local),/window/);
    assert.equal(plan({decoder:1024/rows}).depth,1024/rows);
    assert.deepEqual(joinScope(rows,decoder,1),rows===8?{}:{joinRows:1024,joinWaitUs:0,joinPolicy:'ready-v1/128'});
    assert.deepEqual(joinScope(rows,12,1),rows===8?{}:{joinRows:64,joinWaitUs:0,joinPolicy:'ready-v1/12'});
    assert.deepEqual(joinScope(rows,decoder,undefined),{});
  });
}
test('normal replay uses the ordinary decoder and lab tapes select their actual backend',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'prefill-replay-')),file=join(dir,'tape.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  for(const backend of ['vulkan','native-q8']) {
    await writeFile(file,JSON.stringify({labBackend:backend}));
    assert.deepEqual(await nanoDecoderTarget(true,file,'1'),{cuda:backend!=='vulkan',replayLab:true});
  }
  assert.deepEqual(await nanoDecoderTarget(true,'unused','0'),{cuda:true,replayLab:false});
  assert.deepEqual(await nanoDecoderTarget(false,'unused','1'),{cuda:false,replayLab:false});
  assert.deepEqual(await nanoDecoderTarget(true,new URL('../package.json',import.meta.url),'1'),{cuda:true,replayLab:false});
});

test('confirmed stages fill the input pipe in order while replies drain one at a time',async()=>{
  const flow=lanes(),stage=stageLane(flow,true),gate=Promise.withResolvers();
  const sent=[],seen=[];
  let reading=false;
  const read=orderedReader(async i=>{
    assert.ok(!reading);
    reading=true;
    await gate.promise;
    seen.push(i);
    reading=false;
    return i;
  });
  const jobs=Array.from({length:131},(_,i)=>stage(async()=>{
    sent.push(i);
    return read(Promise.resolve(),i);
  },i!==128));
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(sent.length,128);
  gate.resolve();
  assert.deepEqual(await Promise.all(jobs),Array.from(jobs.keys()));
  assert.deepEqual(sent,seen);
});
test('legacy stages keep one outstanding job, joined worker failures stop later work',async()=>{
  for(const joining of [true,false]) {
    const flow=lanes(),stage=stageLane(flow,joining),gate=Promise.withResolvers();
    const observed=[];
    const jobs=[0,1,2].map(i=>stage(async()=>{
      observed.push(i);
      await gate.promise;
      if(i===0) throw Error('stage stopped');
    },i<2));
    const done=Promise.allSettled(jobs);
    await new Promise(resolve=>setImmediate(resolve));
    assert.deepEqual(observed,joining?[0,1]:[0]);
    gate.resolve();
    for(const p of await done) assert.match(p.reason.message,/stage stopped/);
    assert.ok(!observed.includes(2));
  }
});
test('launch requests are bounded by guarded spare, both widths, split state and operator limit',()=>{
  for(const rowBytes of [36864,65536]) {
    const base={rows:16,depth:128,prefill:1,worker:{backend:'hip'},rowBytes,
      slackBytes:256*2**20+28*rowBytes*1024};
    const cap=(opts,env={})=>nativeWindow({...base,...opts},env).MOENET_GPU_JOIN_ROWS;
    assert.equal(cap({}),'1024');
    assert.equal(cap({depth:16}),'128');
    assert.equal(cap({slackBytes:base.slackBytes-1}),'512');
    assert.equal(cap({split:true}),undefined);
    assert.equal(cap({rows:8}),undefined);
    assert.equal(cap({prefill:undefined}),undefined);
    assert.equal(cap({},{MOENET_GPU_JOIN_ROWS:16}),undefined);
    assert.equal(cap({},{MOENET_GPU_JOIN_ROWS:4096}),'1024');
  }
});
test('queue budgets include copies at local GPUs and relayed links',()=>{
  const cap=opts=>prefillOffer('flash',{...ample,queueMiB:64,...opts}).rows;
  assert.ok(cap({cards:2})<cap({cards:1}));
  assert.ok(cap({relays:3})<cap({relays:1}));
  assert.equal(cap({available:0}),0);
  for(const queueMiB of [null,0,-1,0.3,'bad',4097]) assert.throws(()=>cap({queueMiB}),/MOENET/);
  for(const rows of [1,-16,1025,2056,NaN,'1024']) assert.throws(()=>readOffer({v:1,rows}),/window/);
  assert.equal(readOffer({v:2}),undefined);
  assert.throws(()=>pipelineDepth(17),/depth/);
});
test('native worker limits need negotiated capacity and post-placement VRAM',()=>{
  assert.deepEqual(nativeWindow({rows:8,depth:4}),{});
  const spec={rows:16,depth:64,prefill:1};
  assert.deepEqual(nativeWindow({...spec,slackBytes:12345}),{MOENET_PREFILL_WINDOW_ROWS:'1024',MOENET_PREFILL_SPARE_BYTES:'12345'});
  for(const slackBytes of [undefined,-10,NaN,Infinity]) assert.equal(nativeWindow({...spec,slackBytes}).MOENET_PREFILL_SPARE_BYTES,'0');
  assert.throws(()=>nativeWindow({...spec,depth:undefined}));
});
