import test from 'node:test';
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {layerIndex} from '../runtime/wan/layer-files.mjs';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {blockError,blockFiles,blockInput,blockLimit,blockSteps,blockTest,runBlock,testBlock} from '../runtime/wan/gpu-blocktest.mjs';
import {segmentRowBytes} from '../runtime/wan/network.mjs';

const width=segmentRowBytes/4;
// What a block could return: its input plus a change.
const outputs=(change=x=>x*.5)=>blockSteps.map(([pos,rows])=>blockInput(rows,pos+1).map(x=>x+change(x)));

test('the block test selects the assigned file and pinned digest for each layout',async()=>{
  const find=(part,layered,profile='mxfp4')=>testBlock('/m',profile,{part,layered});
  const {bytes,sha256}=layerIndex('mxfp4').layers[8];
  assert.deepEqual(find(8,true),{file:join('/m','layer-09.gguf'),block:13,layered:true,bytes,sha256});
  const [size,hash]=gpuModel('mxfp4').files[3];
  assert.deepEqual(find(2,false),{file:join('/m','segment-2.gguf'),block:20,layered:false,bytes:size,sha256:hash});
  for(const part of [undefined,-1,28]) for(const layered of [false,true])
    assert.throws(()=>find(part,layered),/Invalid block-test assignment/);
  assert.equal(find(0,false,'iq2'),undefined);
  assert.equal(await blockFiles({bin:'/none',platform:'linux'}),undefined);
});

test('one bad row, a NaN and a missing batch fail the comparison',()=>{
  const good=outputs();
  assert.equal(blockError(good,outputs()),0);
  const close=outputs(x=>x*.505);
  assert.ok(blockError(close,good)>.009&&blockError(close,good)<.011);
  const bad=outputs();
  bad[1].copyWithin(2*width,0,width);
  assert.ok(blockError(bad,good)>blockLimit);
  const nan=outputs();
  for(const index of [0,1,2,3]) {
    const before=nan[index][5];
    nan[index][5]=NaN;
    assert.ok(Number.isNaN(blockError(nan,good)));
    assert.ok(Number.isNaN(blockError(good,nan)));
    nan[index][5]=before;
  }
  assert.throws(()=>blockError(good.slice(0,3),good),/Incomplete/);
});

test('the same block runs on the named card and on the CPU reference',async()=>{
  const runs=[],card={id:'Vulkan1',name:'Some card',deviceId:'0000:02:00.0'},block={file:'/m/layer-01.gguf',block:3,layered:true};
  const run=(change)=>async r=>{runs.push(r);return outputs(runs.length%2?change:undefined);};
  assert.ok(await blockTest(card,block,{bin:'/b',platform:'linux',run:run(x=>x*.501)})<.01);
  const [gpu,cpu]=runs;
  assert.deepEqual([gpu.exe,gpu.args],[join('/b','moenet-segment'),['/m/layer-01.gguf','Vulkan1','2','3']]);
  assert.deepEqual([gpu.env.MOENET_STRICT_GPU,gpu.env.MOENET_GPU_NAME,gpu.env.MOENET_GPU_PCI,gpu.env.MOENET_LAYER_FILES],['Vulkan1','Some card','0000:02:00.0','1']);
  assert.deepEqual([cpu.exe,cpu.env.MNB_BACKEND,cpu.env.MOENET_GPU_NAME],[join('/b','moenet-segment-native'),'cpu',undefined]);
  await blockTest(card,block,{bin:'/b',platform:'linux',run:run(x=>x*.501),disableHostVisibleVidmem:true});
  assert.equal(runs[2].env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM,'1');
  assert.equal(runs[3].env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM,cpu.env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM);
  await assert.rejects(blockTest(card,block,{bin:'/b',run:run(()=>NaN)}),/block 3 differs from the CPU reference by NaN%/);
});

// A worker that echoes its frames, or misbehaves. It ends with its input, or when it is killed.
function worker(behave,hangs=false) {
  const child=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough(),signals:[],
    kill(signal='SIGTERM'){this.signals.push(signal);if(signal==='SIGKILL') this.emit('close',null);}});
  child.stdin.once('finish',()=>{child.ended=true;if(!hangs) setImmediate(()=>child.emit('close',0));});
  setImmediate(()=>behave(child));
  return child;
}
const ready=child=>{const b=Buffer.alloc(24);b.write('RDG3');child.stdout.write(b);};

test('a worker that hangs, exits or answers wrongly ends the test with a reason',async()=>{
  let child;
  const run=(behave,limitMs=5000,hangs=false)=>runBlock({exe:'x',args:[],env:{},block:3,limitMs,start:()=>child=worker(behave,hangs)});
  const result=await run(c=>{ready(c);c.stdin.pipe(c.stdout);});
  assert.equal(blockError(result,outputs())>0,true);
  assert.deepEqual(result.map(r=>r.length),blockSteps.map(([,rows])=>rows*width));
  assert.ok(child.ended);
  assert.deepEqual(child.signals,[]);
  await assert.rejects(run(()=>{},20),/no result after 0.02 s/);
  assert.deepEqual(child.signals,[]);
  await assert.rejects(run(()=>{},20,true),/no result after 0.02 s/);
  assert.deepEqual(child.signals,['SIGTERM','SIGKILL']);
  await assert.rejects(run(c=>{c.stderr.write('no such device\n');c.stdout.end();setTimeout(()=>c.emit('close',1),5);}),/exit 1\. no such device/);
  await assert.rejects(run(c=>c.stdout.write(Buffer.alloc(24))),/Rebuild/);
});
