import test from 'node:test';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {blockError,blockFiles,blockInput,blockLimit,blockSteps,blockTest,runBlock,testBlock} from '../runtime/wan/gpu-blocktest.mjs';
import {segmentRowBytes} from '../runtime/wan/network.mjs';

const width=segmentRowBytes/4;
// What a block could return: its input plus a change.
const outputs=(change=x=>x*.5)=>blockSteps.map(([pos,rows])=>blockInput(rows,pos+1).map(x=>x+change(x)));

test('the block test takes the first routed block of either file layout',async()=>{
  const find=(names,profile='mxfp4')=>testBlock('/m',profile,{list:async()=>names});
  assert.deepEqual(await find(['layer-09.gguf','layer-10.gguf','segment-0.gguf']),{file:'/m/layer-09.gguf',block:13,layered:true});
  assert.deepEqual(await find(['segment-2.gguf','segment-3.gguf']),{file:'/m/segment-2.gguf',block:20,layered:false});
  assert.equal(await find([]),undefined);
  assert.equal(await find(['segment-0.gguf'],'iq2'),undefined);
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
  nan[3][5]=NaN;
  assert.ok(Number.isNaN(blockError(nan,good)));
  assert.throws(()=>blockError(good.slice(0,3),good),/Incomplete/);
});

test('the same block runs on the named card and on the CPU reference',async()=>{
  const runs=[],card={id:'Vulkan1',name:'Some card',deviceId:'0000:02:00.0'},block={file:'/m/layer-01.gguf',block:3,layered:true};
  const run=(change)=>async r=>{runs.push(r);return outputs(runs.length%2?change:undefined);};
  assert.ok(await blockTest(card,block,{bin:'/b',platform:'linux',run:run(x=>x*.501)})<.01);
  const [gpu,cpu]=runs;
  assert.deepEqual([gpu.exe,gpu.args],['/b/moenet-segment',['/m/layer-01.gguf','Vulkan1','2','3']]);
  assert.deepEqual([gpu.env.MOENET_STRICT_GPU,gpu.env.MOENET_GPU_NAME,gpu.env.MOENET_GPU_PCI,gpu.env.MOENET_LAYER_FILES],['Vulkan1','Some card','0000:02:00.0','1']);
  assert.deepEqual([cpu.exe,cpu.env.MNB_BACKEND,cpu.env.MOENET_GPU_NAME],['/b/moenet-segment-native','cpu',undefined]);
  await assert.rejects(blockTest(card,block,{bin:'/b',run:run(()=>NaN)}),/block 3 differs from the CPU reference by NaN%/);
});

// A worker that echoes its frames, or misbehaves.
function worker(behave) {
  const child=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough(),kill(){this.killed=true;}});
  setImmediate(()=>behave(child));
  return child;
}
const ready=child=>{const b=Buffer.alloc(24);b.write('RDG3');child.stdout.write(b);};

test('a worker that hangs, exits or answers wrongly ends the test with a reason',async()=>{
  let child;
  const run=(behave,limitMs=5000)=>runBlock({exe:'x',args:[],env:{},block:3,limitMs,start:()=>child=worker(behave)});
  const result=await run(c=>{ready(c);c.stdin.pipe(c.stdout);});
  assert.equal(blockError(result,outputs())>0,true);
  assert.deepEqual(result.map(r=>r.length),blockSteps.map(([,rows])=>rows*width));
  assert.ok(child.killed);
  await assert.rejects(run(()=>{},20),/no result after 0.02 s/);
  assert.ok(child.killed);
  await assert.rejects(run(c=>{c.stderr.write('no such device\n');c.stdout.end();setTimeout(()=>c.emit('close',1),5);}),/exit 1\. no such device/);
  await assert.rejects(run(c=>c.stdout.write(Buffer.alloc(24))),/Rebuild/);
});
