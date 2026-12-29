import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {launch,workerName} from '../runtime/wan/transport.mjs';
import {routed} from '../runtime/wan/network.mjs';

test('a GPU worker error names the worker, its device and its layers',()=>{
  assert.equal(workerName({index:1,device:'Vulkan0',strictGpu:true,blocks:routed.slice(7,17)}),
    'GPU worker W1 (Vulkan0, routed layers 8-17)');
  assert.equal(workerName({index:2,device:'Vulkan1',strictGpu:true,blocks:routed.slice(17)}),
    'GPU worker W2 (Vulkan1, routed layers 18-28)');
  assert.equal(workerName({device:'CPU',blocks:[3]}),'CPU expert worker');
});

const owner={index:1,device:'Vulkan0',strictGpu:true,blocks:routed.slice(7,17),
  segment:true,compact:true,chain:true,context:32768,layerCounts:[7,10,11]};
const open=()=>launch(owner,'part-1',2,{secondModel:'part-2'});
const labelled=message=>error=>{
  const prefix='GPU worker W1 (Vulkan0, routed layers 8-17): ';
  assert.ok(error.message.startsWith(prefix),error.message);
  assert.equal(error.message.indexOf(prefix,1),-1);
  assert.match(error.cause.message,message);
  return true;
};

test('a synchronous worker launch failure preserves the original diagnostic',t=>{
  t.mock.method(childProcess,'spawn',()=>{throw Error('could not spawn');});
  assert.throws(open,labelled(/could not spawn/));
});

// Exercise the actual readiness and reply parsers against in-memory pipes.
test('worker stream and protocol errors identify the GPU exactly once',async t=>{
  t.mock.method(console,'error',()=>{});
  let child;
  t.mock.method(childProcess,'spawn',()=>{
    const proc=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
    proc.stdin.on('finish',()=>{proc.stderr.end();proc.emit('close');});
    child=proc;
    return proc;
  });
  const ready=Buffer.alloc(24);
  ready.write('RDG3');
  ready.writeUInt32LE(owner.blocks.length,4);
  ready.writeUInt32LE(owner.context,8);
  ready.writeBigUInt64LE(1024n,16);
  const badCache=Buffer.from(ready);
  badCache.fill(0,16);
  for(const [bytes,message] of [[Buffer.alloc(8),/Rebuild/],[ready.subarray(0,8),/EOF/],
    [badCache,/cache metadata/]]) {
    const worker=open();
    child.stdout.end(bytes);
    await assert.rejects(worker.ready(),labelled(message));
    await worker.close();
  }
  const missing=open();
  child.emit('error',Error('spawn ENOENT'));
  child.stdout.end();
  await assert.rejects(missing.ready(),error=>{
    assert.match(error.message,/spawn ENOENT/);
    return labelled(/EOF/)(error);
  });
  await missing.close();
  const frame=Buffer.alloc(20),wrong=Buffer.from(frame),nonfinite=Buffer.from(frame);
  wrong[4]=1;
  nonfinite.writeFloatLE(NaN,16);
  const writeFailure=open();
  child.stdout.end(ready);
  await writeFailure.ready();
  child.stdin.destroy();
  child.emit('close');
  await assert.rejects(writeFailure.compute(frame,frame.length),labelled(/destroyed/i));
  await writeFailure.close();
  for(const [bytes,message] of [[wrong,/sequence/],[nonfinite,/Nonfinite/],[frame.subarray(0,18),/EOF/],[frame,null]]) {
    const worker=open();
    child.stdout.end(Buffer.concat([ready,bytes]));
    await worker.ready();
    assert.equal(worker.cacheBytes,1024);
    const result=worker.compute(frame,frame.length);
    if(message) await assert.rejects(result,labelled(message));
    else assert.deepEqual(await result,frame);
    await worker.close();
  }
});
