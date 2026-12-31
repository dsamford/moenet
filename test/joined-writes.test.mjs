// A joined worker reads only a few frames ahead. The queue behind it must still move:
// each frame's reply is read as soon as the worker has that frame, not the whole queue.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {setTimeout as delay} from 'node:timers/promises';
import {openStage} from '../runtime/wan/flash-runtime.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {lanes,orderedWriter,stageLane} from '../runtime/wan/lanes.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {launch} from '../runtime/wan/transport.mjs';

const rows=16,count=128,spareBytes=4*2**30;
// It answers a frame before it reads the next, like a native worker whose buffer is full.
// With DIE it exits at that frame, while the rest of the queue still waits.
const program=`const {readSync,writeSync}=require('node:fs');
const {READY,SIZE,DIE}=process.env,size=Number(SIZE),frame=Buffer.alloc(size);
console.error('MOENET_GPU_DEVICE Vulkan0 test (native hip 0, path matrix)');
console.error('MOENET_GPU_JOIN_ROWS 32');
console.error('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
writeSync(1,Buffer.from(READY,'hex'));
for(let n=1;;n++) {
  for(let at=0;at<size;) {const k=readSync(0,frame,at,size-at);if(!k) process.exit(at?1:0);at+=k;}
  if(n===Number(DIE)) process.exit(3);
  for(let at=0;at<size;) at+=writeSync(1,frame,at);
}`;
const native={id:'Vulkan0',backend:'hip',index:0,path:'matrix',slots:'0'};

async function open(t,kind,die,flow=lanes()) {
  const flash=kind==='Flash',size=flash?flashCodec.wireSize(rows,false,'float32'):16+rows*segmentRowBytes;
  const ready=Buffer.alloc(24);
  ready.write(flash?'RDG4':'RDG3');
  [flash?1:7,4096,(rows<<8)|(flash?7<<16:0),8].forEach((v,i)=>ready.writeUInt32LE(v,4+4*i));
  t.mock.method(console,'error',()=>{});
  const spawn=childProcess.spawn;
  let child;
  const mock=t.mock.method(childProcess,'spawn',(_exe,_args,{env})=>child=spawn(process.execPath,['-e',program],
    {env:{...env,READY:ready.toString('hex'),SIZE:String(size),DIE:String(die??0)},stdio:'pipe'}));
  t.after(()=>{child.kill('SIGKILL');child.stdout.destroy();});
  // Flash imports the named spawn export, Nano uses the default export.
  syncBuiltinESMExports();
  let worker,compute;
  try {
    if(flash) {
      worker=await openStage('bin',{args:[],blocks:[5],w:native,env:{...process.env,MOENET_GPU_JOIN_ROWS:'32'}},
        {context:4096,rows,rollback:7},{id:'site/0',firstLayer:3,lastLayer:3,tail:false,budgetBytes:100});
      compute=(b,seq)=>worker.forward(b,{seq,rows});
    } else {
      worker=launch({index:0,device:native.id,strictGpu:true,segment:true,compact:true,chain:true,rows,
        blocks:routed.slice(0,7),context:4096,promptTokens:4096},'part',2,{native,prefill:1,depth:count,slackBytes:spareBytes});
      await worker.ready();
      compute=b=>worker.compute(b,size);
    }
  } finally {
    mock.mock.restore();
    syncBuiltinESMExports();
  }
  while(!worker.joining) await delay(1);
  const stage=stageLane(flow,true);
  const replies=Array.from({length:count},(_,i)=>stage(async()=>{
    const b=Buffer.alloc(size);
    b.write('MSG1');b.writeUInt32LE(i+1,4);b.writeUInt32LE(3,8);b.writeUInt32LE((i*rows%4096)*65536+rows,12);
    b.writeFloatLE(i,16);
    return (await compute(b,i+1)).readFloatLE(16);
  },true));
  return {worker,replies};
}

for(const kind of ['Nano','Flash']) {
  test(kind+': 128 waiting frames reach a worker that reads nothing ahead',{timeout:10000},async t=>{
    assert.deepEqual(await Promise.all((await open(t,kind)).replies),Array.from({length:count},(_,i)=>i));
  });
  test(kind+': a worker that dies fails every waiting frame at once',{timeout:10000},async t=>{
    const replies=await Promise.allSettled((await open(t,kind,5)).replies);
    assert.deepEqual(replies.map(r=>r.status),Array.from({length:count},(_,i)=>i<4?'fulfilled':'rejected'));
  });
  test(kind+': a worker with unread replies still closes after a failure elsewhere',{timeout:10000},async t=>{
    const flow=lanes(),{worker,replies}=await open(t,kind,0,flow);
    await replies[3];
    flow.fail(Error('lost'));
    await Promise.allSettled(replies);
    await worker.close();
  });
}

test('a failed write stops the ones behind it',async()=>{
  const tried=[],submit=orderedWriter(async i=>{tried.push(i);if(i===1) throw Error('gone');});
  const done=await Promise.allSettled([0,1,2].map(submit));
  assert.deepEqual(done.map(d=>d.reason?.message),[undefined,'gone','gone']);
  assert.deepEqual(tried,[0,1]);
});
