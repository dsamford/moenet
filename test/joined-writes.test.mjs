// A joined worker reads only a few frames ahead. The queue behind it must still move,
// whatever the stream reports about the writes, and a failure must reach every request.
import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {setTimeout as delay} from 'node:timers/promises';
import {openStage} from '../runtime/wan/flash-runtime.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {lanes,orderedReader,orderedWriter,stageLane} from '../runtime/wan/lanes.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {launch} from '../runtime/wan/transport.mjs';

const rows=16,count=128,spareBytes=4*2**30;
// It takes 32 rows, answers them and only then reads on, like a native worker with little
// memory. At frame STOP it exits, or with DEAF closes its input but stays alive.
const program=`const {closeSync,readSync,writeSync}=require('node:fs');
const {READY,SIZE,STOP,DEAF}=process.env,size=Number(SIZE);
const input=DEAF?3:0;
console.error('MOENET_GPU_DEVICE Vulkan0 test (native hip 0, path matrix)');
console.error('MOENET_GPU_JOIN_ROWS 32');
console.error('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
writeSync(1,Buffer.from(READY,'hex'));
for(let n=1;;) {
  const batch=[];
  for(let i=0;i<2;i++,n++) {
    const frame=Buffer.alloc(size);
    for(let at=0;at<size;) {const k=readSync(input,frame,at,size-at);if(!k) process.exit(at||i?1:0);at+=k;}
    if(n===Number(STOP)) {
      if(!DEAF) process.exit(3);
      closeSync(input);
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)),0,0,60000);
    }
    batch.push(frame);
  }
  for(const frame of batch) for(let at=0;at<size;) at+=writeSync(1,frame,at);
}`;
const native={id:'Vulkan0',backend:'hip',index:0,path:'matrix',slots:'0'};

async function open(t,kind,{depth=count,stop=0,deaf='',flow=lanes()}={}) {
  const flash=kind==='Flash',size=flash?flashCodec.wireSize(rows,false,'float32'):16+rows*segmentRowBytes;
  const ready=Buffer.alloc(24);
  ready.write(flash?'RDG4':'RDG3');
  [flash?1:7,4096,(rows<<8)|(flash?7<<16:0),8].forEach((v,i)=>ready.writeUInt32LE(v,4+4*i));
  t.mock.method(console,'error',()=>{});
  const spawn=childProcess.spawn;
  let child;
  const mock=t.mock.method(childProcess,'spawn',(_exe,_args,{env})=>{
    // Windows Node can keep fd 0 open after closeSync(0). Use an ordinary
    // pipe for the half-close test so the writer sees the broken pipe.
    const stdio=deaf?['ignore','pipe','pipe','pipe']:'pipe';
    child=spawn(process.execPath,['-e',program],
      {env:{...env,READY:ready.toString('hex'),SIZE:String(size),STOP:String(stop),DEAF:deaf},stdio});
    if(deaf) child.stdin=child.stdio[3];
    return child;
  });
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
  const replies=[];
  for(let i=0;i<count;i++) replies.push(Promise.resolve(replies[i-depth]).then(()=>stage(async()=>{
    const b=Buffer.alloc(size);
    b.write('MSG1');b.writeUInt32LE(i+1,4);b.writeUInt32LE(3,8);b.writeUInt32LE((i*rows%4096)*65536+rows,12);
    b.writeFloatLE(i,16);
    return (await compute(b,i+1)).readFloatLE(16);
  },true)));
  return {worker,replies,child};
}

const all=Array.from({length:count},(_,i)=>i);
for(const kind of ['Nano','Flash']) {
  for(const depth of [16,128]) test(kind+': '+depth+' frames in flight reach a worker that takes 32 rows',{timeout:10000},async t=>{
    assert.deepEqual(await Promise.all((await open(t,kind,{depth})).replies),all);
  });
  for(const deaf of ['','1']) test(kind+': a worker that '+(deaf?'closes its input':'dies')+' fails every waiting frame at once',{timeout:10000},async t=>{
    const {replies:pending,child}=await open(t,kind,{stop:5,deaf});
    const replies=await Promise.allSettled(pending);
    assert.deepEqual(replies.map(r=>r.status),all.map(i=>i<4?'fulfilled':'rejected'));
    if(deaf) assert.deepEqual([child.exitCode,child.signalCode],[null,null]);
  });
  test(kind+': a worker with unread replies still closes after a failure elsewhere',{timeout:10000},async t=>{
    const flow=lanes(),{worker,replies}=await open(t,kind,{flow});
    await replies[3];
    flow.fail(Error('lost'));
    await Promise.allSettled(replies);
    await worker.close();
  });
}

const never=()=>new Promise(()=>{});
test('replies are read in order before any write is reported complete',{timeout:2000},async()=>{
  const seen=[],read=orderedReader(async i=>{
    await delay(i===0?5:0);
    seen.push(i);
    return i;
  });
  assert.deepEqual(await Promise.all([0,1,2].map(i=>read(never(),i))),[0,1,2]);
  assert.deepEqual(seen,[0,1,2]);
});

test('a failed write ends all waiting reads at once, and later ones',{timeout:2000},async()=>{
  let reads=0;
  const read=orderedReader(()=>{reads++;return never();}),write=Promise.withResolvers();
  const waiting=[read(never(),1),read(write.promise,1),read(never(),1)];
  await delay(1);
  write.reject(Error('gone'));
  for(const r of await Promise.allSettled(waiting)) assert.equal(r.reason?.message,'gone');
  await assert.rejects(read(Promise.resolve(),1),/gone/);
  assert.equal(reads,1);
});

test('a failed read ends the ones behind it, and a write that fails afterwards stays handled',{timeout:2000},async()=>{
  let reads=0;
  const read=orderedReader(async()=>{reads++;throw Error('EOF');}),write=Promise.withResolvers();
  const done=await Promise.allSettled([read(write.promise,1),read(never(),1)]);
  assert.deepEqual(done.map(d=>d.reason?.message),['EOF','EOF']);
  assert.equal(reads,1);
  write.reject(Error('EPIPE'));
  await delay(1); // an unhandled rejection would fail this test
});

test('a failed write stops the ones behind it',async()=>{
  const tried=[],submit=orderedWriter(async i=>{tried.push(i);if(i===1) throw Error('gone');});
  const done=await Promise.allSettled([0,1,2].map(submit));
  assert.deepEqual(done.map(d=>d.reason?.message),[undefined,'gone','gone']);
  assert.deepEqual(tried,[0,1]);
});
