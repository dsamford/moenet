import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {expertEnvironment,expertConfirmation} from '../runtime/wan/gpu-env.mjs';
import {launch} from '../runtime/wan/transport.mjs';
import {openStage} from '../runtime/wan/flash-runtime.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {routed,segmentRowBytes} from '../runtime/wan/network.mjs';

function directory(t) {
  const dir=mkdtempSync(join(tmpdir(),'mnb-frames-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  return dir;
}

test('timing and pair controls affect only a local, opted-in expert file',t=>{
  const dir=directory(t);
  for(const backend of ['cuda','hip','sycl']) for(const name of ['TIMING','PAIRS']) {
    const key='MOENET_EXPERT_'+name,out='MNB_EXPERT_'+name,device={backend};
    assert.deepEqual(expertEnvironment(device,{[key]:'0'}),{});
    const env={MOENET_EXPERT_PROFILE:dir,[out]:'0'};
    assert.equal(expertEnvironment(device,env).MNB_EXPERT_FRAMES,'1');
    assert.equal(expertEnvironment(device,env)[out],undefined);
    assert.equal(expertEnvironment(device,{...env,[key]:'1'})[out],undefined);
    assert.equal(expertEnvironment(device,{...env,[key]:'0'})[out],'0');
    assert.throws(()=>expertEnvironment(device,{...env,[key]:'off'}),/0 or 1/);
  }
});

const control=b=>[b.toString('latin1',0,4),b.readUInt32LE(4),b.readUInt32LE(8),b.readUInt32LE(12)];
const frames='MOENET_GPU_EXPERT_FRAMES 1';
test('OPTIONS before FRAMES never loses the first Nano request on a slow stderr pipe',async()=>{
  for(const marked of [true,false]) {
    const sent=[];
    const x=expertConfirmation({MNB_EXPERT_FILE:'private',MNB_EXPERT_FRAMES:'1'},{write:b=>sent.push(control(b))});
    x.observe('MOENET_GPU_EXPERT_OPTIONS PROFILE 1 OVERLAP 0');
    const ready=x.check(p=>p).then(()=>x.begin(null,0,73));
    await new Promise(resolve=>setImmediate(resolve));
    if(marked) x.observe(frames);
    x.observe('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
    await ready;
    assert.deepEqual(sent,marked?[['EXS1',1,73,0]]:[]);
  }
});
test('expert markers require both profiling and an exact version, even with concurrent experts',()=>{
  for(const profile of [false,true]) {
    const sent=[],env={MOENET_EXPERT_OVERLAP:'1',...(profile&&{MNB_EXPERT_FILE:'private'})};
    const x=expertConfirmation(env,{write:b=>sent.push(control(b))});
    for(const line of ['MOENET_GPU_EXPERT_FRAMES 2',frames+'0','x'+frames]) {
      x.observe(line);x.begin();x.finish();
    }
    assert.deepEqual(sent,[]);
    x.observe(frames);
    x.begin();x.finish();
    assert.deepEqual(sent,profile?[['EXS1',1,0,0],['EXS1',2,0,0]]:[]);
  }
});

test('lost, invalid and late completion data cannot commit speculative rows or close the next stream',()=>{
  const sent=[],sources=[],recorder={expertSource:(i,s)=>sources.push(s)};
  const x=expertConfirmation({MNB_EXPERT_FILE:'private',MOENET_CONTEXT:'4096'},{write:b=>sent.push(control(b))});
  x.observe(frames);
  x.begin(recorder,1,100);
  x.begin(recorder,1,110);
  sources[0].finish({status:'ok',finalPosition:108});
  sources[1].finish({status:'failed',finalPosition:200});
  x.begin(recorder,1,120);
  sources[2].finish({status:'ok',finalPosition:4097});
  x.begin(recorder,1,130);
  sources[3].finish({status:'ok',options:{outputCap:512}});
  assert.deepEqual(sent.map(m=>m[2]),[100,0,110,0,120,0,130,0]);
});

const native={id:'Vulkan0',backend:'hip',index:0,path:'matrix',slots:'0'};
function frame(size,seq,pos=0) {
  const b=Buffer.alloc(size);
  b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(3,8);b.writeUInt32LE(pos*65536+1,12);
  return b;
}

// A native pipe stand-in. Only model frames receive a reply. An extra
// read, a missing marker or a consumed model sequence number fails the test.
function worker(t,flash=false,joining=false) {
  const seen=[],sources=[];
  const recorder={expertSource:(index,source)=>sources.push({index,...source})};
  t.mock.method(console,'error',()=>{});
  const mock=t.mock.method(childProcess,'spawn',(exe,args,{env})=>{
    const child=Object.assign(new EventEmitter(),{pid:123,exitCode:null,signalCode:null,
      stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
    let head;
    child.stdin.on('data',b=>{
      // The header of a batch can come on its own.
      if(head) {b=Buffer.concat([head,b]);head=undefined;}
      else if(b.length===16&&b.toString('latin1',0,4)==='MSG1') {head=b;return;}
      seen.push(control(b));
      if(b.toString('latin1',0,4)==='MSG1') child.stdout.write(b);
      else assert.equal(b.length,16);
    });
    child.stdin.on('finish',()=>{child.stderr.end();child.stdout.end();child.emit('close',0);});
    const ready=Buffer.alloc(24);
    ready.write(flash?'RDG4':'RDG3');
    ready.writeUInt32LE(flash?1:7,4);ready.writeUInt32LE(4096,8);ready.writeUInt32LE(8,16);
    if(joining) ready.writeUInt32LE((16<<8)|(flash?7<<16:0),12);
    child.stdout.write(ready);
    child.stderr.write(['MOENET_GPU_DEVICE Vulkan0 test (native hip 0, path matrix)',
      ...(joining?['MOENET_GPU_JOIN_ROWS 32']:[]),
      'MOENET_GPU_EXPERT_OPTIONS PROFILE 1 OVERLAP 0',...(env.MNB_EXPERT_FRAMES==='1'?[frames]:[]),
      'MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1',''].join('\n'));
    return child;
  });
  // Flash imports the named spawn export, Nano uses the default export.
  syncBuiltinESMExports();
  t.after(()=>{mock.mock.restore();syncBuiltinESMExports();});
  return {recorder,sources,seen};
}

for(const flash of [false,true]) test((flash?'Flash':'Nano')+' drains joined frames before an interrupted stream ends',async t=>{
  const dir=directory(t);
  for(const [name,value] of Object.entries({MOENET_EXPERT_PROFILE:dir,MOENET_GPU_JOIN_ROWS:'32'})) {
    const old=process.env[name];
    t.after(()=>{if(old===undefined) delete process.env[name];else process.env[name]=old;});
    process.env[name]=value;
  }
  const {seen,sources,recorder}=worker(t,flash,true);
  const env={MNB_EXPERT_FILE:'private',MNB_EXPERT_FRAMES:'1',MOENET_GPU_JOIN_ROWS:'32'};
  const w=flash?await openStage('bin',{args:[],blocks:[5],w:native,env},{context:4096,rows:16,rollback:7},
    {id:'site/0',firstLayer:3,lastLayer:3,tail:false,budgetBytes:100}):
    launch({index:0,device:native.id,strictGpu:true,segment:true,compact:true,chain:true,rows:16,
      blocks:routed.slice(0,7),context:4096,promptTokens:256},'part',2,
      {native,expertWarmup:false,recorder,prefill:1,depth:16,slackBytes:4*2**30});
  if(flash) w.begin(undefined,{recorder,index:0,promptTokens:256});
  else await w.ready();
  assert.equal(w.joining,true);
  const size=flash?flashCodec.wireSize(16,false,'float32'):16+16*segmentRowBytes;
  const pending=Array.from({length:8},(_,i)=>{
    const b=frame(size,i+1,i*16);
    b.writeUInt32LE(i*16*65536+16,12);
    return flash?w.forward(b,{seq:i+1,rows:16}):w.compute(b,size);
  });
  // A lost network link can conclude the report before even the first reply.
  sources[0].finish({status:'failed'});
  await Promise.all(pending);
  await w.close();
  assert.deepEqual(seen.map(m=>m.slice(0,2)),[['EXS1',1],
    ...pending.map((_,i)=>['MSG1',i+1]),['EXS1',2]]);
  assert.equal(seen.at(-1)[2],0);
});

test('Nano sends markers around resident requests, excluding short warm-up',async t=>{
  const dir=directory(t);
  for(const key of ['PROFILE','PROMPT_TOKENS','OVERLAP','TIMING','PAIRS']) {
    const name='MOENET_EXPERT_'+key,old=process.env[name];
    t.after(()=>{if(old===undefined) delete process.env[name];else process.env[name]=old;});
    if(key==='PROFILE') process.env[name]=dir;
    else delete process.env[name];
  }
  const {seen,sources,recorder}=worker(t);
  const owner={index:0,device:native.id,strictGpu:true,segment:true,compact:true,chain:true,
    blocks:routed.slice(0,7),context:4096,promptTokens:100};
  const size=16+segmentRowBytes;
  const privateWorker=launch(owner,'part',2,{native});
  await privateWorker.ready();
  await privateWorker.compute(frame(size,1),size);
  await privateWorker.compute(frame(size,2),size);
  await privateWorker.close();
  assert.deepEqual(seen.map(m=>m[0]),['MSG1','MSG1']);
  for(const expertWarmup of [true,false,undefined]) {
    seen.length=sources.length=0;
    const w=launch(owner,'part',2,{native,expertWarmup,recorder});
    await w.ready();
    let seq=0;
    if(expertWarmup!==false) await w.compute(frame(size,++seq),size);
    assert.equal(sources.length,0);
    await w.compute(frame(size,++seq),size);
    await w.compute(frame(size,++seq,1),size);
    sources[0].finish({status:'ok',result:{outputTokens:9}});
    await w.compute(frame(size,++seq),size);
    await w.close();
    assert.deepEqual(sources.map(s=>[s.index,s.stream]),[[0,1],[0,2]]);
    assert.deepEqual(seen.filter(m=>m[0]==='EXS1').map(m=>m.slice(1)),[[1,100,0],[2,108,0],[1,100,0],[2,0,0]]);
  }
});

test('Flash starts only on forwarding, keeps resident frame IDs and uses a negotiated final position',async t=>{
  const {seen,sources,recorder}=worker(t,true);
  const env={MNB_EXPERT_FILE:'private',MNB_EXPERT_FRAMES:'1',MOENET_CONTEXT:'4096'};
  const s=await openStage('bin',{args:[],blocks:[5],w:native,env},{context:4096,rows:8,rollback:3},
    {id:'site/0',firstLayer:3,lastLayer:3,tail:false,budgetBytes:100});
  s.begin(); // loading and warm-up are not inference
  s.begin(undefined,{recorder,index:4,promptTokens:100});
  assert.equal(seen.length,0);
  const size=flashCodec.wireSize(1,false,'float32');
  for(const [n,count] of [2,1].entries()) {
    if(n) s.begin(undefined,{recorder,index:4});
    for(let seq=1;seq<=count;seq++) {
      const b=frame(size,seq,seq-1);
      assert.deepEqual(await s.forward(b,{seq,rows:1}),b);
    }
    sources[n].finish({status:'ok',finalPosition:105+n});
  }
  await s.close();
  assert.deepEqual(sources.map(s=>[s.index,s.file,s.stream]),[[4,'private',1],[4,'private',2]]);
  assert.deepEqual(seen,[['EXS1',1,100,0],['MSG1',1,5,1],['MSG1',2,5,65537],['EXS1',2,105,0],
    ['EXS1',1,0,0],['MSG1',3,5,1],['EXS1',2,106,0]]);
});
