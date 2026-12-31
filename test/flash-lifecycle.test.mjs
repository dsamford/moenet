import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,readdir,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {duplexPair,PassThrough} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';
import {enrolledLink,flashDesk} from '../runtime/wan/flash-enrolled.mjs';
import {flashPins} from '../runtime/wan/flash-expert-pins.mjs';
import {openStage,runFlashSite,turn} from '../runtime/wan/flash-runtime.mjs';
import {serveFlashHop} from '../runtime/wan/flash-chain.mjs';
import {createHash} from 'node:crypto';
import {checkFiles} from '../runtime/wan/flash-hash.mjs';
import {writeNext} from '../tools/flash-trial.mjs';
import {flashCodec} from '../runtime/wan/flash-codec.mjs';
import {nativeWorker} from '../runtime/wan/gpu-native.mjs';
import {checkFile} from '../runtime/wan/split.mjs';

const snapshot=JSON.parse(await readFile(new URL('../examples/flash-lab.json',import.meta.url)));
for(const [s,{devices}] of snapshot.sites.entries()) for(const [i,d] of devices.entries()) d.pci='0000:'+s+i+':00.0';
const options={epoch:1,manifestSha256:'a'.repeat(64)};
const config={site:'lab',coordinator:false,modelDir:'local'};
const beat=Buffer.alloc(16),link={class:'internet'};

test('release and revocation block fresh and pending Flash starts before TLS close',async t=>{
  const id='worker',site='lab',fingerprint=options.manifestSha256;
  const session={sites:[{id:'coordinator'},{id:site}],fingerprint};
  for(const reason of ['released','revoked']) {
    const socket=new PassThrough(),ready=Promise.withResolvers();
    t.after(()=>socket.destroy());
    const desk=flashDesk({put(){},prove(){},busy(){},classify:()=>link,beat,
      get:(_,timeout)=>timeout?{ready:true}:{id,site,fingerprint,version:1},
      log:msg=>{if(msg.includes('is ready')) ready.resolve();},
      run:()=>assert.fail('started a departing worker')});
    const worker=desk.worker(socket);
    await ready.promise;
    const pending=desk.pick(session,{});
    const leaving=desk.drop(id,reason);
    assert.equal(desk.has(id),true);
    assert.throws(()=>desk.pick(session,{}),/leaving/);
    await assert.rejects(desk.start(pending),/no longer ready/);
    socket.destroy();
    await Promise.all([leaving,worker]);
    assert.equal(desk.has(id),false);
  }
});

test('heartbeats cannot extend the Flash loading deadline or retain a reservation', {timeout:3000}, async t=>{
  const socket=new PassThrough();
  t.after(()=>socket.destroy());
  let beats=0;
  const desk=flashDesk({put(){},prove(){},log(){},busy(){},classify:()=>link,beat,loadTimeoutMs:60,
    async get(_,timeout) {
      if(timeout===undefined) return {id:'worker',version:1,site:'lab',fingerprint:options.manifestSha256};
      // Model the registration reader that skips heartbeats forever.
      while(!socket.destroyed) {beats++;await delay(5);}
      throw Error('Closed');
    }});
  await assert.rejects(desk.worker(socket),/deadline exceeded/);
  assert.ok(beats>0);
  assert.ok(socket.destroyed);
  assert.deepEqual(desk.status(),[]);
});

test('a disconnected Flash site abandons verification before probing a GPU',async t=>{
  const socket=new PassThrough(),path=enrolledLink({socket,link,beat});
  t.after(()=>socket.destroy());
  let probed=false;
  const job=runFlashSite(config,snapshot,options,{path,
    async verify(_dir,_session,_i,signal) {
      socket.destroy();
      await new Promise(resolve=>signal.addEventListener('abort',resolve,{once:true}));
      // Already aborted. An omitted cancellation check here would open a file.
      await checkFile('must-not-open',0,'',Buffer.alloc(1),signal);
    },
    async probe(){probed=true;}
  });
  await assert.rejects(job,/connection closed/);
  assert.equal(probed,false);
});

function probe() {
  const cards=snapshot.sites[1].devices;
  const gpus=cards.map(d=>({...d,deviceId:d.pci}));
  const workers=cards.map((d,index)=>({...d.worker,index,id:d.id,pci:d.pci,path:'matrix',slots:String(index)}));
  const backends=['cuda','hip','sycl'].map(backend=>({backend,
    devices:gpus.map((g,index)=>({...g,index})).filter(d=>d.worker.backend===backend)}));
  return {gpus,workers,inventory:{backends}};
}

for(const earlyExit of [false,true]) test(earlyExit?
  'a lost earlier Flash stage withdraws the worker while the next stage opens':
  'a disconnect in the last stage open closes all cards without advertising ready',async t=>{
  const socket=new PassThrough();
  t.after(()=>socket.destroy());
  let ready=false,exitFirst;
  const opened=[],closed=[];
  const path=enrolledLink({socket,link,beat,ready(){ready=true;}});
  const job=runFlashSite(config,snapshot,options,{path,verify:async()=>flashPins,probe,
    async open(_bin,_spec,_session,d,_move,signal,onExit) {
      opened.push(d.id);
      if(opened.length===1) exitFirst=onExit;
      if(earlyExit&&opened.length===2) {
        exitFirst();
        await new Promise(resolve=>signal.addEventListener('abort',resolve,{once:true}));
      } else if(!earlyExit&&d.tail) socket.destroy();
      return {id:d.id,memory:{weights:1,cache:1,scratch:1},async close(){closed.push(d.id);return 0;}};
    }
  });
  await assert.rejects(job,/connection closed/);
  assert.equal(opened.length,earlyExit?2:snapshot.sites[1].devices.length);
  assert.deepEqual(closed,opened);
  assert.equal(ready,false);
});

// The rules of the native worker's own loop: rising numbers, a reset at position 0
// and no gap. It returns the number that it saw in the first value.
const nativeRules=`#!${process.execPath}
const {readSync,writeSync}=require('node:fs');
const width=Number(process.env.WIDTH);
console.error('MOENET_GPU_DEVICE Vulkan1 card (native hip 0, path matrix)');
console.error('MOENET_GPU_MEMORY WEIGHTS 1 STATE 8 SCRATCH 1 HOST 1');
const ready=Buffer.alloc(24);
ready.write('RDG4');[1,4096,7<<16,8].forEach((v,i)=>ready.writeUInt32LE(v,4+4*i));
writeSync(1,ready);
function read(n) {
  const b=Buffer.alloc(n);
  for(let at=0;at<n;) {const k=readSync(0,b,at,n-at);if(!k) process.exit(at?1:0);at+=k;}
  return b;
}
for(let last=0,end=0;;) {
  const h=read(16),seq=h.readUInt32LE(4),pos=h.readUInt32LE(12)>>>16,rows=h.readUInt32LE(12)&65535;
  if(seq<=last||h.readUInt32LE(8)!==5||(pos&&pos!==end)) {console.error('invalid sequence');process.exit(1);}
  const body=read(width*rows);
  body.writeFloatLE(seq,0);
  writeSync(1,Buffer.concat([h,body]));
  last=seq;end=pos+rows;
}`;

test('a loaded Flash stage serves one session after another with numbers that keep rising',
  {skip:process.platform==='win32',timeout:20000},async t=>{
  const bin=await mkdtemp(join(tmpdir(),'moenet-stage-'));
  t.after(()=>rm(bin,{recursive:true,force:true}));
  await writeFile(join(bin,nativeWorker()),nativeRules,{mode:0o755});
  const size=flashCodec.wireSize(8,false,'float32');
  const stage=await openStage(bin,{args:[],blocks:[5],env:{...process.env,WIDTH:String((size-16)/8)},
    w:{id:'Vulkan1',backend:'hip',index:0,path:'matrix'}},{context:4096,rows:8,rollback:7},
    {id:'lab/Vulkan1',firstLayer:3,lastLayer:3,tail:false,budgetBytes:100});
  t.after(()=>stage.close());
  const seen=[];
  for(const frames of [3,1,2]) {
    stage.begin();
    for(let seq=1;seq<=frames;seq++) {
      const frame=Buffer.alloc(size);
      frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(3,8);
      frame.writeUInt32LE((seq-1)*8*65536+8,12);
      const out=await stage.forward(frame,{seq,rows:8});
      assert.deepEqual(out.subarray(0,16),frame.subarray(0,16));
      seen.push(out.readFloatLE(16));
    }
  }
  assert.deepEqual(seen,[1,2,3,4,5,6]);
  assert.equal(await stage.close(),0);
});

for(const interrupted of [false,true]) test('a nonfinite reply retires the resident Flash worker'+
  (interrupted?' even after an interrupted request':''),{timeout:5000},async t=>{
  const [decoder,pipe]=duplexPair();
  t.after(()=>{decoder.destroy();pipe.destroy();});
  decoder.on('error',()=>{});
  pipe.on('error',()=>{});
  const frame=Buffer.alloc(flashCodec.wireSize(1,false,'float32'));
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(3,8);frame.writeUInt32LE(1,12);
  const entered=Promise.withResolvers(),release=Promise.withResolvers(),broken=new AbortController();
  const cards=[{id:'first',async forward(input) {return input;}},{id:'last',async forward(input) {
    entered.resolve();
    if(interrupted) await release.promise;
    const reply=input.subarray(0,flashCodec.wireSize(1,true,'float32'));
    reply.writeFloatLE(NaN,16);
    return reply;
  }}];
  const session={context:4096,rows:8,rollback:7,pipeline:2,format:'float32',sites:[{id:'lab',cards}]};
  const {stages,settle}=turn(cards,broken);
  const run=serveFlashHop(session,0,{},stages,{pipe,timeout:3000});
  decoder.write(frame);
  await entered.promise;
  if(interrupted) {
    // A repeated input sequence ends the request before the worker replies.
    decoder.end(frame);
    await assert.rejects(run,/Invalid Flash sequence/);
    assert.equal(broken.signal.aborted,false);
    release.resolve();
  } else await assert.rejects(run,/Nonfinite/);
  await settle();
  assert.equal(broken.signal.aborted,true);
  assert.match(broken.signal.reason.message,/Nonfinite/);
  assert.equal(broken.signal.reason.part,'stage');
  assert.equal(broken.signal.reason.gpuWorker,1);
  await assert.rejects(turn(cards,broken).stages[0].forward(frame,{}),/Nonfinite/);
});

// Two real stages with stand-in workers. The one named by FAULTY damages its second
// reply. The parent checks a reply only once, so every kind has to stop there.
const faultyReply=nativeRules.replace("'RDG4');[1,4096,7<<16,8]","'RDG4');[1,4096,7<<16|(process.env.TAIL?2:0),8]")
  .replace('h.readUInt32LE(8)!==5','h.readUInt32LE(8)!==Number(process.env.BLOCK)')
  .replace('writeSync(1,Buffer.concat([h,body]));',`const out=Buffer.concat([h,process.env.TAIL?body.subarray(0,body.length/3):body]);
  body.writeFloatLE(1,0);out.writeFloatLE(1,16);
  if(seq===2) (${String(function(out) {
    const [kind,at]=(process.env.FAULT??'').split(' '),i=at==='last'?out.length-4:at==='middle'?16+4*Math.floor((out.length-16)/8):16;
    if(kind==='value') out.writeFloatLE(Number(process.env.VALUE),i);
    if(kind==='header') out.writeUInt32LE(out.readUInt32LE(Number(at))+1,Number(at));
    if(kind==='short') {require('node:fs').writeSync(1,out.subarray(0,out.length-4));process.exit(0);}
  })})(out);
  for(let n=0;n<out.length;) n+=writeSync(1,out,n);`);
test('a damaged reply of a Flash worker never reaches the next card or the other site',
  {skip:process.platform==='win32',timeout:60000},async t=>{
  const bin=await mkdtemp(join(tmpdir(),'moenet-faulty-'));
  t.after(()=>rm(bin,{recursive:true,force:true}));
  await writeFile(join(bin,nativeWorker()),faultyReply,{mode:0o755});
  const size=flashCodec.wireSize(8,false,'float32'),cards=[{id:'lab/Vulkan1',last:3},{id:'lab/Vulkan2',last:4}];
  const session={context:4096,rows:8,rollback:7,pipeline:2,format:'float32',sites:[{id:'lab',cards}]};
  const frame=seq=>{
    const b=Buffer.alloc(size);
    b.write('MSG1');b.writeUInt32LE(seq,4);b.writeUInt32LE(3,8);b.writeUInt32LE((seq-1)*8*65536+8,12);
    return b;
  };
  async function run(faulty,env) {
    const seen=[0,0],stages=await Promise.all(cards.map(async({id},i)=>{
      const stage=await openStage(bin,{args:[],blocks:[5+i],env:{...process.env,WIDTH:String((size-16)/8),BLOCK:String(5+i),
        ...(i&&{TAIL:'1'}),...(faulty===i&&env)},w:{id:'Vulkan1',backend:'hip',index:0,path:'matrix'}},
        session,{id,firstLayer:3+i,lastLayer:3+i,tail:i===1,budgetBytes:100});
      return {...stage,forward(...args) {seen[i]++;return stage.forward(...args);}};
    }));
    const [decoder,pipe]=duplexPair();
    let returned=0;
    decoder.on('data',b=>{returned+=b.length;});
    decoder.on('error',()=>{});
    pipe.on('error',()=>{});
    decoder.end(Buffer.concat([frame(1),frame(2)]));
    try {
      await serveFlashHop(session,0,{},stages,{pipe,timeout:20000});
      await delay(5);
      return {returned,seen};
    } catch(error) {return {error,returned,seen};} finally {
      decoder.destroy();
      await Promise.all(stages.map(s=>s.close()));
    }
  }
  const reply=flashCodec.wireSize(8,true,'float32');
  assert.deepEqual(await run(),{returned:2*reply,seen:[2,2]});
  const faults=[...['first','middle','last'].flatMap(at=>['NaN','Infinity','-Infinity'].map(VALUE=>[{FAULT:'value '+at,VALUE},/Nonfinite/])),
    ...[0,4,8,12].map(at=>[{FAULT:'header '+at},/Wrong Flash reply or sequence/]),[{FAULT:'short'},/EOF/]];
  for(const faulty of [0,1]) for(const [env,expect] of faults) {
    const {error,returned,seen}=await run(faulty,env),what=JSON.stringify([faulty,env]);
    assert.match(error?.message??'accepted',expect,what);
    assert.ok(returned<=reply,what);
    if(!faulty) assert.ok(seen[1]<=1,what);
  }
});

test('the later reports of a worker never replace a file',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-reports-')),out=join(dir,'report.json');
  t.after(()=>rm(dir,{recursive:true,force:true}));
  await writeFile(join(dir,'report-2.json'),'old');
  await writeNext(out,2,'second');
  await writeNext(out,3,'third');
  assert.deepEqual((await readdir(dir)).sort(),['report-2.json','report-3.json','report-4.json']);
  assert.deepEqual(await Promise.all([2,3,4].map(n=>readFile(join(dir,'report-'+n+'.json'),'utf8'))),['old','second','third']);
});

test('several threads check the Flash files and stop at the first bad one',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-hash-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const files=await Promise.all(Array.from({length:7},async(_,i)=>{
    const data=Buffer.alloc(1+i*300000,i+1),file=i+'.bin';
    await writeFile(join(dir,file),data);
    return {file,bytes:data.length,sha256:createHash('sha256').update(data).digest('hex')};
  }));
  const changed=(i,extra)=>files.map((f,j)=>i===j?{...f,...extra}:f);
  for(const threads of [undefined,1,3,16]) {
    await checkFiles(dir,files,{threads});
    await assert.rejects(checkFiles(dir,changed(4,{sha256:'0'.repeat(64)}),{threads}),/checksum mismatch.*4\.bin/);
    await assert.rejects(checkFiles(dir,changed(6,{bytes:5}),{threads}),/byte count mismatch.*6\.bin/);
    await assert.rejects(checkFiles(dir,changed(2,{file:'none'}),{threads}),/ENOENT/);
    await assert.rejects(checkFiles(dir,files,{threads,signal:AbortSignal.abort(Error('Link lost'))}),/Link lost/);
    if(threads!==1) {
      const lost=new AbortController(),job=checkFiles(dir,files,{threads,signal:lost.signal});
      lost.abort(Error('Link lost'));
      await assert.rejects(job,/Link lost/);
    }
  }
  for(const threads of [0,17,1.5,'4',null]) await assert.rejects(checkFiles(dir,files,{threads}),/hashThreads/);
});
