import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rmdir,truncate,unlink,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PassThrough} from 'node:stream';
import {gpuHello,verifyGpuHello,validateGroups} from '../runtime/wan/chain-protocol.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {segmentReady} from '../runtime/wan/native-profile.mjs';
import {header,headRowBytes,profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {send} from '../runtime/wan/peer.mjs';
import {reader,workerArguments} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
const gpuTail=gpuModel('mxfp4').tail;

process.env.MOENET_GPU_TIMING='0';

const sample=async name=>JSON.parse(await readFile(new URL('../examples/gpu-'+name+'-2gpu.json',import.meta.url)));
const windows=await sample('windows'),linux=await sample('linux');
const profile='mxfp4',model=gpuModel(profile);
// These scripted frames exercise the legacy RDG3 flags and 8/4/3/2/1 warm-up.
const site=(config,layerCounts)=>siteConfig({...config,profile,layerCounts},16384,16,{rows:8,draftMode:'fixed'});
const sha=x=>createHash('sha256').update(x).digest('hex');
const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
  spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),
  banks:[0,1,2,3].map(i=>({file:'segment-'+i+'.gguf',blocks:routed.slice(i*7,i*7+7),
    bytes:1,sha256:sha(String(i)),tensors:i===1?225:240}))};

async function artifacts(t,withTail=false) {
  const dir=await mkdtemp(join(tmpdir(),'moenet-slices-')),files=[];
  t.after(async()=>{for(const file of files) await unlink(file);await rmdir(dir);});
  for(const [i,bank] of manifest.banks.entries()) {
    const file=join(dir,bank.file);
    await writeFile(file,String(i));files.push(file);
  }
  if(withTail) {
    const tail=join(dir,gpuTail.file);
    await writeFile(tail,'');files.push(tail);
    await truncate(tail,gpuTail.bytes);
  }
  return dir;
}

test('GPU hello binds the layer boundary even when both workers touch the same shards',()=>{
  const owners=site(windows,[7,10,11]).owners;
  assert.equal(owners[2].blocks[0],24);
  const hello=gpuHello(manifest,owners);
  verifyGpuHello(hello,manifest,site(linux,[7,10,11]).owners);
  const moved=site(linux,[7,11,10]).owners;
  assert.deepEqual(owners.map(o=>o.segments),moved.map(o=>o.segments));
  assert.throws(()=>verifyGpuHello(hello,manifest,moved),/mismatch/);
  verifyGpuHello(gpuHello(manifest,site(windows).owners),manifest,site(linux,[7,7,14]).owners);
  assert.throws(()=>validateGroups(owners.map(({layerCounts,...o})=>o),profile));
  for(const change of [{blocks:owners[1].blocks.toReversed()},{segments:[1]},{layerCounts:[7,11,10]},
    {layerCounts:undefined},{chain:false},{strictGpu:false},{device:'CPU'}])
    assert.throws(()=>validateGroups(owners.with(1,{...owners[1],...change}),profile));
});

test('GPU hello binds non-legacy output capacity, warm prefix and cross-site placement',()=>{
  const make=(config,cap,layerCounts=[9,9,10],warmPrefix=16384)=>
    siteConfig({...config,profile,layerCounts},16384,cap).owners.map(o=>({...o,warmPrefix}));
  const owners=make(windows,1024);
  const hello=gpuHello(manifest,owners);
  verifyGpuHello(hello,manifest,make(linux,1024));
  for(const moved of [make(linux,256),make(linux,1024,[8,10,10]),make(linux,1024,[9,9,10],0)])
    assert.throws(()=>verifyGpuHello(hello,manifest,moved),/mismatch/);
  for(const patch of [{outputCap:256},{outputCap:null},{warmPrefix:0},{warmPrefix:2048}])
    assert.throws(()=>validateGroups(owners.with(1,{...owners[1],...patch}),profile));
  for(const patch of [{warmPrefix:16385},{warmPrefix:1},{outputCap:1},{outputCap:16385}])
    assert.throws(()=>validateGroups(owners.map(o=>({...o,...patch})),profile));
});

test('only the negotiated first routed block can start inside a shard on the WAN',()=>{
  const block=routed[9];
  for(const pos of [0,65536,1000000]) {
    const raw=Buffer.alloc(16);
    raw.write(pos<65536?'MSG1':'MSG2');
    raw.writeUInt32LE(1,4);raw.writeUInt32LE(block,8);
    raw.writeUInt32LE(pos<65536?8:pos*64+7,12);
    assert.equal(header(raw,1,block).position,pos);
    assert.throws(()=>header(raw,1));
    assert.throws(()=>header(raw,1,routed[8]));
    raw.writeUInt32LE(11,8);
    assert.throws(()=>header(raw,1,11));
  }
});

test('worker arguments and readiness describe the exact routed slice, independent of the number of GGUFs',()=>{
  const owner=site(linux,[7,5,16]).workers[1];
  const files=owner.segments.map(i=>manifest.banks[i].file);
  const [model,secondModel,thirdModel]=files;
  assert.equal(files.length,3);
  assert.deepEqual(workerArguments(owner,model,2,{secondModel,thirdModel}),
    [model,owner.device,'2',routed.slice(12).join(','),secondModel,thirdModel]);
  for(const options of [{},{secondModel},{thirdModel},{secondModel,thirdModel:model},{secondModel,thirdModel,interop:true}])
    assert.throws(()=>workerArguments(owner,model,2,options));
  for(const change of [{layerCounts:undefined},{blocks:owner.blocks.slice(1)},{segments:[1,3,2]},
    {blocks:owner.blocks.toReversed()},{strictGpu:false},{device:'CPU'}])
    assert.throws(()=>workerArguments({...owner,...change},model,2,{secondModel,thirdModel}));
  const ready=Buffer.alloc(24);
  ready.write('RDG3');ready.writeUInt32LE(owner.context,8);ready.writeBigUInt64LE(1024n,16);
  ready.writeUInt32LE(16,4);
  assert.equal(segmentReady(ready,owner).cacheBytes,1024);
  ready.writeUInt32LE(21,4);
  assert.throws(()=>segmentReady(ready,owner));
});

// Simulate the already authenticated registration stream in memory.
function channel(input,output) {
  return {read:reader(input,true),socket:{write:(b,done)=>output.write(b,done),destroy:()=>output.end()}};
}

function launchSession(lin,ack) {
  const hello=gpuHello(manifest,lin.owners);
  return {read:async n=>n===hello.length?hello:null,
    socket:{write:(b,done)=>{assert.deepEqual(b,hello);ack();done();},destroy(){}}};
}

const returnSite=(config,returnHead=true)=>siteConfig({...config,profile,layerCounts:[9,9,10]},
  16384,4096,{rows:16,depth:12,returnHead});

test('both supervisors and the final native worker must agree on head return',()=>{
  const head=returnSite(windows).owners,full=returnSite(windows,false).owners;
  verifyGpuHello(gpuHello(manifest,head),manifest,returnSite(linux).owners);
  for(const [left,right] of [[head,full],[full,head]]) {
    assert.throws(()=>verifyGpuHello(gpuHello(manifest,left),manifest,right),/mismatch/);
    assert.throws(()=>validateGroups(left.with(2,right[2]),profile),/worker group/);
  }
  assert.throws(()=>validateGroups(head,'iq2'),/return mode/);
  const ack=Buffer.alloc(24);
  ack.write('RDG3');ack.writeUInt32LE(10,4);ack.writeUInt32LE(32768,8);
  ack[13]=16;ack[14]=7;ack.writeBigUInt64LE(1024n,16);
  assert.throws(()=>segmentReady(ack,head[2]),/arithmetic/);
  ack[12]=2;
  assert.equal(segmentReady(ack,head[2]).cacheBytes,1024);
  assert.throws(()=>segmentReady(ack,full[2]),/arithmetic/);
});

test('head route requires a verified tail and refuses a full-return hello before loading',async t=>{
  const dir=await artifacts(t,true),lin=returnSite(linux);
  const start=()=>startGpuListener(manifest,lin,dir,()=>assert.fail('unexpected launch'),
    launchSession(returnSite(linux,false),()=>assert.fail('unexpected acknowledgement')));
  lin.verifyShard=async part=>part!=='tail';
  await assert.rejects(start(),/Wrong MXFP4 output stage/);
  lin.verifyShard=async part=>part==='tail'?'unchecked':true;
  await assert.rejects(start(),/Wrong MXFP4 output stage/);
  lin.verifyShard=async()=>true;
  await assert.rejects((await start()).done,/mismatch/);
  await truncate(join(dir,gpuTail.file),1);
  await assert.rejects(start(),/Wrong MXFP4 output stage/);
});

test('the Linux supervisor refuses to forward full residuals on a head route',async t=>{
  const dir=await artifacts(t,true),lin=returnSite(linux);
  lin.verifyShard=async()=>true;
  const raw=Buffer.alloc(16);
  raw.write('MSG1');raw.writeUInt32LE(1,4);
  raw.writeUInt32LE(lin.workers[0].blocks[0],8);raw.writeUInt32LE(1,12);
  const messages=[gpuHello(manifest,lin.owners),raw,Buffer.alloc(segmentRowBytes)];
  let sent=0;
  const stream={read:async()=>messages.shift()??null,socket:{write(_b,done){sent++;done();},destroy(){}}};
  const fullOnly=()=>({ready(){},close(){},async compute(frame){return frame;}});
  const listener=await startGpuListener(manifest,lin,dir,fullOnly,stream);
  await assert.rejects(listener.done,/Wrong GPU return length/);
  assert.equal(sent,1); // handshake only
});

test('only the last Linux GPU returns head rows, including pipelined prefill and rollback',async t=>{
  const dir=await artifacts(t,true),win=returnSite(windows),lin=returnSite(linux);
  const verified=[],launched=[],up=new PassThrough(),down=new PassThrough();
  lin.verifyShard=async(part,path,bank)=>{
    verified.push(part);
    if(part!=='tail') return sha(await readFile(path))===bank.sha256;
    assert.equal(path,join(dir,gpuTail.file));
    assert.deepEqual(bank,gpuTail);
    return true;
  };
  const open=(owner,file,threads,options)=>{
    launched.push(owner.index);
    const final=owner.index===2;
    assert.equal(options.tailPath,final?join(dir,gpuTail.file):undefined);
    return {ready(){},close(){},async compute(frame,size){
      const rows=frame.readUInt32LE(12)&65535;
      assert.equal(frame.length,16+rows*36864);
      assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
      assert.equal(size,16+rows*(final?12288:36864));
      frame.writeFloatLE(frame.readFloatLE(16)+owner.blocks.length,16);
      return frame.subarray(0,size);
    }};
  };
  const coordinator=channel(down,up),read=coordinator.read;
  let wrongWidth=false;
  coordinator.read=async(...args)=>{
    const received=await read(...args);
    return wrongWidth?Buffer.concat([received,Buffer.alloc(segmentRowBytes-headRowBytes)]):received;
  };
  const listener=await startGpuListener(manifest,lin,dir,open,channel(up,down));
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,win,dir,open,coordinator,12);
  t.after(()=>route.close());
  assert.equal(route.returnHead,true);
  assert.deepEqual(launched.sort(),[0,1,2]);
  assert.deepEqual(verified,[1,2,3,'tail']);
  let seq=0;
  const exchange=async(pos,rows)=>{
    const frame=Buffer.alloc(16+rows*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(++seq,4);frame.writeUInt32LE(routed[0],8);
    frame.writeUInt32LE(pos*65536+rows,12);
    const reply=await route.compute(frame);
    assert.equal(reply.length,16+rows*headRowBytes);
    assert.deepEqual(reply.subarray(0,16),frame.subarray(0,16));
    assert.equal(reply.readFloatLE(16),28);
  };
  route.begin(profiles.loopback);
  await exchange(0,16);
  await exchange(16384,8);
  const ledger=route.begin(profiles.loopback);
  await Promise.all(Array.from({length:12},(_,i)=>exchange(i*16,16)));
  await exchange(192,8);
  await exchange(194,4);
  const result=ledger.finish({promptTokens:192,generatedTokens:7,
    steps:[{draft:7,committed:2,replay:0},{draft:3,committed:4,replay:0}]});
  assert.equal(result.expertCalls,14*28);
  assert.equal(result.upBytes,14*16+204*36864);
  assert.equal(result.downBytes,14*16+204*12288);
  // The coordinator must also reject an oversized response on receipt.
  wrongWidth=true;
  route.begin(profiles.loopback);
  await assert.rejects(exchange(0,1),/Wrong expert reply/);
  await listener.done;
});

test('both workers load concurrently after admission and acknowledge once both are ready',async t=>{
  const dir=await artifacts(t),lin=site(linux,[9,9,10]);
  const events=[],timings=[];
  lin.beforeLaunch=()=>events.push('admitted');
  lin.afterLaunch=()=>events.push('verified');
  process.env.MOENET_GPU_TIMING='1';
  t.after(()=>{process.env.MOENET_GPU_TIMING='0';});
  t.mock.method(console,'error',(tag,details)=>{
    if(tag==='MOENET_GPU_LOAD') timings.push(JSON.parse(details));
  });
  const second=Promise.withResolvers();
  const open=({index},file,threads,options)=>{
    assert.equal(options.demand,true);
    events.push('launch'+index);
    return {async ready(){
      if(index===1) await second.promise;
      else second.resolve();
      events.push('ready'+index);
    },close(){events.push('close'+index);}};
  };
  const listener=await startGpuListener(manifest,lin,dir,open,launchSession(lin,()=>events.push('ack')));
  await listener.done;
  assert.deepEqual(events,['admitted','launch1','launch2','ready2','ready1','verified','ack','close1','close2']);
  assert.deepEqual(timings.map(t=>t.index),[2,1]);
  assert.ok(timings.every(t=>t.loadMs>=0&&t.hostFreeBytesBefore>=0&&t.hostFreeBytesAfter>=0));
});

for(const failure of ['admission','spawn','readiness','cache']) test(
  'a GPU '+failure+' failure closes launched workers and prevents a late acknowledgement',async t=>{
    const dir=await artifacts(t),lin=site(linux,[9,9,10]),opened=[],closed=[];
    const fail=()=>{throw Error(failure);};
    if(failure==='admission') lin.beforeLaunch=fail;
    if(failure==='cache') lin.afterLaunch=fail;
    const late=Promise.withResolvers();
    let acknowledged=false;
    const open=({index})=>{
      if(index===2&&failure==='spawn') fail();
      opened.push(index);
      return {async ready(){
        if(failure!=='readiness') return;
        if(index===2) fail();
        await late.promise;
      },close(){closed.push(index);}};
    };
    const listener=await startGpuListener(manifest,lin,dir,open,launchSession(lin,()=>{acknowledged=true;}));
    await assert.rejects(listener.done,new RegExp(failure));
    late.resolve();
    await listener.close();
    assert.deepEqual(opened,failure==='admission'?[]:failure==='spawn'?[1]:[1,2]);
    assert.deepEqual(closed,opened);
    assert.equal(acknowledged,false);
  });

for(const counts of [[7,10,11],[7,5,16],[7,16,5],[9,9,10],[14,7,7]]) test('ordered GPU route '+counts.join('/')+
    ' verifies a shared GGUF once and visits all layers through a rollback',async t=>{
  const dir=await artifacts(t),win=site(windows,counts),lin=site(linux,counts);
  const verified=[],launched=[],visits=new Map(),wide=counts[0]>7;
  if(wide) for(const site of [win,lin]) for(const owner of site.owners) {
    owner.warmPrefix=16384;
    owner.outputCap=1024;
  }
  lin.verifyShard=async(part,path,bank)=>{
    verified.push(part);
    return sha(await readFile(path))===bank.sha256;
  };
  const open=(owner,file,threads,options)=>{
    const paths=owner.segments.map(part=>join(dir,manifest.banks[part].file));
    assert.deepEqual(workerArguments(owner,file,threads,options),
      [paths[0],owner.device,'2',owner.blocks.join(','),...paths.slice(1)]);
    launched.push(owner.index);
    return {async ready(){},async close(){},async compute(frame){
      const seq=frame.readUInt32LE(4);
      assert.equal(frame.readUInt32LE(8),owner.blocks[0]);
      visits.set(seq,[...(visits.get(seq)??[]),...owner.blocks]);
      frame.writeFloatLE(frame.readFloatLE(16)+owner.blocks.length,16);
      return frame;
    }};
  };
  const up=new PassThrough(),down=new PassThrough();
  const listener=await startGpuListener(manifest,lin,dir,open,channel(up,down));
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,win,dir,open,channel(down,up),3);
  t.after(()=>route.close());
  const send=async(seq,pos,rows)=>{
    const frame=Buffer.alloc(16+rows*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(routed[0],8);
    frame.writeUInt32LE(pos*65536+rows,12);
    const reply=await route.compute(frame);
    assert.deepEqual(reply.subarray(0,16),frame.subarray(0,16));
    assert.equal(reply.readFloatLE(16),28);
    assert.deepEqual(visits.get(seq),routed);
  };
  // Startup frames keep the connection sequence. The new recorder starts
  // at the next prefill with no startup rows, calls or WAN bytes.
  route.begin(profiles.loopback);
  const startup=wide?[[0,8],[16376,8],[16384,4],[16385,4],[16389,3],[16392,2],[16394,1]]:
    [[0,8],[8,4],[9,3],[10,2],[11,1]];
  let seq=0;
  for(const [pos,rows] of startup) await send(++seq,pos,rows);
  for(let n=0;n<(wide?2:1);n++) {
    const ledger=route.begin(profiles.loopback);
    await Promise.all([send(++seq,0,8),send(++seq,8,8),send(++seq,16,8)]);
    await send(++seq,24,4);await send(++seq,26,2);
    const report=ledger.finish({promptTokens:24,generatedTokens:5,steps:[
      {draft:3,committed:2,replay:0},{draft:1,committed:2,replay:0}]});
    assert.equal(report.expertCalls,5*28);
    assert.deepEqual(report.groupPositions,[0,8,16,24,26]);
    assert.equal(report.upBytes,5*16+30*segmentRowBytes);
    assert.deepEqual(report.workers.map(w=>w.blocks.length),counts);
  }
  assert.deepEqual(launched.sort(),[0,1,2]);
  assert.deepEqual(verified,counts[0]===14?[2,3]:[1,2,3]);
  await assert.rejects(route.rebalance(),/not negotiated/);
  await route.close();
  await listener.done;
});

test('resident GPU rebalancing retains sequence or reopens a changed placement on the same stream',async t=>{
  const dir=await artifacts(t),up=new PassThrough(),down=new PassThrough();
  const coordinator=channel(down,up),peer=channel(up,down),events=[];
  const open=owner=>({
    async ready(){events.push('open'+owner.index);},
    async close(){events.push('close'+owner.index);},
    async compute(frame){
      frame.writeFloatLE(frame.readFloatLE(16)+owner.blocks.length,16);
      return frame;
    }
  });
  let reload=false;
  peer.rebalance=async()=>{
    await send(peer.socket,Buffer.from('ready'));
    return (await peer.read(1))[0]===1;
  };
  coordinator.rebalance=async()=>{
    assert.equal(String(await coordinator.read(5)),'ready');
    await send(coordinator.socket,Buffer.from([Number(reload)]));
    return reload;
  };
  const start=async counts=>{
    const listener=await startGpuListener(manifest,site(linux,counts),dir,open,peer);
    t.after(()=>listener.close());
    const route=await connectGpuSite(manifest,site(windows,counts),dir,open,coordinator,3);
    t.after(()=>route.close());
    const request=async seq=>{
      const ledger=route.begin(profiles.loopback);
      const frames=[0,1,2].map(i=>{
        const frame=Buffer.alloc(16+segmentRowBytes);
        frame.write('MSG1');frame.writeUInt32LE(seq+i,4);frame.writeUInt32LE(routed[0],8);
        frame.writeUInt32LE(i*65536+1,12);
        return route.compute(frame);
      });
      await assert.rejects(route.rebalance(),/completed request/);
      for(const reply of await Promise.all(frames)) assert.equal(reply.readFloatLE(16),28);
      await assert.rejects(route.rebalance(),/completed request/);
      const report=ledger.finish({promptTokens:3,generatedTokens:1});
      assert.deepEqual(report.workers.map(w=>w.blocks.length),counts);
      assert.equal(report.upBytes,3*(16+segmentRowBytes));
    };
    return {listener,route,request};
  };
  const first=await start([5,11,12]);
  await first.request(1);
  const check=first.route.rebalance();
  await assert.rejects(first.route.rebalance(),/completed request/);
  assert.throws(()=>first.route.begin(profiles.loopback),/unavailable/);
  await assert.rejects(first.route.compute(Buffer.alloc(16)),/concurrent/);
  assert.equal(await check,false);
  await first.request(4);
  assert.equal(events.length,3);
  reload=true;
  assert.equal(await first.route.rebalance(),true);
  assert.deepEqual(await first.listener.done,{reload:true});
  assert.throws(()=>first.route.begin(profiles.loopback),/unavailable/);
  await first.route.close();
  await first.listener.close();
  assert.deepEqual(events.slice(3).sort(),['close0','close1','close2']);
  assert.ok(!up.writableEnded&&!down.writableEnded);
  const second=await start([9,9,10]);
  await second.request(1);
  await second.route.close();
  await second.listener.done;
  assert.equal(events.length,12);
  assert.ok(up.writableEnded&&down.writableEnded);
});

test('a stale rebalancing marker cannot start a GPU placement check',async t=>{
  const dir=await artifacts(t),lin=site(linux,[7,10,11]);
  const open=()=>({ready(){},close(){}});
  const stream=launchSession(lin,()=>{});
  const hello=stream.read;
  stream.read=async n=>{
    if(n!==16) return hello(n);
    const stale=Buffer.alloc(16);
    stale.write('MNR1');stale.writeUInt32LE(1,4);
    return stale;
  };
  stream.rebalance=()=>assert.fail('No request has completed');
  const listener=await startGpuListener(manifest,lin,dir,open,stream);
  await assert.rejects(listener.done,/Unexpected GPU rebalance marker/);
});

test('an invalid placement decision closes both stages without attempting another prompt',async t=>{
  const dir=await artifacts(t),up=new PassThrough(),down=new PassThrough();
  const coordinator=channel(down,up),peer=channel(up,down),closed=[];
  const open=owner=>({ready(){},async compute(frame){return frame;},close(){closed.push(owner.index);}});
  peer.rebalance=async()=>false;
  coordinator.rebalance=async()=>undefined;
  const counts=[7,10,11];
  const listener=await startGpuListener(manifest,site(linux,counts),dir,open,peer);
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,site(windows,counts),dir,open,coordinator);
  t.after(()=>route.close());
  const ledger=route.begin(profiles.loopback);
  const frame=Buffer.alloc(16+segmentRowBytes);
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(routed[0],8);frame.writeUInt32LE(1,12);
  await route.compute(frame);
  ledger.finish({promptTokens:1,generatedTokens:1});
  await assert.rejects(route.rebalance(),/Invalid GPU rebalance decision/);
  await listener.done;
  assert.ok(up.writableEnded&&down.writableEnded);
  assert.deepEqual(closed.sort(),[0,1,2]);
  assert.throws(()=>route.begin(profiles.loopback),/unavailable/);
});

test('a corrupt common shard or a failed local verifier stops launch',async t=>{
  const dir=await artifacts(t),lin=site(linux,[7,10,11]);
  const launch=()=>startGpuListener(manifest,lin,dir,()=>assert.fail('unexpected launch'),{});
  await writeFile(join(dir,manifest.banks[2].file),'!');
  await assert.rejects(launch(),/Wrong GPU shard 2/);
  lin.verifyShard=async part=>part!==2;
  await assert.rejects(launch(),/Wrong GPU shard 2/);
  lin.verifyShard=async()=>{};
  await assert.rejects(launch(),/Wrong GPU shard 1/);
  lin.verifyShard=async()=>{throw Error('local attestation changed');};
  await assert.rejects(launch(),/local attestation changed/);
});
