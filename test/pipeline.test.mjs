import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {createConnection} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {gpuHello,helloBytes,verifyGpuHello} from '../runtime/wan/chain-protocol.mjs';
import {dialChain,listenChain} from '../runtime/wan/chain-tls.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {checkPrefill} from '../runtime/wan/decoder.mjs';
import {lanes,maxPipeline,pipelineDepth} from '../runtime/wan/lanes.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit,send} from '../runtime/wan/peer.mjs';
import {reader,startCluster} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {runSite} from '../tools/gpu-sites.mjs';

process.env.MOENET_GPU_TIMING='0'; // One test below turns the timing lines on.
const host='127.0.0.1',timeoutMs=10000,rows=8;
const wide={tokens:16384,limits:{rows:16,depth:16}};
const sha=b=>createHash('sha256').update(b).digest('hex');

async function deployment(t,{profile='iq2',dual=false,tokens,limits}={}) {
  const model=gpuModel(profile);
  const dir=await mkdtemp(join(tmpdir(),'moenet-pipeline-'));
  t.after(()=>rm(dir,{recursive:true}));
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await writeFile(join(dir,file),String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  async function plan(site) {
    const suffix=dual?'-2gpu':'';
    const config=JSON.parse(await readFile(new URL('../examples/gpu-'+site+suffix+'.json',import.meta.url),'utf8'));
    config.network.linux.bind.host=config.network.linux.advertise.host=host;
    return siteConfig({...config,profile,dir,tls:dir},tokens,undefined,limits);
  }
  const windows=await plan('windows'),linux=await plan('linux');
  const tls=await labTls(1,true);
  t.after(()=>tls.close());
  Object.assign(linux.endpoint,tls.workers[0],{clientName:tls.clientName,port:0,timeoutMs});
  Object.assign(windows.endpoint,tls.client,{servername:tls.workers[0].name,timeoutMs});
  return {dir,manifest,windows,linux};
}

function frame(seq,position=(seq-1)*rows,n=rows) {
  const b=Buffer.alloc(16+n*segmentRowBytes);
  b.write('MSG1');
  b.writeUInt32LE(seq,4);
  b.writeUInt32LE(routed[0],8);
  b.writeUInt32LE(position*65536+n,12);
  b.writeFloatLE(seq,16);
  return b;
}
const served=(b,by=28)=>{
  const out=Buffer.from(b);
  out.writeFloatLE(b.readFloatLE(16)+by,16);
  return out;
};

// Stand-in GPU. Adds 14 per site and records the order and overlap it sees.
function stage(log,{ms=0,hold}={}) {
  return ()=>({
    async ready(){},
    async compute(b) {
      const seq=b.readUInt32LE(4);
      assert.equal(log.busy??0,0,'one frame at a time per GPU');
      log.busy=1;
      (log.started??=[]).push(seq);
      if(ms) await delay(ms);
      if(hold) await hold(seq);
      log.busy=0;
      b.writeFloatLE(b.readFloatLE(16)+14,16);
      return b;
    },
    async close(){log.closed=true;}
  });
}

// A remote site under test control. It speaks the real TLS session and hello.
async function scripted(t,{manifest,windows,linux},serve) {
  const listener=await listenChain(linux.endpoint);
  windows.endpoint.port=listener.port;
  const done=(async()=>{
    const socket=await listener.accept(),read=reader(socket,true);
    const hello=await read(helloBytes);
    verifyGpuHello(hello,manifest,linux.owners);
    await send(socket,hello);
    const width=linux.owners[0].rows??rows;
    await serve({socket,next:()=>read(16+width*segmentRowBytes),read});
  })();
  done.catch(()=>{});
  t.after(()=>listener.close());
  return {done};
}
const answer=b=>{
  const out=Buffer.from(b);
  out.writeUInt32LE(routed[0],8);
  return out;
};
const settle=jobs=>limit(Promise.allSettled(jobs),5000);

test('native coordinator confirms depth and warm-up before accepting a trial',()=>{
  checkPrefill({},1,false);
  checkPrefill({pipeline:5,warmup:true},5,true);
  assert.throws(()=>checkPrefill({},1,true),/warm-up/);
  assert.throws(()=>checkPrefill({pipeline:5,warmup:false},5,true),/warm-up/);
  assert.throws(()=>checkPrefill({pipeline:1,warmup:true},5,true),/pipelined/);
  checkPrefill({batchRows:16},1,false,16);
  for(const stale of [{},{batchRows:8}]) assert.throws(()=>checkPrefill(stale,1,false,16),/16 prompt rows/);
});

test('pipeline depth is an integer from 1 through 16',()=>{
  assert.equal(pipelineDepth(),1);
  assert.equal(pipelineDepth(maxPipeline),16);
  for(const bad of [0,17,1.5,'2',NaN,null]) assert.throws(()=>pipelineDepth(bad),/depth/);
});

test('a lane keeps order and the first failure stops everything behind it',async()=>{
  const flow=lanes(),enter=flow.lane(),seen=[];
  const jobs=[5,1,3].map(ms=>enter(async()=>{await delay(ms);seen.push(ms);return ms;}));
  assert.deepEqual(await Promise.all(jobs),[5,1,3]);
  assert.deepEqual(seen,[5,1,3]);
  const bad=enter(async()=>{throw Error('first');}),later=enter(async()=>seen.push('never'));
  await assert.rejects(bad,/first/);
  await assert.rejects(later,/first/);
  flow.fail(Error('second'));
  assert.equal(flow.error.message,'first');
  await assert.rejects(flow.guard(new Promise(()=>{})),/first/);
  assert.equal(seen.length,3);
});

test('a deep route must match the depth in the site handshake before opening workers',async t=>{
  const {windows,manifest,dir}=await deployment(t,wide);
  const channel={socket:{write(){assert.fail('unexpected handshake');},destroy(){}}};
  const connect=depth=>connectGpuSite(manifest,windows,dir,stage({}),channel,depth);
  for(const depth of [1,8,9,15]) await assert.rejects(connect(depth),/pipeline depth.*handshake/);
  for(const owner of windows.owners) delete owner.depth;
  await assert.rejects(connect(16),/pipeline depth.*handshake/);
});

for(const depth of [1,2,4,8,16]) {
  test('ordered replies, positions and values at depth '+depth,async t=>{
    const lab=await deployment(t,depth===16?wide:undefined),local={},remote={};
    const width=lab.windows.owners[0].rows??rows;
    const listener=await startGpuListener(lab.manifest,lab.linux,lab.dir,stage(remote,{ms:3}));
    t.after(()=>listener.close());
    lab.windows.endpoint.port=listener.port;
    const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage(local,{ms:2}),undefined,depth);
    const report=route.begin(profiles.loopback),count=24,active=new Set();
    let peak=0;
    for(let seq=1;seq<=count;seq++) {
      if(active.size===depth) await Promise.race(active);
      const input=frame(seq,(seq-1)*width,width);
      const job=route.compute(input).then(reply=>{
        assert.ok(reply.equals(served(input)));
        active.delete(job);
        return seq;
      });
      active.add(job);
      peak=Math.max(peak,active.size);
    }
    await Promise.all(active);
    assert.equal(peak,depth);
    const order=Array.from({length:count},(_,i)=>i+1);
    assert.deepEqual(local.started,order);
    assert.deepEqual(remote.started,order);
    const network=report.finish({promptTokens:count*width,generatedTokens:1,steps:[]});
    assert.deepEqual(network.groupPositions,order.map(i=>(i-1)*width));
    assert.deepEqual(network.groupRows,order.map(()=>width));
    await route.close();
    await limit(listener.done,timeoutMs);
  });
}

test('timing lines keep their depth 1 fields and add overlap fields only when pipelined',async t=>{
  t.after(()=>{process.env.MOENET_GPU_TIMING='0';});
  const base=['seq','pos','rows','bytes','replyBytes','gapMs','workerMs','writeMs','replyMs','tailMs','maxGapMs','checkMs'];
  for(const depth of [1,3]) {
    delete process.env.MOENET_GPU_TIMING;
    const lab=await deployment(t),lines=[],ends=[];
    // The route reads the clock at the end of a batch and then prints its line in the same step.
    // So the last reading is that end, however late a busy machine resumes this test.
    const now=performance.now.bind(performance);
    let reading;
    const clock=t.mock.method(performance,'now',()=>reading=now());
    const mock=t.mock.method(console,'error',(tag,data)=>{
      if(tag!=='MOENET_GPU_EXCHANGE') return;
      ends.push(reading);
      lines.push(JSON.parse(data));
    });
    const listener=await startGpuListener(lab.manifest,lab.linux,lab.dir,stage({},{ms:20}));
    t.after(()=>listener.close());
    lab.windows.endpoint.port=listener.port;
    const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage({},{ms:10}),undefined,depth);
    t.after(()=>route.close());
    for(const start of [0,6]) {
      route.begin(profiles.loopback);
      for(let i=0;i<6;i+=depth) await Promise.all(Array.from({length:depth},(_,j)=>route.compute(frame(start+i+j+1))));
    }
    mock.mock.restore();
    clock.mock.restore();
    assert.deepEqual(lines.map(l=>l.seq),Array.from({length:12},(_,i)=>i+1));
    for(const [i,l] of lines.entries()) {
      assert.deepEqual(Object.keys(l),depth===1?base:[...base,'depth','inFlight','queueMs','cycleMs']);
      assert.equal(l.pos,i*rows);
      for(const key of ['workerMs','writeMs','replyMs','tailMs','maxGapMs','checkMs']) assert.ok(l[key]>=0,key);
      // Each request starts its own series.
      assert.equal(l.gapMs===null,i%6===0);
      if(depth===1) {if(i%6) assert.ok(l.gapMs>=0);continue;}
      assert.equal(l.depth,3);
      assert.equal(l.inFlight,i%3+1);
      assert.ok(l.queueMs>=0&&l.queueMs<=l.workerMs);
      // The third batch waits while the local GPU serves the two before it.
      if(i%3===2) assert.ok(l.queueMs>=15,'queueMs '+l.queueMs);
      if(i%6===0) {assert.equal(l.cycleMs,null);continue;}
      if(i%3) assert.ok(l.gapMs<0,'overlapping batches have a negative gap');
      const elapsed=l.gapMs+l.workerMs+l.writeMs+l.replyMs+l.checkMs;
      assert.ok(Math.abs(l.cycleMs-elapsed)<0.01,'one definition at every depth');
      assert.ok(Math.abs(l.cycleMs-(ends[i]-ends[i-1]))<0.01,'cycleMs is the time between two ends');
    }
    await route.close();
    await limit(listener.done,timeoutMs);
  }
});

test('one frame beyond the depth fails the session',async t=>{
  for(const depth of [1,3]) {
    const lab=await deployment(t),remote={};
    const listener=await startGpuListener(lab.manifest,lab.linux,lab.dir,stage(remote,{ms:50}));
    t.after(()=>listener.close());
    lab.windows.endpoint.port=listener.port;
    const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage({}),undefined,depth);
    t.after(()=>route.close());
    route.begin(profiles.loopback);
    const jobs=Array.from({length:depth},(_,i)=>route.compute(frame(i+1)));
    for(const j of jobs) j.catch(()=>{});
    await assert.rejects(route.compute(frame(depth+1)),/concurrent/);
    assert.throws(()=>route.begin(profiles.loopback),/still active/);
  }
});

test('depth 1 sends nothing until the previous reply arrives',async t=>{
  const lab=await deployment(t);
  const early=[];
  const {done}=await scripted(t,lab,async({socket,next})=>{
    const first=await next();
    socket.once('data',()=>early.push('data'));
    const waiting=next();
    await delay(100);
    assert.deepEqual(early,[]);
    await send(socket,answer(first));
    await send(socket,answer(await waiting));
  });
  await delay(0);
  const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage({}));
  t.after(()=>route.close());
  assert.equal(route.depth,1);
  route.begin(profiles.loopback);
  await route.compute(frame(1));
  await route.compute(frame(2));
  await done;
});

// Each fault hits the oldest of four frames in flight. All four must reject,
// the local GPU must be released, and later frames must not be accepted.
const faults={
  'an echoed remote block header':async({socket,next})=>{
    await send(socket,await next());
  },
  'swapped replies':async({socket,next})=>{
    const a=await next(),b=await next();
    await send(socket,answer(b));
    await send(socket,answer(a));
  },
  'a wrong position':async({socket,next})=>{
    const a=answer(await next());
    a.writeUInt32LE(a.readUInt32LE(12)+65536*8,12);
    await send(socket,a);
  },
  'a nonfinite result':async({socket,next})=>{
    const a=answer(await next());
    a.writeFloatLE(NaN,400);
    await send(socket,a);
  },
  'a peer dropping mid-flight':async({socket,next})=>{
    await next();
    await next();
    socket.destroy();
  },
  'a peer dropping within a reply':async({socket,next})=>{
    await send(socket,answer(await next()).subarray(0,1000));
    socket.destroy();
  }
};
for(const [name,serve] of Object.entries(faults)) {
  test('fails closed on '+name,async t=>{
    const lab=await deployment(t),local={};
    await scripted(t,lab,serve);
    const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage(local),undefined,4);
    t.after(()=>route.close());
    route.begin(profiles.loopback);
    const results=await settle([1,2,3,4].map(i=>route.compute(frame(i))));
    assert.ok(results.every(r=>r.status==='rejected'),JSON.stringify(results.map(r=>r.status)));
    if(name==='an echoed remote block header') assert.match(results[0].reason.message,/Wrong expert reply or sequence/);
    assert.equal(local.closed,true);
    await assert.rejects(route.compute(frame(5)));
  });
}

test('a bad first reply rejects all 16 wide batches in flight and closes the route',async t=>{
  const lab=await deployment(t,wide),local={};
  const {depth,rows:width}=wide.limits;
  const {done}=await scripted(t,lab,async({socket,next})=>{
    let last;
    for(let seq=1;seq<=depth;seq++) {
      last=await next();
      assert.equal(last.readUInt32LE(4),seq);
    }
    await send(socket,answer(last));
  });
  const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage(local),undefined,depth);
  t.after(()=>route.close());
  route.begin(profiles.loopback);
  const results=await settle(Array.from({length:depth},(_,i)=>route.compute(frame(i+1,i*width,width))));
  await done;
  for(const r of results) {
    assert.equal(r.status,'rejected');
    assert.match(r.reason.message,/Wrong expert reply or sequence/);
  }
  assert.ok(local.closed);
  await assert.rejects(route.compute(frame(depth+1,depth*width,width)));
});

test('a duplicate reply is delivered once and then ends the session',async t=>{
  const lab=await deployment(t);
  await scripted(t,lab,async({socket,next})=>{
    const a=answer(await next());
    await send(socket,a);
    await send(socket,a);
  });
  const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage({}),undefined,4);
  t.after(()=>route.close());
  route.begin(profiles.loopback);
  const results=await settle([1,2,3,4].map(i=>route.compute(frame(i))));
  assert.deepEqual(results.map(r=>r.status),['fulfilled','rejected','rejected','rejected']);
});

test('the remote site rejects a gap or a repeat in the pipelined sequence',async t=>{
  for(const order of [[1,3],[1,1],[2]]) {
    const lab=await deployment(t),remote={};
    const listener=await startGpuListener(lab.manifest,lab.linux,lab.dir,stage(remote));
    t.after(()=>listener.close());
    lab.windows.endpoint.port=listener.port;
    const socket=await dialChain(lab.windows.endpoint),read=reader(socket,true);
    const hello=gpuHello(lab.manifest,lab.windows.owners);
    await send(socket,hello);
    await read(helloBytes);
    for(const seq of order) {
      const b=frame(seq);
      b.writeUInt32LE(lab.linux.owners[1].blocks[0],8);
      socket.write(b,()=>{});
    }
    await assert.rejects(limit(listener.done,timeoutMs),/sequence/);
    assert.ok(!remote.started?.includes(3)&&!remote.started?.includes(2));
    socket.destroy();
  }
});

test('closing the coordinator cancels every frame in flight on both sites',async t=>{
  const lab=await deployment(t),local={},remote={};
  const never=new Promise(()=>{});
  const listener=await startGpuListener(lab.manifest,lab.linux,lab.dir,stage(remote,{hold:()=>never}));
  t.after(()=>listener.close());
  lab.windows.endpoint.port=listener.port;
  const route=await connectGpuSite(lab.manifest,lab.windows,lab.dir,stage(local),undefined,4);
  route.begin(profiles.loopback);
  const jobs=[1,2,3,4].map(i=>route.compute(frame(i)));
  const outcome=settle(jobs);
  while(!remote.started) await delay(1);
  await route.close();
  assert.ok((await outcome).every(r=>r.status==='rejected'));
  await listener.close();
  await assert.rejects(limit(listener.done,timeoutMs));
  assert.deepEqual(remote.started,[1]);
  assert.ok(local.closed&&remote.closed);
});

test('stopping a full 16-batch listener cancels a blocked first worker without waiting for its deadline',async t=>{
  const {manifest,linux,dir}=await deployment(t,wide),remote={};
  const {depth,rows:width}=wide.limits;
  const hello=gpuHello(manifest,linux.owners),packets=[hello];
  for(let i=0;i<depth;i++) {
    const b=frame(i+1,i*width,width);
    b.writeUInt32LE(linux.owners[1].blocks[0],8);
    packets.push(b.subarray(0,16),b.subarray(16));
  }
  const full=Promise.withResolvers(),blocked=new Promise(()=>{});
  const channel={
    socket:{write(b,done){assert.deepEqual(b,hello);done();},destroy(){}},
    async read(n) {
      const packet=packets.shift();
      assert.equal(packet?.length,n);
      if(!packets.length) full.resolve();
      return packet;
    }
  };
  const listener=await startGpuListener(manifest,linux,dir,stage(remote,{hold:()=>blocked}),channel);
  t.after(()=>listener.close());
  await limit(full.promise,5000);
  await delay(0);
  await listener.close();
  await assert.rejects(limit(listener.done,1000),/listener closed/);
  assert.deepEqual(remote.started,[1]);
  assert.ok(remote.closed);
});

for(const [profile,segments,offsets] of [
  ['iq2',[[0,1],[2],[3]],[0,14,21]],
  ['mxfp4',[[0],[1],[2,3]],[0,7,14]]
]) {
  test(profile+' overlaps two Linux GPUs without reordering at depth 4',async t=>{
    const {manifest,dir,windows,linux}=await deployment(t,{profile,dual:true});
    assert.deepEqual(windows.owners,linux.owners);
    assert.deepEqual(windows.owners.map(o=>o.segments),segments);
    const visits=[[],[],[]],both=Promise.withResolvers();
    let waiting=0;
    const open=({index,blocks})=>({
      async ready(){},async close(){},
      async compute(b) {
        const seq=b.readUInt32LE(4);
        visits[index].push([seq,b.readUInt32LE(8),b.readFloatLE(16)]);
        // Require adjacent frames to be on different GPUs at the same time.
        if((index===1&&seq===2)||(index===2&&seq===1)) {
          if(++waiting===2) both.resolve();
          await limit(both.promise,timeoutMs/2);
        }
        b.writeFloatLE(b.readFloatLE(16)+blocks.length,16);
        return b;
      }
    });
    const listener=await startGpuListener(manifest,linux,dir,open);
    t.after(()=>listener.close());
    windows.endpoint.port=listener.port;
    const route=await connectGpuSite(manifest,windows,dir,open,undefined,4);
    t.after(()=>route.close());
    route.begin(profiles.loopback);
    const order=[1,2,3,4],inputs=order.map(i=>frame(i)),expected=inputs.map(b=>served(b));
    const replies=await Promise.all(inputs.map(b=>route.compute(b)));
    for(const [i,r] of replies.entries()) assert.ok(r.equals(expected[i]));
    for(const [i,offset] of offsets.entries())
      assert.deepEqual(visits[i],order.map(seq=>[seq,routed[offset],seq+offset]));
  });
}

// The decoder side of the local pipe, with a route that has its own timing.
async function bridge(t,depth,compute) {
  const {windows}=await deployment(t);
  const route={depth,localPipe:true,compute,begin:()=>({finish:()=>({})})};
  const hub=await startCluster(windows.owners,null,null,null,null,route);
  t.after(()=>hub.close());
  hub.begin(profiles.loopback);
  const decoder=createConnection(hub.bridge.pipe);
  decoder.on('error',()=>{});
  await once(decoder,'connect');
  decoder.write(hub.bridge.key);
  t.after(()=>decoder.destroy());
  return {hub,decoder,read:reader(decoder,true)};
}

test('the decoder pipe returns replies in order even if results finish out of order',async t=>{
  const waits=[30,1,10,1];
  const {hub,decoder,read}=await bridge(t,4,async b=>{
    await delay(waits[b.readUInt32LE(4)-1]);
    return served(b);
  });
  const inputs=[1,2,3,4].map(i=>frame(i));
  for(const b of inputs) decoder.write(b);
  for(const b of inputs) assert.ok((await limit(read(b.length),timeoutMs)).equals(served(b)));
  assert.equal(hub.error,null);
});

test('the decoder pipe fails closed beyond its depth, on a sequence gap and on a failed route',async t=>{
  const cases=[
    [2,[1,2,3],()=>new Promise(()=>{}),/depth/],
    [4,[1,3],()=>new Promise(()=>{}),/sequence/],
    [4,[1,2],async()=>{throw Error('remote lost');},/remote lost/],
    [4,[1,2],async b=>frame(b.readUInt32LE(4)+1),/sequence/]
  ];
  for(const [depth,order,compute,expected] of cases) {
    const {hub,decoder}=await bridge(t,depth,compute);
    // The hub may reset the pipe with unread frames. Only the closure matters.
    const closed=new Promise(resolve=>decoder.once('close',resolve));
    decoder.resume();
    for(const seq of order) decoder.write(frame(seq));
    await limit(closed,timeoutMs);
    assert.match(hub.error.message,expected);
  }
});

test('warm-up is limited to Windows execution and both sites check the pipeline range',async t=>{
  const {dir}=await deployment(t);
  const file=join(dir,'site.json');
  for(const site of ['linux','windows']) {
    const config=JSON.parse(await readFile(new URL('../examples/gpu-'+site+'.json',import.meta.url),'utf8'));
    await writeFile(file,JSON.stringify(config));
    const base={config:file,tokens:'16384',execute:true,...(site==='windows'?{out:join(dir,'x.json')}:{})};
    if(site==='linux') await assert.rejects(runSite({...base,'warm-up':true}),/Only Windows/);
    for(const bad of ['0','17','two']) await assert.rejects(runSite({...base,pipeline:bad}),/depth/);
  }
});

test('the binary package contains every module that the packaged commands import',async()=>{
  const root=new URL('../',import.meta.url);
  const source=await readFile(new URL('tools/package-binaries.py',root),'utf8');
  const strings=name=>[...new RegExp('^'+name+' = \\{([^}]*)\\}','m').exec(source)[1].matchAll(/"([^"]+)"/g)].map(m=>m[1]);
  const required=new Set(strings('REQUIRED')),patches=new Set(strings('PATCHES'));
  assert.ok(required.has('docs/late-shaders.md'));
  assert.ok(required.has('runtime/wan/lanes.mjs')&&required.has('runtime/wan/gpu-env.mjs'));
  const pattern=new RegExp('^'+/^RUNTIME = re\.compile\(r"([^"]+)"\)/m.exec(source)[1]+'$');
  const packaged=p=>required.has(p)||(pattern.test(p)&&!patches.has(p.split('/').at(-1).replace(/\.mjs$/,'')));
  const seen=new Set(),queue=['tools/gpu-cli.mjs'];
  while(queue.length) {
    const path=queue.pop();
    if(seen.has(path)) continue;
    seen.add(path);
    assert.ok(packaged(path),path+' is not in the binary package');
    const code=await readFile(new URL(path,root),'utf8');
    for(const [,name] of code.matchAll(/(?:from\s*|import\s*\(?\s*)'(\.{1,2}\/[^']+\.mjs)'/g))
      queue.push(new URL(name,new URL(path,root)).href.slice(root.href.length));
  }
  assert.ok(seen.has('runtime/wan/lanes.mjs')&&seen.has('runtime/wan/gpu-site.mjs'));
});
