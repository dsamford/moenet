import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {mkdir,mkdtemp,readFile,unlink,rmdir,writeFile} from 'node:fs/promises';
import {createConnection,createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {labTls} from '../runtime/wan/lab-tls.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {limit} from '../runtime/wan/peer.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {reader,startCluster} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';

const host='127.0.0.1',context=1048576,timeoutMs=10000;
const sha=b=>createHash('sha256').update(b).digest('hex');

async function deployment(t,count,profile='iq2') {
  const model=gpuModel(profile);
  const root=await mkdtemp(join(tmpdir(),'moenet-grouped-'));
  const dirs={windows:join(root,'windows'),linux:join(root,'linux')},files=[];
  t.after(async()=>{
    for(const f of files) await unlink(f);
    for(const dir of Object.values(dirs)) await rmdir(dir);
    await rmdir(root);
  });
  for(const dir of Object.values(dirs)) await mkdir(dir);
  async function save(dir,name,data) {
    const path=join(dir,name);
    await writeFile(path,data);
    files.push(path);
  }
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await save(i<(profile==='mxfp4'&&count===3?1:2)?dirs.windows:dirs.linux,file,String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  for(const dir of Object.values(dirs)) await save(dir,'manifest.json',JSON.stringify(manifest));
  async function plan(site) {
    const suffix=count===3?'-2gpu':'';
    const url=new URL('../examples/gpu-'+site+suffix+'.json',import.meta.url);
    const config=JSON.parse(await readFile(url,'utf8'));
    config.network.linux.bind.host=host;
    config.network.linux.advertise.host='localhost';
    if(count===3) config.network.windows={bind:{host,port:0}};
    return siteConfig({...config,profile,dir:dirs[site],tls:dirs[site]});
  }
  const windows=await plan('windows'),linux=await plan('linux');
  assert.deepEqual(windows.owners,linux.owners);
  assert.deepEqual([...windows.workers,...linux.workers],windows.owners);
  assert.equal(windows.endpoint.host,'localhost');
  assert.equal(linux.endpoint.host,host);
  if(count===3) assert.equal(windows.endpoint.localAddress,host);
  const tls=await labTls(1,true);
  t.after(()=>tls.close());
  Object.assign(linux.endpoint,tls.workers[0],{clientName:tls.clientName,port:0,timeoutMs});
  Object.assign(windows.endpoint,tls.client,{servername:tls.workers[0].name,timeoutMs});
  return {dirs,manifest,windows,linux};
}

// A loopback port forward keeps TLS intact while making the advertised
// port different from the Linux site's local listener.
async function advertise(t,port) {
  const sockets=new Set();
  let connections=0;
  const server=createServer(client=>{
    connections++;
    const backend=createConnection({host,port});
    for(const s of [client,backend]) {
      sockets.add(s);
      s.on('error',()=>s.destroy());
      s.once('close',()=>{client.destroy();backend.destroy();});
    }
    client.pipe(backend).pipe(client);
  });
  server.listen(0,host);
  await once(server,'listening');
  t.after(async()=>{
    for(const s of sockets) s.destroy();
    await new Promise(resolve=>server.close(resolve));
  });
  return {port:server.address().port,get connections(){return connections;}};
}

for(const [count,profile] of [[2,'iq2'],[3,'iq2'],[3,'mxfp4']]) {
  test(profile+' 28 blocks over one duplex mTLS connection with 1 Windows GPU and '+(count-1)+' Linux GPU(s)',async t=>{
    const {dirs,manifest,windows,linux}=await deployment(t,count,profile);
    const groups=windows.owners;
    // Exercise the coordinator's default telemetry and its opt-out on real frames.
    const prior=process.env.MOENET_GPU_TIMING;
    t.after(()=>{
      if(prior===undefined) delete process.env.MOENET_GPU_TIMING;
      else process.env.MOENET_GPU_TIMING=prior;
    });
    if(count===2) delete process.env.MOENET_GPU_TIMING;
    else process.env.MOENET_GPU_TIMING='0';
    const exchanges=[];
    const error=console.error;
    t.mock.method(console,'error',(tag,data,...rest)=>{
      if(tag==='MOENET_GPU_EXCHANGE') exchanges.push(JSON.parse(data));
      else error(tag,data,...rest);
    });
    assert.deepEqual(groups.map(g=>g.segments),count===2?[[0,1],[2,3]]:profile==='mxfp4'?[[0],[1],[2,3]]:[[0,1],[2],[3]]);
    const opened=[],closed=[],visits=[];
    const open=site=>(owner,path,threads,{secondModel}={})=>{
      const {index,blocks,device,strictGpu,context}=owner;
      opened.push({index,site,path,secondModel,threads,device,blocks,strictGpu,context});
      return {
        async ready(){},
        async compute(frame,bytes) {
          visits.push({index,block:frame.readUInt32LE(8),before:frame.readFloatLE(16),bytes});
          frame.writeFloatLE(frame.readFloatLE(16)+blocks.length,16);
          return frame;
        },
        async close(){closed.push(index);}
      };
    };
    const listener=await startGpuListener(manifest,linux,dirs.linux,open('linux'));
    let route,hub,decoder;
    try {
      const proxy=await advertise(t,listener.port);
      assert.notEqual(proxy.port,listener.port);
      windows.endpoint.port=proxy.port;
      route=await connectGpuSite(manifest,windows,dirs.windows,open('windows'));
      assert.equal(route.localPipe,true);
      hub=await startCluster(groups,null,null,null,null,route);
      assert.equal(hub.bridge.port,undefined);
      assert.match(hub.bridge.pipe,/moenet-[0-9a-f]{32}$/);
      assert.equal(hub.bridge.mask.split('1').length-1,28);
      hub.begin(profiles.loopback);
      decoder=createConnection(hub.bridge.pipe);
      decoder.on('error',()=>{});
      await limit(once(decoder,'connect'),timeoutMs);
      const read=reader(decoder,true);
      decoder.write(hub.bridge.key);
      const batches=[[0,8],[8,4],[10,2]]; // Verify 3 draft tokens, reject after 1 and resume at 10.
      const expected=[];
      let seq=0,total=0;
      for(const [position,rows] of batches) {
        const frame=Buffer.alloc(16+rows*segmentRowBytes);
        frame.write('MSG1');frame.writeUInt32LE(++seq,4);frame.writeUInt32LE(routed[0],8);
        frame.writeUInt32LE(position*65536+rows,12);
        const target=Buffer.from(frame);
        target.writeFloatLE(28,16);
        decoder.write(frame);
        const reply=await limit(read(frame.length),timeoutMs);
        assert.ok(reply.equals(target),'Expected the original header and exactly 28 block contributions');
        let before=0;
        for(const {index,blocks} of groups) {
          expected.push({index,block:blocks[0],before,bytes:frame.length});
          before+=blocks.length;
        }
        total+=frame.length;
      }
      const ledger=hub.end({promptTokens:8,generatedTokens:5,steps:[
        {draft:3,accepted:1,committed:2,replay:0},{draft:1,accepted:1,committed:2,replay:0}]});
      decoder.end();
      await hub.close();
      hub=null;
      await route.close();
      route=null;
      await limit(listener.done,timeoutMs);
      assert.equal(proxy.connections,1);
      const path=i=>join(groups[0].segments.includes(i)?dirs.windows:dirs.linux,manifest.banks[i].file);
      assert.deepEqual(opened.sort((a,b)=>a.index-b.index),groups.map(({index,segments,device,blocks})=>({
        index,site:index?'linux':'windows',path:path(segments[0]),secondModel:segments.length===2?path(segments[1]):undefined,
        threads:2,device,blocks,strictGpu:true,context})));
      assert.deepEqual(closed.sort(),groups.map(g=>g.index));
      assert.deepEqual(visits,expected);
      assert.deepEqual(ledger.groupPositions,[0,8,10]);
      assert.deepEqual(ledger.groupRows,[8,4,2]);
      assert.equal(ledger.expertCalls,28*batches.length);
      assert.deepEqual(ledger.workers.flatMap(w=>w.blocks),routed);
      for(const w of ledger.workers) {
        assert.equal(w.calls,batches.length);
        assert.equal(w.rows,14);
      }
      assert.equal(ledger.upBytes,total);
      assert.equal(ledger.downBytes,total);
      assert.equal(exchanges.length,count===2?batches.length:0);
      for(const [i,entry] of exchanges.entries()) {
        assert.equal(entry.seq,i+1);
        assert.deepEqual([entry.pos,entry.rows],batches[i]);
        assert.equal(entry.bytes,16+entry.rows*segmentRowBytes);
        assert.equal(entry.replyBytes,entry.bytes);
        if(i===0) assert.equal(entry.gapMs,null);
        else assert.ok(Number.isFinite(entry.gapMs)&&entry.gapMs>=0);
        for(const key of ['workerMs','writeMs','replyMs','tailMs','maxGapMs','checkMs'])
          assert.ok(Number.isFinite(entry[key])&&entry[key]>=0,key);
      }
    } finally {
      decoder?.destroy();
      await hub?.close();
      await route?.close();
      await listener.close();
    }
  });
}

test('Linux verifies the second shard on a shared GPU',async t=>{
  const {dirs,manifest,linux}=await deployment(t,2);
  await writeFile(join(dirs.linux,'segment-3.gguf'),'!');
  await assert.rejects(async()=>{
    const listener=await startGpuListener(manifest,linux,dirs.linux,()=>assert.fail('unexpected worker launch'));
    await listener.close();
  },/shard/i);
});

test('a site rejects a peer expecting the Linux GPUs in reverse order',async t=>{
  const {dirs,manifest,windows,linux}=await deployment(t,3);
  const open=()=>({async ready(){},async close(){},async compute(){assert.fail('unexpected compute');}});
  windows.owners=windows.owners.map((g,i,all)=>i===0?g:{...g,device:all[3-i].device});
  const listener=await startGpuListener(manifest,linux,dirs.linux,()=>assert.fail('unexpected worker launch'));
  try {
    windows.endpoint.port=listener.port;
    await assert.rejects(async()=>{
      const route=await connectGpuSite(manifest,windows,dirs.windows,open);
      await route.close();
    });
    await assert.rejects(limit(listener.done,timeoutMs),/mismatch/);
  } finally {
    await listener.close();
  }
});
