import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PassThrough} from 'node:stream';
import {gzipSync,gunzipSync} from 'node:zlib';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {readParts} from '../runtime/wan/run-report.mjs';
import {RunSampler,nvidiaLine,tcpLine,tcpSince} from '../runtime/wan/run-sampler.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {RunReporter} from '../tools/gpu-report.mjs';

test('a long resident prompt still concludes when its middle batches were evicted',async()=>{
  const worker=new RunReporter({site:1,role:'worker'});
  const promptTokens=1_000_000,rows=16;
  worker.set({promptTokens,rows});
  const ended=[];
  worker.conclude=async status=>ended.push([status,worker.batches.length,worker.omitted]);
  worker.begin();
  for(let pos=0;pos<promptTokens-rows;pos+=rows)
    worker.batch({at:performance.now(),seq:1+pos/rows,pos,rows});
  assert.ok(worker.omitted>0);
  assert.equal(worker.whole,false);
  worker.batch({at:performance.now(),seq:promptTokens/rows,pos:promptTokens-rows,rows});
  assert.equal(worker.whole,true);
  await worker.restart();
  assert.equal(ended.length,1);
  const [[status,kept,omitted]]=ended;
  assert.equal(status,'ended');
  assert.equal(kept+omitted,promptTokens/rows);
  assert.equal(worker.whole,false);
  assert.equal(worker.omitted,0);
});

test('TCP counts require two monotonic readings and preserve real zeros',()=>{
  const after=tcpLine('\tcubic\trtt:42.9/0.6 retrans:1/8 data_segs_out:6200 rcv_ooopack:7 minrtt:40.2');
  assert.equal(tcpSince(after,null),null);
  assert.equal(tcpSince(null,after),null);
  assert.deepEqual(tcpSince(after,{retransmits:8,segments:null,outOfOrder:10}),
    {rttMs:42.9,minRttMs:40.2,retransmits:0,segments:null,outOfOrder:null});
});

test('a Windows resident sampler never imports warm-up or idle readings into a new request',()=>{
  let emit;
  const sampler=new RunSampler({platform:'win32',cards:[{index:0,vendor:'nvidia',bus:'0000:01:00.0'}],
    nvidia:onLine=>{emit=mib=>onLine(nvidiaLine('00000000:01:00.0, '+mib+', 55, 2700, 48, 210.55'));}});
  try {
    sampler.begin();
    emit(16000);
    sampler.begin();
    emit(7000);
    assert.equal(sampler.finish().gpus[0].usedBytes.peak,7000*2**20);
    emit(32000);
    sampler.begin();
    assert.equal(sampler.finish().gpus[0].usedBytes,null);
  } finally {sampler.close();}
});

async function sites(dir) {
  const sha=x=>createHash('sha256').update(x).digest('hex'),model=gpuModel('mxfp4');
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await writeFile(join(dir,file),String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  const config=async site=>siteConfig({...JSON.parse(await readFile(
    new URL('../examples/gpu-'+site+'-2gpu.json',import.meta.url),'utf8')),profile:'mxfp4'},16384);
  return {manifest,config};
}

for(const legacy of [false,true]) test('resident reports retain TCP deltas and probes with '+(legacy?'an older':'a current')+' coordinator',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-tcp-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const {manifest,config}=await sites(dir);
  const up=new PassThrough(),down=new PassThrough();
  const channel=(site,input,output)=>{
    const recorder=new RunReporter({site,role:site?'worker':'coordinator',peer:true,dir});
    recorder.timing=false;
    recorder.set({promptTokens:16384,rows:16});
    const reports=[];
    recorder.lacking=async()=>{};
    recorder.combine=async body=>{
      if(site===1) {
        // Earlier coordinators strip unrecognised link fields before echoing a worker's part.
        const echo=JSON.parse(gunzipSync(body));
        for(const link of echo.parts[1].links)
          for(const key of ['network','format','sentBytes','receivedBytes','packMs','unpackMs']) delete link[key];
        const stripped=gzipSync(JSON.stringify(echo));
        if(legacy) body=stripped;
        else assert.throws(()=>readParts(stripped,recorder.part()),/own part/);
      }
      reports.push(readParts(body,recorder.part()));
    };
    return {reports,recorder,report:{peer:true},read:reader(input,true),
      socket:{write:(b,done)=>output.write(b,done),destroy:()=>output.end()}};
  };
  const win=channel(0,down,up),linux=channel(1,up,down);
  const own={class:'internet',reason:'peer-override'};
  linux.link={...own,own,by:'this'};
  linux.legacyLinkReport=legacy;
  const sample=(segments,retransmits)=>({segments,retransmits,outOfOrder:3,rttMs:42,minRttMs:40});
  // Warm-up, first request, idle gap, second request, missing third baseline.
  const readings=[sample(100,2),sample(150,3),sample(190,5),sample(500,10),sample(570,11),null];
  linux.tcpCounters=async()=>readings.shift();
  // A Linux coordinator can independently report the other direction.
  const outbound=[sample(20,1),sample(60,4),sample(120,4),sample(200,8),sample(260,9),null,sample(300,9)];
  win.tcpCounters=async()=>outbound.shift();
  const open=()=>({async ready(){},async close(){},async compute(frame){return frame;}});
  const listener=await startGpuListener(manifest,await config('linux'),dir,open,linux);
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,await config('windows'),dir,open,win,2);
  t.after(()=>route.close());
  for(let seq=1;seq<=4;seq++) {
    route.begin(profiles.loopback);
    const frame=Buffer.alloc(16+16*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(routed[0],8);frame.writeUInt32LE(16,12);
    await route.compute(frame);
    if(seq===1) continue;
    await win.recorder.conclude('ok');
    assert.equal(await route.report(win.recorder),null);
  }
  await route.close();
  await listener.done;
  assert.equal(readings.length,0);
  assert.equal(outbound.length,0);
  assert.deepEqual(linux.reports,win.reports);
  assert.equal(win.reports.length,3);
  for(const [i,{parts:[coordinator,worker]}] of win.reports.entries()) {
    const [probe]=coordinator.links;
    assert.deepEqual([probe.from,probe.to,probe.rttMs.start.n,probe.rttMs.end.n],[0,1,10,3]);
    if(i===2) assert.equal(probe.tcp,null);
    else assert.deepEqual([probe.tcp.segments,probe.tcp.retransmits],[60,i?1:0]);
    const [link]=worker.links;
    if(legacy&&i===2) {assert.equal(worker.links.length,0);continue;}
    if(legacy) assert.deepEqual([link.network,link.format,link.receivedBytes,link.sentBytes],[null,null,null,null]);
    else assert.deepEqual([link.format,link.receivedBytes,link.sentBytes],['float32',16+16*segmentRowBytes,16+16*segmentRowBytes]);
    if(i===2) assert.equal(link.tcp,null);
    else {
      assert.deepEqual([link.from,link.to,link.tcp.segments,link.tcp.retransmits],[1,0,i?70:40,i?1:2]);
    }
  }
});

test('the TCP baseline runs beside the first batch, before anything is sent back',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-baseline-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const {manifest,config}=await sites(dir),order=[];
  const up=new PassThrough(),down=new PassThrough();
  const recorder=new RunReporter({site:1,role:'worker',peer:true,dir});
  recorder.timing=false;
  recorder.set({promptTokens:16384,rows:16});
  const baseline=Promise.withResolvers();
  const linux={recorder,report:{peer:true},read:reader(up,true),tcpCounters:()=>{order.push('baseline');return baseline.promise;},
    socket:{write:(b,done)=>{order.push('write '+b.length);return down.write(b,done);},destroy:()=>down.end()}};
  const win={read:reader(down,true),socket:{write:(b,done)=>up.write(b,done),destroy:()=>up.end()}};
  const listener=await startGpuListener(manifest,await config('linux'),dir,owner=>({async ready(){},async close(){},async compute(frame){
    order.push('compute W'+owner.index);
    if(owner.index===2) setTimeout(()=>{order.push('counted');baseline.resolve(null);},50);
    return frame;
  }}),linux);
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,await config('windows'),dir,()=>({async ready(){},async close(){},async compute(frame){return frame;}}),win,2);
  t.after(()=>route.close());
  route.begin(profiles.loopback);
  order.length=0;
  const frame=Buffer.alloc(16+16*segmentRowBytes);
  frame.write('MSG1');frame.writeUInt32LE(1,4);frame.writeUInt32LE(routed[0],8);frame.writeUInt32LE(16,12);
  await route.compute(frame);
  assert.deepEqual(order,['baseline','compute W1','compute W2','counted','write '+frame.length]);
  await route.close();
  // This coordinator leaves without asking for the report.
  await assert.rejects(listener.done,/The connection ended before the report/);
});
