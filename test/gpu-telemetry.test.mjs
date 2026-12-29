import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {PassThrough} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {profiles,routed,segmentRowBytes} from '../runtime/wan/network.mjs';
import {connectGpuSite,startGpuListener} from '../runtime/wan/gpu-site.mjs';
import {reader} from '../runtime/wan/transport.mjs';
import {siteConfig} from '../tools/gpu-plan.mjs';
import {gpuTelemetry} from '../tools/gpu-telemetry.mjs';

const report={strictGpu:true,promptTokens:16,prefillRows:16,
  coverage:[1,2].map(index=>({site:'linux',index,device:'Vulkan'+(index-1),calls:2})),
  steps:[{position:16,proposals:[1,2,3,4,5,6,7]}]};
const frame=(seq,pos,rows)=>{
  const bytes=16+rows*segmentRowBytes;
  return {seq,pos,rows,bytes,replyBytes:bytes,replyMs:130,writeMs:2};
};
const frames=[frame(110,0,16),frame(111,16,8)];
const windows=frames.map(f=>'MOENET_GPU_EXCHANGE '+JSON.stringify(f)).join('\n');
const native=frames.map(({seq,pos,rows})=>
  'W1 MOENET_GPU_SEGMENT '+[seq,pos,rows,10].join(' ')+'\r\n'+
  'W2 MOENET_GPU_SEGMENT '+[seq,pos,rows,11].join(' ')).join('\r\n');
const supervisor=frames.map(({seq,pos,rows})=>'MOENET_GPU_REMOTE '+JSON.stringify({
  seq,pos,rows,remoteMs:30,replyQueueMs:1,workers:[
    {index:1,queueMs:2,serviceMs:11},{index:2,queueMs:3,serviceMs:13}
  ]
})).join('\n');
const id='MOENET_GPU_TIMING_ID '+'1'.repeat(32)+'\n';

test('alpha.10 logs support native times only and retain the combined residual',()=>{
  const x=gpuTelemetry(report,windows,'W1 MOENET_GPU_SEGMENT 1 0 16 3000\n'+native);
  assert.equal(x.sessionIdMatched,false);
  assert.equal(x.detailed,false);
  assert.equal(x.prefill.nativeMs.mean,21);
  assert.equal(x.decode.wanAndRemoteMs.mean,132);
  assert.equal(x.decode.transportQueueAndHostMs.mean,111);
  assert.equal(x.decode.transportResidualMs,undefined);
  assert.equal(x.decode.workers[1].nativeMs.mean,11);
  assert.equal(x.byProposals[7].count,1);
  assert.equal(x.frames,undefined);
});

test('supervisor trace separates queueing, IPC and transport without synchronized clocks',()=>{
  const timed={...report,steps:[{...report.steps[0],ms:164,draftMs:12,targetMs:145,accepted:4,committed:5}]};
  const x=gpuTelemetry(timed,id+windows,id+native+'\n'+supervisor,{frames:true});
  assert.equal(x.sessionIdMatched,true);
  assert.equal(x.decode.remoteMs.mean,30);
  assert.equal(x.decode.queueMs.mean,6);
  assert.equal(x.decode.ipcAndHostMs.mean,3);
  assert.equal(x.decode.workers[0].queueMs.mean,2);
  assert.equal(x.decode.workers[1].serviceMs.mean,13);
  assert.equal(x.decode.transportResidualMs.mean,102);
  assert.equal(x.marginalCosts[0].medianTransportResidualUs,102000);
  assert.equal(x.marginalCosts[0].medianTargetUs,145000);
  assert.equal(x.frames.length,2);
  assert.deepEqual(x.sequence,[110,111]);
});

test('reject unrelated sessions, partial logs, duplicate frames and impossible timings',()=>{
  assert.throws(()=>gpuTelemetry(report,id+windows,id.replace(/1/g,'0')+native),/sessions differ/);
  assert.throws(()=>gpuTelemetry(report,windows,native.replace('111 16','111 17')),/mismatched/);
  assert.throws(()=>gpuTelemetry(report,windows,native+'\n'+native),/duplicate/);
  assert.throws(()=>gpuTelemetry({...report,coverage:report.coverage.slice(0,1)},windows,native),/extra Linux/);
  assert.throws(()=>gpuTelemetry(report,windows,native+'\n'+supervisor.split('\n')[0]),/supervisor/);
  assert.throws(()=>gpuTelemetry(report,windows,native+'\n'+supervisor.replace('30,','42,')),/totals/);
  assert.throws(()=>gpuTelemetry(report,windows,native.replace('16 10','16 200')),/exceeds/);
  assert.throws(()=>gpuTelemetry(report,windows.split('\n')[0],native),/one measured request/);
  assert.throws(()=>gpuTelemetry(report,windows.replace('"pos":0','"pos":2'),native),/Windows sequence/);
});

test('two Linux workers timestamp each stage while preserving frame bytes and order',async t=>{
  const logs=[],ids=[];
  t.mock.method(console,'error',(tag,data)=>{
    if(tag==='MOENET_GPU_TIMING_ID') ids.push(data);
    if(tag==='MOENET_GPU_REMOTE') logs.push(JSON.parse(data));
  });
  for(const key of ['MOENET_GPU_TIMING','MOENET_GPU_REMOTE_TIMING']) {
    const before=process.env[key];
    t.after(()=>{if(before===undefined) delete process.env[key]; else process.env[key]=before;});
    process.env[key]='1';
  }
  const dir=await mkdtemp(join(tmpdir(),'moenet-timing-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const sha=x=>createHash('sha256').update(x).digest('hex'),model=gpuModel('mxfp4');
  const manifest={modelSha256:model.sha256,modelBytes:model.bytes,version:4,chain:true,compact:true,segments:true,
    spine:'spine.gguf',spineBytes:1,spineTensors:103,spineSha256:sha('x'),banks:[]};
  for(let i=0;i<4;i++) {
    const file='segment-'+i+'.gguf';
    await writeFile(join(dir,file),String(i));
    manifest.banks.push({file,blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),tensors:i===1?225:240});
  }
  const site=async name=>siteConfig({...JSON.parse(await readFile(
    new URL('../examples/gpu-'+name+'-2gpu.json',import.meta.url),'utf8')),profile:'mxfp4'},16384);
  const windows=await site('windows'),linux=await site('linux');
  const up=new PassThrough(),down=new PassThrough();
  const channel=(input,output)=>({read:reader(input,true),
    socket:{write:(b,done)=>output.write(b,done),destroy:()=>output.end()}});
  const open=({index})=>({async ready(){},async close(){},
    async compute(frame){if(index===1) await delay(10);return frame;}});
  const listener=await startGpuListener(manifest,linux,dir,open,channel(up,down));
  t.after(()=>listener.close());
  const route=await connectGpuSite(manifest,windows,dir,open,channel(down,up),2);
  t.after(()=>route.close());
  route.begin(profiles.loopback);
  const input=[1,2].map(seq=>{
    const frame=Buffer.alloc(16+16*segmentRowBytes);
    frame.write('MSG1');frame.writeUInt32LE(seq,4);frame.writeUInt32LE(routed[0],8);
    frame.writeUInt32LE((seq-1)*16*65536+16,12);
    return frame;
  });
  assert.deepEqual(await Promise.all(input.map(f=>route.compute(f))),input);
  await route.close();
  await listener.done;
  assert.equal(ids.length,2);
  assert.equal(ids[0],ids[1]);
  assert.deepEqual(logs.map(f=>[f.seq,f.pos,f.rows]),[[1,0,16],[2,16,16]]);
  for(const f of logs) {
    assert.deepEqual(f.workers.map(w=>w.index),[1,2]);
    assert.ok(f.workers[0].serviceMs>0);
    const sum=f.workers.reduce((s,w)=>s+w.queueMs+w.serviceMs,f.replyQueueMs);
    assert.ok(Math.abs(sum-f.remoteMs)<.004);
  }
});

test('head replies charge a single FP32 vector and require evidence in both directions',()=>{
  const timed={...report,returnMode:'head',steps:[{...report.steps[0],ms:164,draftMs:12,targetMs:145,accepted:4,committed:5}]};
  const log=frames.map(f=>'MOENET_GPU_EXCHANGE '+JSON.stringify({...f,replyBytes:16+12288*f.rows})).join('\n');
  const x=gpuTelemetry(timed,id+log,id+native+'\n'+supervisor,{frames:true});
  assert.equal(x.decode.requestBytes,16+8*36864);
  assert.equal(x.decode.replyBytes,16+8*12288);
  assert.equal(x.prefill.replyBytes,16+16*12288);
  assert.equal(x.marginalCosts[0].replyBytes,x.decode.replyBytes);
  assert.throws(()=>gpuTelemetry(timed,windows,native),/frame/);
  assert.throws(()=>gpuTelemetry(report,log,native),/frame/);
});

test('selects one Linux route after a resident return change resets sequence numbers',()=>{
  const other=id.replaceAll('1','2');
  const linux=other+native+'\n'+id+native+'\n'+supervisor;
  assert.equal(gpuTelemetry(report,id+windows,linux).decode.remoteMs.mean,30);
  assert.throws(()=>gpuTelemetry(report,windows,linux),/matching/);
  assert.throws(()=>gpuTelemetry(report,id+windows,linux+'\n'+id+native),/matching/);
});
