import {test} from 'node:test';
import assert from 'node:assert/strict';
import {PassThrough} from 'node:stream';
import {performance} from 'node:perf_hooks';
import {cpus} from 'node:os';
import {forkFrames} from './native/segment-diff.mjs';
import {timings,options,exchange,ready,contention,hostDepth} from './native/joined-bench.mjs';

const ack='MOENET_GPU_JOIN_ROWS 64\n';
const batch=(seq,n,width)=>'MOENET_GPU_BATCH '+seq+' '+n+' '+width+' 1.500 1.300 0.010 0.100\n';
const segment=(seq,pos,n,ms)=>'MOENET_GPU_SEGMENT '+seq+' '+pos+' '+n+' '+ms+'\n';
const group=i=>batch(i,2,32)+segment(i,0,16,'0.750')+segment(i+1,16,16,'0.750')+
  batch(i+2,1,1)+segment(i+2,32,1,'1.500');
const fixture={rows:33,depth:8,limit:128,warm:1};
const marker=ack+group(1)+group(4);

test('joined service counts each execution once and preserves short tails across requests',()=>{
  const {cap,requests}=timings(marker,fixture,'joined');
  assert.equal(cap,64);
  assert.equal(requests.length,2);
  assert.deepEqual(requests[0],{widths:{32:1,1:1},serviceMs:3,joined:1,decodeMs:2.6,waitMs:0.02,queuedMs:0.2});
  assert.deepEqual(requests[0],requests[1]);
  const fork=marker.split('\n').filter(s=>s.startsWith('MOENET_GPU_SEGMENT')).join('\n');
  assert.equal(timings(fork,fixture,'fork').requests[0].serviceMs,3);
  assert.deepEqual(timings(ack.replace('64','16')+fork,fixture,'single'),timings(fork,fixture,'fork'));
});

test('reject missing, reordered, cross-request, oversized or phantom execution data',()=>{
  for(const bad of [marker+group(7),marker.slice(ack.length),marker.replace('64','128'),marker.replace('64','48'),
    marker.replace('2 32','3 33'),marker.replace('1 1 1.500','2 32 1.500'),
    marker.replace('1.300','1.600'),marker.replace('0.010','0.101'),marker.replace('0.750','0.700'),
    marker.replace('4 2 32','1 2 32'),marker.replace('1 0 16','1 1 16'),marker.replace('0.010','NaN'),
    marker.replace(batch(4,2,32),''),marker.replace(segment(6,32,1,'1.500'),'')]){
    assert.throws(()=>timings(bad,fixture,'joined'));
  }
  const singles=[1,2].map(i=>batch(i,1,16)+segment(i,(i-1)*16,16,'1.500')).join('');
  assert.throws(()=>timings(ack+singles,{...fixture,rows:32,warm:0},'joined'),/No worker joined/);
});

test('admission uses the actual family width, process allowance and bounded CLI',()=>{
  assert.equal(hostDepth(3*3072,2**34,128),128);
  assert.equal(hostDepth(3*5632,2**34,128),128);
  assert.equal(hostDepth(3*5632,2**32,128),41);
  assert.equal(hostDepth(3*3072,2**32,128),74);
  assert.equal(hostDepth(3*3072,2**32,16),16);
  assert.throws(()=>hostDepth(3*3072,1,128));
  const args=['--worker','w','--fork','f','--family','nano','--plans','p','--out','o'];
  assert.equal(options(args).rows,512);
  assert.equal(options(args).diagnostic,false);
  for(const extra of [['--rows','31'],['--depth','129'],['--limit','95'],['--warm','-1'],['--reuse','x','--single']])
    assert.throws(()=>options([...args,...extra]));
});

test('a busy, diagnostic, incomplete or reused run cannot qualify as low contention',()=>{
  const base={before:{gpuPct:5,cpuPct:15},afterLoad:{gpuPct:5,cpuPct:15},cpuPct:10,loadCpuPct:8,passes:[{cpuPct:10}]};
  assert.equal(contention({},base),false);
  for(const override of [{diagnostic:true},{reuse:'old'}])assert(contention(override,base));
  for(const trial of [{before:{gpuPct:25,cpuPct:1}},{afterLoad:{gpuPct:28,cpuPct:2}},
    {cpuPct:22},{loadCpuPct:null},{passes:[]},{passes:[{cpuPct:NaN}]}])
    assert(contention({},{...base,...trial}));
});

function header(flash){
  const b=Buffer.alloc(24);
  [flash?0x34474452:0x33474452,flash?1:2,4096,(7<<16)|(16<<8),123,0].forEach((x,i)=>b.writeUInt32LE(x,4*i));
  return b;
}
test('ready binds family, native execution, capacity, rollback and tile width',()=>{
  for(const flash of [false,true]){
    const b=header(flash);
    assert.equal(ready(b,flash).stateBytes,123);
    assert.throws(()=>ready(b,!flash));
    for(const offset of [0,4,8,12,13,14]){
      const bad=Buffer.from(b);
      bad[offset]^=1;
      assert.throws(()=>ready(bad,flash));
    }
  }
});

test('fragmented duplex exchange limits frames in flight and rejects stale second output',async()=>{
  async function run(flash,corrupt){
    const output=new PassThrough(),input=new PassThrough();
    const readyBytes=header(flash);
    output.write(readyBytes.subarray(0,7));
    output.write(readyBytes.subarray(7));
    const data=Buffer.alloc(49*4,23),packed=forkFrames(data,1,49);
    const headers=[];
    let count=0,outstanding=0,peak=0,ack=false;
    input.on('data',b=>{
      b=Buffer.from(b);
      if(count++%2===0){
        assert(ack);
        if((b.readUInt32LE(12)&65535)<16)assert.equal(outstanding,0,'Tail sent ahead');
        headers.push([b.readUInt32LE(4),b.readUInt32LE(12)>>>16]);
        peak=Math.max(++outstanding,peak);
        setImmediate(()=>output.write(b));
      }else{
        if(corrupt&&headers.length===5)b[0]^=1;
        setImmediate(()=>{
          outstanding--;
          output.write(b.subarray(0,3));
          output.write(b.subarray(3));
        });
      }
    });
    input.on('end',()=>output.end());
    const first=cpus().reduce(([i,t],x)=>[i+x.times.idle,t+Object.values(x.times).reduce((s,n)=>s+n,0)],[0,0]);
    const confirm=async()=>{ack=true;return flash?2:1;};
    const task=exchange({stdout:output,stdin:input},{flash,packed,depth:2,warm:1,confirm},{at:performance.now(),cpu:first});
    const result=await task;
    assert.deepEqual(headers,[[1,0],[2,16],[3,32],[4,48],[5,0],[6,16],[7,32],[8,48]]);
    assert(result.output.equals(data));
    assert.equal(peak,flash?2:1);
    assert.equal(result.passes.length,2);
  }
  for(const flash of [false,true]){
    await run(flash,false);
    await assert.rejects(run(flash,true),/Resident reset/);
  }
});
