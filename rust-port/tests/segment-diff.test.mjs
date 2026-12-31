import assert from 'node:assert/strict';
import test from 'node:test';
import {options,rustDevice,forkTimeNs,verifyReplay,forkDigest,forkFrames} from './native/segment-diff.mjs';

test('Rust wide tiles preserve the pinned shape and native worker limits',()=>{
  for(const path of ['direct','matrix','auto']){
    const args=['--tile','2048','--rust-gpu',path,'--rows','2065'];
    assert.equal(options(args,true).tile,2048);
    assert.equal(options(args).tile,2048);
    assert.equal(options(['p2','p3','--rust-gpu',path,'--tile','33'],true).tile,33);
    assert.equal(options(['--rust-gpu',path,'--tile','4096','--rows','4096'],true).tile,4096);
  }
  assert.equal(options(['--tile','16']).tile,16);
  assert.throws(()=>options(['--tile','17']));
  for(const args of [['--tile'],['--tile','2','--tile','4'],['--tile','0'],['--tile','4097'],
    ['--tile','2.1'],['--tile','nan']]){
    assert.throws(()=>options(['--rust-gpu','matrix',...args]));
  }
  assert.throws(()=>options(['--rust-gpu','direct','--tile','64','--rows','2048'],true));
});

test('fork wire framing stays at 16 and Rust logs attest both wide passes including tails',()=>{
  const data=Buffer.from(Array.from({length:33*4},(_,i)=>i));
  const packed=forkFrames(data,1,33);
  assert.deepEqual([0,2,4].map(i=>[packed[i].readUInt32LE(4),packed[i].readUInt32LE(12)]),
    [[1,16],[2,(16<<16)|16],[3,(32<<16)|1]]);
  assert(Buffer.concat([packed[1],packed[3],packed[5]]).equals(data));
  const digest='a1'.repeat(32);
  const log=[0,1].map(p=>'segment_ns,'+p+',0,101\nsegment_ns,'+p+',32,19\npass_sha256,'+p+','+digest+'\n').join('')+
    'verified_replay,33,gpu_residuals\n';
  verifyReplay(log,digest,33,32);
  assert.throws(()=>verifyReplay(log,digest,33,16));
  assert.throws(()=>verifyReplay(log.replace('segment_ns,1,32,19',''),digest,33,32));
});

test('stored segment digests require a new independent run of a pinned shape',()=>{
  const direct=['--rust-gpu','direct'];
  assert.equal(options([...direct,'--rows','4096'],true).rows,4096);
  assert.equal(options(['p2','p3',...direct],true).parts.length,2);
  assert.notEqual(forkDigest(false,33),forkDigest(true,33));
  assert.equal(options(['p2','p3',...direct,'--rows','512','--tile','512'],true).rows,512);
  assert.equal(forkDigest(true,512),'546a7c5d7519156fbeb176c0a5186d3633ea330f80ecb838a47c8e43eea40aa9');
  assert.throws(()=>forkDigest(false,512));
  for(const args of [[],[...direct,'--rows','65'],['p2','p3','layer',...direct],
    ['p2','p3',...direct,'--rows','4096'],[...direct,'--control-from','old']]){
    assert.throws(()=>options(args,true));
  }
});

test('Nano and Flash keep positional inputs and allow either order of replay and GPU options',()=>{
  assert.deepEqual(options([]),{parts:[],prior:undefined,path:undefined});
  assert.equal(options(['--rows','4096']).rows,4096);
  for(const n of [0,1.5,4097,'nan'])assert.throws(()=>options(['--rows',n]));
  assert.throws(()=>options(['--rows','2','--rows','3']));
  assert.deepEqual(options(['--rust-gpu','direct']),{parts:[],prior:undefined,path:'direct'});
  const shards=['part2.gguf','part3.gguf','layer01.gguf'];
  for(const args of [
    ['--rust-gpu','matrix','--control-from','retained-1'],
    ['--control-from','retained-1','--rust-gpu','matrix'],
  ]){
    assert.deepEqual(options([...shards,...args]),{parts:shards,prior:'retained-1',path:'matrix'});
  }
  for(const args of [
    ['part2.gguf'],['--rust-gpu'],['--rust-gpu','scalar'],['--rust-gpu','direct','--rust-gpu','matrix'],
    ['--control-from'],['--control-from','--rust-gpu'],['--control-from','../other'],
    ['--control-from','a','--control-from','b'],['--unknown'],
  ])assert.throws(()=>options(args));
});

test('independent Rust plan preserves hardware selection and isolates pinned controls',()=>{
  for(const [backend,target] of [['cuda','cuda'],['hip','hip'],['metal','metal'],['sycl','intel']]){
    const card=Object.freeze({backend,index:1,product:'Test GPU',path:'dot',arch:'pinned',
      budget_mib:10240,library:'fork-worker',sha256:'0'.repeat(64)});
    assert.equal(rustDevice(card),card);
    assert.deepEqual(rustDevice(card,'direct'),{
      backend:target,index:1,product:'Test GPU',budget_mib:10240,path:'direct',
    });
    if(backend==='cuda'){
      const pci='0000:01:00.0';
      assert.deepEqual(rustDevice({...card,pci},'matrix'),{
        backend:target,index:1,product:'Test GPU',budget_mib:10240,pci,path:'matrix',
      });
    }
  }
});

test('both passes and the rollback completion marker must match the retained bytes',()=>{
  const digest='0e'.repeat(32);
  const lines=['pass_sha256,0,'+digest,'pass_sha256,1,'+digest,'verified_replay,33,gpu_residuals'];
  for(const newline of ['\n','\r\n'])verifyReplay(lines.join(newline)+newline,digest);
  for(const invalid of [
    lines.slice(0,2),lines.slice(1),[...lines,lines[0]],
    [lines[0],lines[1].replace(digest,'f'.repeat(64)),lines[2]],
  ])assert.throws(()=>verifyReplay(invalid.join('\n'),digest));
});

test('native timing logs cover every reference frame including the tail',()=>{
  const lines=['MOENET_GPU_SEGMENT 1 0 16 3.235','MOENET_GPU_SEGMENT 2 16 2 0.123'];
  assert.equal(forkTimeNs('legacy',18),null);
  assert.equal(forkTimeNs(lines.join('\r\n'),18),3358000);
  assert.throws(()=>forkTimeNs(lines[0],18));
  assert.throws(()=>forkTimeNs(lines.join('\n'),17));
  assert.throws(()=>forkTimeNs(lines.reverse().join('\n'),18));
  assert.throws(()=>forkTimeNs(lines[1].replace('3.235','NaN'),16));
});
