import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {routed} from '../runtime/wan/network.mjs';
import {localState} from '../runtime/wan/local-state.mjs';
import {cpuProfile,segmentReady,segmentVersion} from '../runtime/wan/native-profile.mjs';
import {cpuSource} from '../runtime/wan/cpu-source.mjs';
import {parity} from '../tools/native-parity.mjs';
import {chainHello,verifyHello} from '../runtime/wan/chain-protocol.mjs';
const load=name=>JSON.parse(readFileSync(new URL('../results/'+name+'.json',import.meta.url)));

test('RDY2 binds cache allocation, arithmetic and the actual context',()=>{
  const owner={context:1048576,blocks:routed.slice(7,14),device:'CPU'};
  const buf=Buffer.alloc(24);
  buf.write('RDY2');
  buf.writeUInt32LE(7,4);
  buf.writeUInt32LE(owner.context,8);
  buf.writeUInt32LE(1,12);
  buf.writeBigUInt64LE(5n*2n**30n,16);
  assert.deepEqual(segmentReady(buf,owner),{cpuProfile,cacheBytes:5*2**30});
  for(const offset of [0,4,8,12,23]) {
    const bad=Buffer.from(buf);
    bad[offset]^=255;
    assert.throws(()=>segmentReady(bad,owner));
  }
  assert.throws(()=>segmentReady(buf.subarray(0,8),owner));
  const gpu={...owner,device:'Vulkan0'};
  assert.throws(()=>segmentReady(buf,gpu));
  buf.writeUInt32LE(0,12);
  assert.equal(segmentReady(buf,gpu).cpuProfile,'automatic');
  assert.throws(()=>segmentReady(buf,owner));
  buf.writeBigUInt64LE(0n,16);
  assert.throws(()=>segmentReady(buf,gpu));
});

test('a stale chain cannot join the new native session',()=>{
  const {layout:m}=load('paired-direct');
  const owners=m.banks.map(b=>({...b,chain:true,compact:true,segment:true,device:'CPU'}));
  const hello=chainHello(m,owners,[50,50,50,50,50]);
  assert.equal(hello[4],segmentVersion);
  hello[4]=1;
  assert.throws(()=>verifyHello(hello,m,0,owners[0]));
});

test('the Nano layer filter can be reapplied and reversed without changing MTP',()=>{
  const source='    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer\n    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {}';
  const filtered=localState(source);
  assert.equal(localState(filtered),filtered);
  assert.equal(localState(filtered,true),source);
  assert.match(filtered,/moenet_compact\(\) && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP/);
  assert.throws(()=>localState('unknown'));
  assert.throws(()=>cpuSource('ops.cpp','unexpected'));
});

test('the isolated worker agrees at every traced operation and on the complete residual',()=>{
  const old=load('paired-arithmetic'),before=load('native-ops-before'),after=load('native-ops');
  assert.equal(before.input,old.input);
  assert.equal(after.input,old.input);
  const i=before.windows.ops.findIndex((s,j)=>before.linux.ops[j]!==s);
  assert.ok(i>0);
  assert.match(before.windows.ops[i],/^MOENET_OP TANH /);
  assert.notEqual(before.windows.residual,before.linux.residual);
  assert.equal(after.windows.ops.length,619);
  assert.deepEqual(after.windows,after.linux);
  assert.equal(after.windows.cpuProfile,cpuProfile);
  assert.equal(after.passed,true);
});

for(const mode of ['compact','direct']) test(mode+' accounts for one complete native target and a separate MTP head',()=>{
  const r=load('native-'+mode);
  assert.equal(r.layout,mode);
  assert.equal(r.passed,true);
  assert.deepEqual(r.workers.flatMap(w=>w.blocks),routed);
  assert.deepEqual(r.workers.map(w=>w.platform),['win32','linux','win32','linux']);
  assert.equal(r.context,4096);
  const recurrent=2343168,kv=2*640*r.context;
  const rec=mode==='direct'?[5,7,6,7,7]:[6,6,6,7,7];
  assert.equal(r.local.cacheBytes,recurrent*32+8*kv);
  assert.equal(r.mixed.headCacheBytes,r.local.headCacheBytes);
  assert.ok(r.mixed.headCacheBytes>0);
  const processes=[r.mixed,...r.workers];
  for(const [i,p] of processes.entries()) {
    assert.equal(p.cpuProfile,cpuProfile);
    assert.equal(p.cacheBytes,rec[i]*recurrent+(i===0?0:2*kv));
  }
  assert.equal(processes.reduce((n,p)=>n+p.cacheBytes,0),r.local.cacheBytes);
  assert.deepEqual(r.state,{local:r.local.cacheBytes,distributed:r.local.cacheBytes,sameProfile:true,sameHead:true});
  for(const p of [r.mixed,...(r.recovery?[r.recovery]:[])]) {
    assert.equal(r.local.tokens.length,r.cap);
    assert.equal(r.local.logitHashes.length,r.cap);
    assert.deepEqual(parity(r.local,p),{equal:true,firstTokenDifference:null,firstLogitDifference:null});
    assert.equal(p.equal,true);
    const changed=structuredClone(p);
    changed.logitHashes[1]='0'.repeat(64);
    assert.equal(parity(r.local,changed).equal,false);
    changed.tokens.pop();
    assert.throws(()=>parity(r.local,changed),/Incomplete/);
    changed.logitHashes.pop();
    assert.equal(parity(r.local,changed).firstTokenDifference,r.cap-1);
  }
  if(mode==='direct') {
    assert.equal(r.recovery.k,'probe');
    assert.equal(r.recovery.trimmed,6);
    const n=r.local.promptTokens;
    assert.deepEqual(r.recovery.batches,[[0,n],[n,4],[n+1,4],[n+3,4],[n+6,4],[n+10,3]]);
  }
});
