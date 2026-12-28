import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import * as zlib from 'node:zlib';
import {prepare,validateLayout} from '../runtime/wan/layout.mjs';
import {config,pinned} from '../runtime/wan/suite.mjs';
import {profiles,residential,routed} from '../runtime/wan/network.mjs';
import {networkCost} from '../runtime/wan/net-cost.mjs';
import {routeCost} from '../runtime/wan/route.mjs';

const sha=text=>createHash('sha256').update(text).digest('hex');
function manifest(version) {
  const compact=version>=3,chain=version===4;
  return {version,segments:true,...(compact?{compact:true}:{}),...(chain?{chain:true}:{}),
    modelSha256:pinned,modelBytes:26760020512,spine:'spine.gguf',spineBytes:5,
    spineSha256:sha('spine'),spineTensors:chain?103:compact?118:992,
    banks:Array.from({length:4},(_,i)=>({device:'CPU',file:'segment-'+i+'.gguf',
      blocks:routed.slice(i*7,i*7+7),bytes:1,sha256:sha(String(i)),
      tensors:compact?[chain?240:225,225,240,240][i]:1006}))};
}

test('v4 chain manifests and deployed banks agree on the dense block and route',()=>{
  const m=manifest(4);
  assert.equal(validateLayout(m,10,pinned),28);
  m.devices=m.banks.map(b=>b.device);
  for(const b of m.banks) Object.assign(b,{segment:true,chain:true,codec:'adaptive'});
  assert.equal(validateLayout(m,10,pinned),28);
  for(const mutate of [
    x=>delete x.chain,x=>x.chain=1,x=>delete x.compact,x=>x.spineTensors=118,
    x=>x.banks[0].tensors=225,x=>delete x.banks[3].chain,x=>x.banks[1].chain=false,
    x=>delete x.banks[2].codec,x=>x.banks.forEach(b=>b.codec='exp-zstd')
  ]) {
    const bad=structuredClone(m);
    mutate(bad);
    assert.throws(()=>validateLayout(bad,10,pinned));
  }
  const legacy=manifest(3);
  assert.throws(()=>validateLayout({...legacy,chain:false},10,pinned));
  for(const codec of ['exp-zstd','adaptive']) {
    for(const b of legacy.banks) b.codec=codec;
    assert.equal(validateLayout(legacy,10,pinned),28);
  }
  legacy.banks[0].chain=true;
  assert.throws(()=>validateLayout(legacy,10,pinned));
});

test('the policy uses five chain transfers and preserves measured inter-worker delays',()=>{
  const input={client:{upMbps:250,downMbps:500},workers:Array(4).fill(profiles.fiber),
    interWorkerRttMs:[0,12,2000]};
  const link=residential(input);
  assert.deepEqual(link.interWorkerRttMs,input.interWorkerRttMs);
  for(const v of [null,[1,2],[1,,3],[1,NaN,3],[0,-1,2],[1,2,2001]]) {
    assert.throws(()=>residential({...input,interWorkerRttMs:v}),/inter-worker/);
  }
  const banks=manifest(4).banks.map(b=>({...b,segment:true,chain:true}));
  assert.deepEqual(networkCost(link,banks),routeCost(link,true));
  for(const b of banks) b.codec='adaptive';
  assert.deepEqual(networkCost(link,banks),routeCost(link,true));
  for(const b of banks) delete b.chain;
  assert.deepEqual(networkCost(link,banks),routeCost(link,false));
});

test('adaptive and direct worker routes reject unsupported deployments before native startup',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moenet-route-'));
  t.after(async()=>{
    assert.equal(dirname(resolve(dir)),resolve(tmpdir()));
    await rm(dir,{recursive:true});
  });
  const args=['--dir',dir,'--control','local.json','--out','out.json','--mtp','head','--devices','CPU'];
  const c=config([...args,'--codec','adaptive']);
  assert.equal(c.codec,'adaptive');
  assert.throws(()=>config([...args,'--codec','adaptive','--peers','remote.json']),/net-paths/);
  assert.equal(config([...args,'--codec','exp-zstd','--peers','remote.json']).codec,'exp-zstd');
  const put=m=>writeFile(join(dir,'manifest.json'),JSON.stringify(m));
  await put(manifest(2));
  await assert.rejects(prepare(c,pinned),/compact v3 or v4/);
  const m=manifest(4);
  await put(m);
  await assert.rejects(prepare({...c,codec:'raw',peers:'remote.json'},pinned),/net-paths/);
  await assert.rejects(prepare({...c,codec:'exp-zstd'},pinned),/raw or adaptive/);
  await writeFile(join(dir,m.spine),'spine');
  // A same-size mismatch in the final segment must abort the whole route.
  for(const [i,b] of m.banks.entries()) await writeFile(join(dir,b.file),i===3?'x':String(i));
  await assert.rejects(prepare({...c,codec:'raw'},pinned),/Wrong segment file: segment-3/);
  if(zlib.zstdCompressSync&&zlib.zstdDecompressSync&&zlib.crc32) {
    await assert.rejects(prepare(c,pinned),/Wrong segment file: segment-3/);
    await put(manifest(3));
    await assert.rejects(prepare(c,pinned),/Wrong segment file: segment-3/);
  }
});
