import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp,mkdir,readdir,readFile,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import * as flash from '../runtime/wan/flash-model.mjs';
import {splitFlash,planFlashHeaders} from '../runtime/wan/flash-split.mjs';

const hash=b=>createHash('sha256').update(b).digest('hex');
const cat=(...pieces)=>Buffer.concat(pieces);
const u=(n,width=4)=>{
  const b=Buffer.alloc(width);
  if(width===8) b.writeBigUInt64LE(BigInt(n));
  else b.writeUIntLE(n,0,width);
  return b;
};
const str=s=>cat(u(s.length,8),Buffer.from(s));
const aligned=b=>cat(b,Buffer.alloc((-b.length)&31));
const meta=cat(str('general.architecture'),u(8),str('nemochonk'));
const row=(name,offset)=>cat(str(name),u(1),u(32,8),u(39),u(offset,8));
const prefix=(tensors,keys)=>cat(Buffer.from('GGUF'),u(3),u(tensors,8),u(keys,8));

// A miniature model with the real block topology. Expert up and down tensors
// live in distinct source shards, plus a third file for the remaining tensors.
async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'flash-test-')),from=join(root,'source'),out=join(root,'result');
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  await mkdir(from);
  const blobs=new Map(),files=[],headers=[];
  const up=flash.flashRouted.map(b=>'blk.'+b+'.ffn_up_exps.weight');
  const down=flash.flashRouted.map(b=>'blk.'+b+'.ffn_down_exps.weight');
  const other=['output.weight','output_norm.weight','token_embd.weight','hc_head_read.weight',
    ...Array.from({length:52},(_,i)=>'blk.'+i+'.norm.weight')];
  const total=up.length+down.length+other.length;
  for(const [part,names] of [up,down,other,['mtp']].entries()) {
    const split=part===3?Buffer.alloc(0):cat(
      str('split.no'),u(2),u(part,2),str('split.count'),u(2),u(3,2),
      str('split.tensors.count'),u(5),u(total));
    const header=aligned(cat(prefix(names.length,part===3?1:part===0?4:3),
      part===0||part===3?meta:Buffer.alloc(0),split,...names.map((name,i)=>row(name,32*i))));
    const b=cat(header,...names.map(name=>{
      const value=aligned(Buffer.alloc(17,blobs.size+1));
      blobs.set(name,value);
      return value;
    }));
    const file='tiny-'+part+'.gguf';
    headers.push(header);
    files.push({file,bytes:b.length,sha256:hash(b),headerBytes:header.length,headerSha256:hash(header)});
    await writeFile(join(from,file),b);
  }
  const license=Buffer.from('synthetic test only');
  const spec={...flash,flashId:'toy',flashRevision:'synthetic',flashFiles:files,
    flashLicense:{file:'LICENSE.md',bytes:license.length,sha256:hash(license)},
    flashSpineBytes:5*32,flashTailBytes:4*32,
    flashLayerBytes:flash.flashRouted.map((_,i)=>(2+flash.flashBlocks(i).length)*32)};
  await writeFile(join(from,spec.flashLicense.file),license);
  return {root,from,out,blobs,spec,headers,files};
}

test('Flash split joins cross-file expert pairs and partitions all blocks and globals once',async t=>{
  const {root,from,out,blobs,spec}=await fixture(t);
  const plan=await splitFlash({from,plan:true},spec);
  assert.equal(plan.layers.length,36);
  assert.deepEqual(await readdir(root),['source']);
  const m=await splitFlash({from,out},spec);
  assert.deepEqual(JSON.parse(await readFile(join(out,'flash-layout.json'),'utf8')),m);
  assert.equal(m.outputBytes,plan.outputBytes);
  let total=0;
  for(const e of [m.spine,...m.layers,m.tail,m.mtp,m.license]) {
    const b=await readFile(join(out,e.file));
    assert.equal(b.length,e.bytes);
    assert.equal(hash(b),e.sha256);
    total+=b.length;
    if(e===m.mtp||e===m.license) continue;
    const names=[];
    if(e===m.spine) names.push('output.weight','token_embd.weight');
    else if(e===m.tail) names.push('output_norm.weight','hc_head_read.weight');
    else names.push('blk.'+e.routed+'.ffn_up_exps.weight','blk.'+e.routed+'.ffn_down_exps.weight');
    names.push(...e.blocks.map(b=>'blk.'+b+'.norm.weight'));
    const expected=cat(aligned(cat(prefix(names.length,1),meta,...names.map((name,i)=>row(name,i*32)))),
      ...names.map(n=>blobs.get(n)));
    assert.ok(b.equals(expected),'incorrect tensor table or payload for '+e.file);
    for(const n of names) assert.ok(blobs.delete(n));
  }
  assert.equal(total,m.outputBytes);
  assert.deepEqual([...blobs.keys()],['mtp']);
  await assert.rejects(splitFlash({from,out},spec),/Destination exists/);
});

test('Flash rejects unpinned or corrupt source material and never publishes partial files',async t=>{
  const {root,from,out,spec,files,headers}=await fixture(t);
  assert.throws(()=>planFlashHeaders(headers),/Flash GGUF header/);
  await assert.rejects(splitFlash({from,out},{...spec,flashId:flash.flashId}),/Cannot override/);
  await assert.rejects(splitFlash({from,out}),/ENOENT/);
  for(const f of [files[1],files[3],spec.flashLicense]) {
    const path=join(from,f.file),b=await readFile(path);
    b[b.length-1]^=1;
    await writeFile(path,b);
    await assert.rejects(splitFlash({from,out},spec),/checksum/);
    assert.deepEqual(await readdir(root),['source']);
    b[b.length-1]^=1;
    await writeFile(path,b);
  }
  const path=join(from,files[0].file),b=await readFile(path);
  b[32]^=1;
  await writeFile(path,b);
  await assert.rejects(splitFlash({from,plan:true},spec),/Flash GGUF header/);
  await writeFile(path,b.subarray(0,-1));
  await assert.rejects(splitFlash({from,plan:true},spec),/file size/);
});

test('Flash validates ordering, tensor spans and ownership before any write',async t=>{
  const {from,out,spec,files}=await fixture(t);
  await assert.rejects(splitFlash({from,out},{...spec,flashSpineBytes:0}),/payload size/);
  await assert.rejects(splitFlash({from,out},{...spec,flashFiles:[files[1],files[0],...files.slice(2)]}),/Flash GGUF header/);
  const f=files[0],path=join(from,f.file),b=await readFile(path);
  const name='blk.3.ffn_up_exps.weight';
  b.writeBigUInt64LE(32n,b.indexOf(name)+name.length+16);
  await writeFile(path,b);
  f.headerSha256=hash(b.subarray(0,f.headerBytes));
  await assert.rejects(splitFlash({from,out},spec),/Flash GGUF header/);
});
