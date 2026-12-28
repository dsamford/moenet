import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, stat, writeFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { assign } from '../runtime/wan/network.mjs';
import { split } from '../runtime/wan/split.mjs';

// A tiny GGUF with the real naming convention and a deliberately non-default
// alignment. Build expected partitions independently from the original rows.
const u32=n=>{const b=Buffer.alloc(4); b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n));return b;};
const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
const pad=b=>Buffer.concat([b,Buffer.alloc((64-b.length%64)%64)]);
const pair=(b,marker)=>[
  [`blk.${b}.ffn_up_exps.weight`,[4,6,2,1],marker,b],
  [`blk.${b}.ffn_down_exps.weight`,[6,4,2,1],marker+1,b]
];
const rows=[
  ['token_embd.weight',[4,5],1],...pair(3,20),
  ['blk.3.ffn_up_shexp.weight',[8,4],2],...pair(4,30),
  ['blk.4.ffn_gate_inp.weight',[4,2],3],...pair(5,40),
  ['output.weight',[4,5],4]
];
const hash=b=>createHash('sha256').update(b).digest('hex');
function gguf(list) {
  const header=[Buffer.from('GGUF'),u32(3),u64(list.length),u64(9),
    str('general.architecture'),u32(8),str('nemochonk'),
    str('general.alignment'),u32(4),u32(64),
    str('split.count'),u32(4),u32(1),
    str('split.no'),u32(4),u32(0),
    str('split.tensors.count'),u32(5),u32(list.length),
    str('tokenizer.ggml.tokens'),u32(9),u32(8),u64(2),str('a'),str('é'),
    str('nemochonk.expert_count'),u32(4),u32(2),
    str('nemochonk.moe_latent_size'),u32(4),u32(4),
    str('nemochonk.expert_feed_forward_length'),u32(9),u32(4),u64(3),u32(6),u32(6),u32(6)
  ];
  let offset=0;
  const payload=[];
  for (const [name,dims,value] of list) {
    header.push(str(name),u32(dims.length),...dims.map(u64),u32(0),u64(offset));
    const b=pad(Buffer.alloc(dims.reduce((a,b)=>a*b)*4,value));
    payload.push(b);offset+=b.length;
  }
  return Buffer.concat([pad(Buffer.concat(header)),...payload]);
}
async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-split-'));
  t.after(async()=>{
    assert.equal(dirname(resolve(root)),resolve(tmpdir()));
    await rm(root,{recursive:true});
  });
  const model=join(root,'source.gguf');
  await writeFile(model,gguf(rows));
  await writeFile(join(root,'MISTRAL-LICENSE.md'),'test notice');
  return {root,model,dir:join(root,'out')};
}
const owners=assign(['CPU','Vulkan0'],[3,4]);

test('disjoint files preserve metadata, alignment, exact tensor bytes, and shared paths',async t=>{
  const {model,dir}=await fixture(t);
  const m=await split(model,dir,owners);
  assert.deepEqual(JSON.parse(await readFile(join(dir,'manifest.json'),'utf8')),m);
  assert.equal(m.modelBytes,gguf(rows).length);
  assert.equal(m.modelSha256,hash(gguf(rows)));
  assert.equal(m.alignment,64);
  assert.equal(await readFile(join(dir,m.license),'utf8'),'test notice');
  const spine=await readFile(join(dir,m.spine));
  assert.deepEqual(spine,gguf(rows.filter(r=>![3,4].includes(r[3]))));
  assert.equal(m.spineBytes,spine.length);
  assert.equal(m.spineSha256,hash(spine));
  assert.equal(m.spineTensors,6);
  assert.equal(m.banks.length,2);
  for(const [i,b] of m.banks.entries()) {
    const bank=await readFile(join(dir,b.file));
    assert.deepEqual(bank,gguf(rows.filter(r=>r[3]===i+3)));
    assert.equal(b.device,owners[i].device);
    assert.deepEqual(b.blocks,owners[i].blocks);
    assert.equal(b.bytes,bank.length);
    assert.equal(b.sha256,hash(bank));
    assert.equal(b.tensors,2);
    assert.equal(b.reused,false);
  }
  await assert.rejects(split(model,dir,owners),/exists/);
  assert.deepEqual(await readFile(join(dir,m.spine)),spine);
});

test('reuse links whole banks to a fresh layout and verifies source identity and data',async t=>{
  const {model,root,dir}=await fixture(t);
  const first=await split(model,dir,assign(['CPU','CPU','CPU'],[3,4,5]));
  const next=join(root,'partial');
  const second=await split(model,next,owners,{reuseDir:dir});
  assert.equal(first.modelSha256,second.modelSha256);
  assert.notEqual(first.spineSha256,second.spineSha256);
  for(const b of second.banks) {
    const a=await stat(join(dir,b.file),{bigint:true}), c=await stat(join(next,b.file),{bigint:true});
    assert.equal(a.ino,c.ino);
    assert.equal(c.nlink,2n);
    assert.ok(b.reused);
  }
  await assert.rejects(split(model,join(root,'wrong'),assign(['CPU'],[3,4]),{reuseDir:dir}),/matching/);
  const tampered=join(dir,'bank-0.gguf');
  const buf=await readFile(tampered);
  buf[buf.length-2]^=1;
  await writeFile(tampered,buf);
  const bad=join(root,'tampered');
  await assert.rejects(split(model,bad,owners,{reuseDir:dir}),/checksum/);
  assert.ok(!(await readdir(bad)).includes('manifest.json'));
});

test('rejects incomplete, overlapping or unsupported expert assignments and malformed files',async t=>{
  const {model,dir}=await fixture(t);
  await assert.rejects(split(model,dir,[owners[0],owners[0]]),/duplicate/);
  await assert.rejects(split(model,dir,[{device:'CPU',blocks:[0]}]),/Unsupported/);
  await assert.rejects(split(model,dir,assign(['CPU'],[7])),/pair/);
  await writeFile(model,gguf(rows.filter(r=>r[2]!==21)));
  await assert.rejects(split(model,dir,owners),/pair/);
  await writeFile(model,gguf(rows).subarray(0,-1));
  await assert.rejects(split(model,dir,owners),/Truncated/);
  await writeFile(model,Buffer.from('GGUF'));
  await assert.rejects(split(model,dir,owners),/Truncated/);
  await assert.rejects(stat(dir),{code:'ENOENT'});
});
