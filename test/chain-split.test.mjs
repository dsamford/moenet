import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtemp,readFile,readdir,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {split} from '../runtime/wan/split.mjs';

const run=promisify(execFile);
const cli=fileURLToPath(new URL('../runtime/wan/split.mjs',import.meta.url));
const blocks=[
  [3,4,5,7,8,9,10],[12,13,14,15,17,18,19],
  [20,22,23,24,25,27,28],[29,30,32,33,34,36,37]
];
const owners=blocks.map((blocks,i)=>({device:i===2?'Vulkan0':'CPU',blocks}));
const sha=b=>createHash('sha256').update(b).digest('hex');
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);

// Tiny dummy tensors with the actual descriptor counts at each boundary.
const tensors=['token_embd','output','output_norm','hc_head_read'].map(name=>({name:name+'.weight'}));
for(const [layers,total] of [
  [[0,1,2,38,39],99],[[3,4,5,6,7,8,9,10],225],[[11],15],
  [[12,13,14,15,16,17,18,19],225],[[20,21,22,23,24,25,26,27,28],240],
  [[29,30,31,32,33,34,35,36,37],240]
]) {
  for(const [j,layer] of layers.entries()) {
    const names=blocks.flat().includes(layer)?['ffn_up_exps','ffn_down_exps']:[];
    const count=Math.floor(total/layers.length)+Number(j<total%layers.length);
    while(names.length<count) names.push('fixture_'+names.length);
    for(const n of names) tensors.push({name:'blk.'+layer+'.'+n+'.weight',layer});
  }
}
for(const [i,t] of tensors.entries()) t.payload=Buffer.alloc(32,u32(i+1));

function image(rows) {
  const info=[Buffer.from('GGUF'),u32(3),u64(rows.length),u64(3),
    str('general.architecture'),u32(8),str('nemochonk'),
    str('nemochonk.block_count'),u32(4),u32(40),
    str('split.tensors.count'),u32(5),u32(rows.length)];
  for(const [i,t] of rows.entries()) {
    const shape=t.name.includes('_exps.')?[2,2,2]:[2,4];
    info.push(str(t.name),u32(shape.length),...shape.map(u64),u32(0),u64(32*i));
  }
  const header=Buffer.concat(info);
  return Buffer.concat([header,Buffer.alloc((32-header.length%32)%32),...rows.map(t=>t.payload)]);
}

async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-chain-'));
  t.after(async()=>{
    assert.equal(dirname(resolve(root)),resolve(tmpdir()));
    await rm(root,{recursive:true});
  });
  const model=join(root,'source.gguf'),dir=join(root,'chain');
  await writeFile(model,image(tensors));
  await writeFile(join(root,'MISTRAL-LICENSE.md'),'sample notice');
  return {model,dir,root};
}

test('v4 moves all 15 block 11 tensors exclusively to segment zero and preserves the routed assignments',async t=>{
  const {model,dir,root}=await fixture(t);
  const old=await split(model,join(root,'compact'),owners,{compact:true});
  const m=await split(model,dir,owners,{chain:true});
  assert.equal(old.version,3);
  assert.ok(!Object.hasOwn(old,'chain'));
  assert.equal(m.version,4);
  assert.equal(m.chain,true);
  assert.equal(m.segments,true);
  assert.equal(m.compact,true);
  assert.equal(m.modelSha256,old.modelSha256);
  assert.deepEqual(JSON.parse(await readFile(join(dir,'manifest.json'),'utf8')),m);
  assert.deepEqual(m.banks.slice(1),old.banks.slice(1));
  assert.equal(m.spineTensors,old.spineTensors-15);
  assert.equal(m.banks[0].tensors,old.banks[0].tensors+15);
  assert.deepEqual([m.spineTensors,...m.banks.map(b=>b.tensors)],[103,240,225,240,240]);
  const spine=image(tensors.filter(t=>!(t.layer>=3 && t.layer<=37)));
  assert.deepEqual(await readFile(join(dir,m.spine)),spine);
  assert.equal(m.spineSha256,sha(spine));
  assert.equal(m.spineBytes,spine.length);
  for(const [i,[lo,hi]] of [[3,11],[12,19],[20,28],[29,37]].entries()) {
    const rows=tensors.filter(t=>t.layer>=lo && t.layer<=hi);
    const expected=image(rows),file='segment-'+i+'.gguf';
    assert.deepEqual(m.banks[i],{...owners[i],file,bytes:expected.length,tensors:rows.length,
      sha256:sha(expected),reused:false});
    assert.deepEqual(await readFile(join(dir,file)),expected);
  }
});

test('--chain and API require four contiguous owners with 28 routed layers and forbid reuse',async t=>{
  const {model,dir,root}=await fixture(t);
  await assert.rejects(split(model,dir,owners,{chain:true,compact:false}),/requires compact/);
  await assert.rejects(split(model,dir,owners,{chain:true,reuseDir:root}),/no reuse/);
  await assert.rejects(split(model,dir,owners.toReversed(),{chain:true}),/consecutive/);
  const args=[cli,'--model',model,'--dir',dir,'--chain'];
  for(const options of [['--workers','4'],['--workers','3','--count','28'],
    ['--workers','4','--count','21'],['--workers','4','--count','28','--reuse-dir',root]])
    await assert.rejects(run(process.execPath,[...args,...options]),/--chain requires/);
  assert.ok(!(await readdir(root)).includes('chain'));
  const {stdout}=await run(process.execPath,[...args,'--workers','4','--count','28']);
  const m=JSON.parse(stdout);
  assert.deepEqual([m.version,m.chain,m.compact,m.segments],[4,true,true,true]);
  assert.deepEqual(m.banks.map(b=>b.blocks),blocks);
  assert.equal(m.spineTensors,103);
});
