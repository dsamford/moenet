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

const blocks=[
  [3,4,5,7,8,9,10], [12,13,14,15,17,18,19],
  [20,22,23,24,25,27,28], [29,30,32,33,34,36,37]
];
const owners=blocks.map((blocks,i)=>({device:i%2?'Vulkan0':'CPU',blocks}));
const cli=fileURLToPath(new URL('../runtime/wan/split.mjs',import.meta.url));
const run=promisify(execFile);
const sha=b=>createHash('sha256').update(b).digest('hex');
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);

// Synthetic F32 tensors. The spine includes a non-routed block in a gap
// between spans, and shared tensors interleaved with each routed pair.
const rows=[
  ['token_embd.weight'],['blk.11.attn_q.weight'],
  ...blocks.flat().flatMap(b=>[
    ['blk.'+b+'.ffn_up_exps.weight',b],
    ['blk.'+b+'.ffn_down_shexp.weight'],
    ['blk.'+b+'.ffn_down_exps.weight',b]
  ]),['output.weight']
].map(([name,block],i)=>({name,block,payload:Buffer.alloc(32,i+1)}));

function image(tensors) {
  const header=[Buffer.from('GGUF'),u32(3),u64(tensors.length),u64(3),
    str('general.architecture'),u32(8),str('nemochonk'),
    str('split.tensors.count'),u32(5),u32(tensors.length),
    str('tokenizer.ggml.tokens'),u32(9),u32(8),u64(2),str('a'),str('b')];
  for(const [i,t] of tensors.entries()) {
    const shape=t.block?[2,2,2]:[2,4];
    header.push(str(t.name),u32(shape.length),...shape.map(u64),u32(0),u64(32*i));
  }
  const info=Buffer.concat(header);
  return Buffer.concat([info,Buffer.alloc((32-info.length%32)%32),...tensors.map(t=>t.payload)]);
}

async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-segment-'));
  t.after(async()=>{
    assert.equal(dirname(resolve(root)),resolve(tmpdir()));
    await rm(root,{recursive:true});
  });
  const model=join(root,'input.gguf'),dir=join(root,'parts');
  await writeFile(model,image(rows));
  await writeFile(join(root,'MISTRAL-LICENSE.md'),'sample notice');
  return {root,model,dir};
}

test('segments replicate the complete spine, preserve original order and own exactly seven pairs each',async t=>{
  const {model,dir,root}=await fixture(t);
  const m=await split(model,dir,owners,{segments:true});
  const spine=rows.filter(r=>!r.block),expected=image(spine);
  const banks=[];
  for(const [i,owner] of owners.entries()) {
    const file='segment-'+i+'.gguf';
    const bytes=image(rows.filter(r=>!r.block||owner.blocks.includes(r.block)));
    assert.deepEqual(await readFile(join(dir,file)),bytes);
    banks.push({file,...owner,bytes:bytes.length,sha256:sha(bytes),tensors:spine.length+14,reused:false});
  }
  assert.deepEqual(m,{version:2,segments:true,modelBytes:image(rows).length,modelSha256:sha(image(rows)),
    alignment:32,license:'MISTRAL-LICENSE.md',spine:'spine.gguf',spineBytes:expected.length,
    spineSha256:sha(expected),spineTensors:spine.length,banks});
  assert.deepEqual(await readFile(join(dir,m.spine)),expected);
  assert.equal(await readFile(join(dir,m.license),'utf8'),'sample notice');
  assert.deepEqual(JSON.parse(await readFile(join(dir,'manifest.json'),'utf8')),m);
  assert.deepEqual((await readdir(dir)).sort(),[m.license,'manifest.json',m.spine,...banks.map(b=>b.file)].sort());
  await assert.rejects(split(model,dir,owners,{segments:true}),/exists/);
  await assert.rejects(split(model,join(root,'legacy'),owners,{reuseDir:dir}),/cannot be reused/);
});

test('segments reject partial, reordered and overlapping assignments, reuse and missing tensors',async t=>{
  const {model,dir,root}=await fixture(t);
  for(const bad of [owners.slice(0,3),owners.toReversed(),
    [owners[0],owners[0],...owners.slice(2)],
    [{device:'CPU',blocks:blocks[0].toReversed()},...owners.slice(1)]])
    await assert.rejects(split(model,dir,bad,{segments:true}),/four workers|consecutive/);
  await assert.rejects(split(model,dir,owners,{segments:true,reuseDir:root}),/no reuse/);
  await writeFile(model,image(rows.filter(t=>t.name!=='blk.37.ffn_down_exps.weight')));
  await assert.rejects(split(model,dir,owners,{segments:true}),/pair at block 37/);
  assert.ok(!(await readdir(root)).includes('parts'));
});

test('CLI --segments uses successive groups and preflights count, worker count and reuse',async t=>{
  const {model,dir,root}=await fixture(t);
  const args=[cli,'--model',model,'--dir',dir,'--segments'];
  for(const opts of [['--workers','2','--count','28'],['--workers','4','--count','21'],
    ['--workers','4','--count','28','--reuse-dir',root]])
    await assert.rejects(run(process.execPath,[...args,...opts]),/--segments requires/);
  const {stdout}=await run(process.execPath,[...args,'--workers','4','--count','28']);
  const m=JSON.parse(stdout);
  assert.equal(m.version,2);
  assert.equal(m.segments,true);
  assert.deepEqual(m.banks.map(b=>b.blocks),blocks);
  assert.ok(m.banks.every(b=>b.device==='CPU'));
});
