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
const owners=[
  [3,4,5,7,8,9,10], [12,13,14,15,17,18,19],
  [20,22,23,24,25,27,28], [29,30,32,33,34,36,37]
].map((blocks,i)=>({device:i===1?'Vulkan0':'CPU',blocks}));
const assigned=[
  [0,1,2,11,38,39], [3,4,5,6,7,8,9,10], [12,13,14,15,16,17,18,19],
  [20,21,22,23,24,25,26,27,28], [29,30,31,32,33,34,35,36,37]
];
const routed=owners.flatMap(o=>o.blocks);
const sha=b=>createHash('sha256').update(b).digest('hex');
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);

// Reproduce the source descriptor counts with tiny, uniquely marked rows.
// Include every routed layer, dense gaps, and all four global tensors.
const rows=['hc_head_read.weight','output.weight','output_norm.weight','token_embd.weight']
  .map(name=>({name,owner:0}));
for(const [owner,layers] of assigned.entries()) {
  const total=[114,225,225,240,240][owner];
  for(const [i,block] of layers.entries()) {
    const size=Math.floor(total/layers.length)+Number(i<total%layers.length);
    const names=['attn_q','ffn_up_shexp','ssm_conv1d'];
    if(routed.includes(block)) names.push('ffn_up_exps','ffn_down_exps');
    while(names.length<size) names.push('fixture_'+names.length);
    for(const n of names) rows.push({name:'blk.'+block+'.'+n+'.weight',owner});
  }
}
// Interleave owners, so every output must rebuild offsets in source order.
for(const [i,t] of rows.entries()) t.id=i+1;
rows.sort((a,b)=>(a.id*29)%1048-(b.id*29)%1048);

function image(tensors) {
  const header=[Buffer.from('GGUF'),u32(3),u64(tensors.length),u64(6),
    str('general.architecture'),u32(8),str('nemochonk'),
    str('general.alignment'),u32(4),u32(64),
    str('split.tensors.count'),u32(5),u32(tensors.length),
    str('nemochonk.block_count'),u32(4),u32(40),
    str('nemochonk.expert_feed_forward_length'),u32(9),u32(4),u64(40),
    ...Array.from({length:40},(_,i)=>u32(routed.includes(i)?2:0)),
    str('tokenizer.ggml.tokens'),u32(9),u32(8),u64(2),str('a'),str('b')];
  const payload=[];
  for(const [i,t] of tensors.entries()) {
    const shape=t.name.includes('_exps.')?[2,2,2]:[2,4];
    header.push(str(t.name),u32(shape.length),...shape.map(u64),u32(0),u64(i*64));
    payload.push(Buffer.alloc(32,u32(t.id)),Buffer.alloc(32));
  }
  const info=Buffer.concat(header);
  return Buffer.concat([info,Buffer.alloc((64-info.length%64)%64),...payload]);
}

async function fixture(t) {
  const root=await mkdtemp(join(tmpdir(),'moenet-compact-'));
  t.after(async()=>{
    assert.equal(dirname(resolve(root)),resolve(tmpdir()));
    await rm(root,{recursive:true});
  });
  const model=join(root,'input.gguf'),dir=join(root,'parts');
  const source=image(rows);
  await writeFile(model,source);
  await writeFile(join(root,'MISTRAL-LICENSE.md'),'sample notice');
  return {root,model,dir,source};
}

test('compact layout partitions all 1048 original descriptors, metadata and payload bytes by trunk span',async t=>{
  const {model,dir,source}=await fixture(t);
  const m=await split(model,dir,owners,{compact:true});
  assert.deepEqual(JSON.parse(await readFile(join(dir,'manifest.json'),'utf8')),m);
  assert.deepEqual([m.spineTensors,...m.banks.map(b=>b.tensors)],[118,225,225,240,240]);
  assert.equal(m.banks.reduce((n,b)=>n+b.tensors,m.spineTensors),1048);
  const expected=assigned.map((_,i)=>image(rows.filter(t=>t.owner===i)));
  const banks=owners.map((o,i)=>({...o,file:'segment-'+i+'.gguf',
    tensors:[225,225,240,240][i],bytes:expected[i+1].length,sha256:sha(expected[i+1]),reused:false}));
  assert.deepEqual(m,{version:3,segments:true,compact:true,modelBytes:source.length,modelSha256:sha(source),
    alignment:64,license:'MISTRAL-LICENSE.md',spine:'spine.gguf',spineTensors:118,
    spineBytes:expected[0].length,spineSha256:sha(expected[0]),banks});
  const files=[m.spine,...banks.map(b=>b.file)];
  for(const [i,file] of files.entries()) assert.deepEqual(await readFile(join(dir,file)),expected[i]);
  assert.equal(await readFile(join(dir,m.license),'utf8'),'sample notice');
  assert.deepEqual((await readdir(dir)).sort(),[m.license,'manifest.json',...files].sort());
  await assert.rejects(split(model,dir,owners,{compact:true}),/exists/);
});

test('compact layout requires exact ownership and rejects unrecognized block names before writing',async t=>{
  const {model,dir,root}=await fixture(t);
  await assert.rejects(split(model,dir,owners,{compact:true,reuseDir:root}),/no reuse/);
  await assert.rejects(split(model,dir,owners.toReversed(),{compact:true}),/consecutive/);
  await assert.rejects(split(model,dir,owners,{compact:true,segments:false}),/requires segments/);
  await writeFile(model,image([...rows,{name:'blk.40.attn_q.weight',id:1049}]));
  await assert.rejects(split(model,dir,owners,{compact:true}),/Invalid Nano block/);
  assert.ok(!(await readdir(root)).includes('parts'));
});

test('--compact-segments selects the disjoint layout with exactly four workers and 28 routed blocks',async t=>{
  const {model,dir,root}=await fixture(t);
  const args=[cli,'--model',model,'--dir',dir,'--compact-segments'];
  for(const opts of [['--workers','2','--count','28'],['--workers','4','--count','21'],
    ['--workers','4','--count','28','--reuse-dir',root]])
    await assert.rejects(run(process.execPath,[...args,...opts]),/--compact-segments requires/);
  const {stdout}=await run(process.execPath,[...args,'--workers','4','--count','28']);
  const m=JSON.parse(stdout);
  assert.equal(m.version,3);
  assert.equal(m.compact,true);
  assert.equal(m.segments,true);
  assert.deepEqual(m.banks.map(b=>b.blocks),owners.map(o=>o.blocks));
  assert.equal(m.spineTensors,118);
});
