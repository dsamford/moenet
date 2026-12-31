// Pinned b13735 GGML CUDA diagnostic graph, SM120, 4096-slot cache.
// Both fixture generation and comparison are offline. See DRAFT-WIDE.md.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {closeSync,createReadStream,openSync,readFileSync,readdirSync,readSync,writeFileSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const sha=data=>createHash('sha256').update(data).digest('hex');
const json=path=>JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''));
const checkpointSha={
  nano:'36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19',
  flash:'93dcf84e61e6549af0ecdb3f218a8ad85c6e13410ad28ffb0d6078e63e4ebf02',
};
const widthOf=family=>{
  assert(family==='nano'||family==='flash','Expected nano or flash');
  return family==='nano'?3072:5632;
};

// Cycle the same eleven dyadic rows used by draft-check.mjs. The second
// confirmation reuses the first pending position, exercising rollback.
const schedule=[[2,7],[1,1],[6,3],[2,2]];
export function wideFixture(family,regular=false) {
  const width=widthOf(family);
  let seed=0x14159265;
  const next=()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return ((seed>>>22)*2-1023)/512;
  };
  const original=schedule.map(([rows,depth],r)=>({
    tokens:Array.from({length:rows},(_,i)=>7+(44129*r+9751*i)%(262144-7)),
    states:Array.from({length:rows*width},next),pending:1000+317*r,depth,
  }));
  if(regular) return original;
  const source=original.flatMap(r=>r.tokens.map((token,i)=>({
    token,state:r.states.slice(i*width,(i+1)*width),
  })));
  let index=0;
  return [8,16].map((n,r)=>{
    const rows=Array.from({length:n},()=>source[index++%source.length]);
    return {tokens:rows.map(x=>x.token),states:rows.flatMap(x=>x.state),pending:1000+317*r,depth:1};
  });
}

function layout(regular){
  let pos=0;
  return (regular?schedule:[[8,1],[16,1]]).flatMap(([rows,depth])=>{
    const commit={rows,pos,pending:false};
    pos+=rows;
    return [commit,...Array.from({length:depth},(_,i)=>({rows:1,pos:pos+i,pending:true}))];
  });
}

const references=regular=>json(new URL(regular?'./draft-regular.json':'./draft-wide.json',import.meta.url));

// Binary protocol of ggml-trace.cpp and the coordinator's stdout oracle.
export function wideInput(family,regular=false) {
  const width=widthOf(family);
  const rounds=wideFixture(family,regular);
  const buf=Buffer.alloc(4*rounds.reduce((n,r)=>n+3+r.tokens.length*(1+width),1));
  let i=buf.writeInt32LE(rounds.length);
  for(const r of rounds){
    for(const x of [r.tokens.length,r.depth,r.pending,...r.tokens]) i=buf.writeInt32LE(x,i);
    for(const x of r.states) i=buf.writeFloatLE(x,i);
  }
  assert.equal(i,buf.length);
  return buf;
}

// [Rust dispatch label, GGML graph node]. Both sets are in execution order
// on the Rust side. GGML may arrange independent branches differently.
function schema(family,{pending}) {
  const nano=family==='nano';
  const order=[
    ['pair',5],['proj',6],['norm',8],...(nano?[['norm',40]]:[]),
    ['proj',10],['proj',12],['proj',11],['proj',9],['idx',15],
    ['prob',35],['value',38],['proj',nano?83:39],['norm',nano?86:42],
    ['proj',nano?92:90],['proj',nano?93:91],['proj',nano?41:43],
    ['ids',nano?46:48],['weights',nano?53:55],['proj',nano?54:56],
    ['proj',nano?61:63],['proj',nano?62:64],['combine',nano?95:93],
    ['proj',nano?96:94],['norm',nano?100:98],
  ];
  if(pending) order.push(['proj',nano?102:100]);
  return order;
}

function digest(data,tag,family,{rows,pos},ggml) {
  if(tag==='ids' && ggml){
    // The 10-element top-k is a strided view of a 512-element argsort.
    assert.equal(data.length,(rows-1)*2048+40);
    data=Buffer.concat(Array.from({length:rows},(_,r)=>data.subarray(r*2048,r*2048+40)));
  }
  if(tag==='prob'){
    // Compare exactly the live causal prefixes. Both padded regions and
    // the head/row storage order differ between the two implementations.
    const heads=family==='nano'?16:32;
    const pitch=4*(ggml?256:2048);
    assert.equal(data.length,pitch*heads*rows);
    const parts=[];
    for(let r=0;r<rows;r++) for(let h=0;h<heads;h++){
      const start=(ggml?h*rows+r:r*heads+h)*pitch;
      parts.push(data.subarray(start,start+4*(pos+r+1)));
    }
    data=Buffer.concat(parts);
  }
  return sha(data);
}

function recordOf(entries,regular){
  const record=Object.fromEntries(entries);
  // For the seventeen-step suite pin the entire ordered sequence of
  // labelled tensor digests with one SHA-256 per step. Keep softmax
  // separately visible because its masked padding has no graph meaning.
  if(regular) return {all:sha(JSON.stringify(record)),softmax:record['prob-35']};
  return record;
}

export function oracleDigests(family,raw,dir,regular=false) {
  const width=widthOf(family),stride=12+width*4;
  let offset=0,position=0;
  const rounds=wideFixture(family,regular).map(r=>{
    const choices=[],states=[],tokens=[],gaps=[];
    position+=r.tokens.length;
    for(let j=0;j<r.depth;j++){
      const row=raw.subarray(offset,offset+stride);
      assert.equal(row.length,stride);
      const gap=Math.fround(row.readFloatLE(4)-row.readFloatLE(8));
      assert(Number.isFinite(gap)&&gap>=0);
      choices.push(row.subarray(0,12));
      states.push(row.subarray(12));
      tokens.push(row.readUInt32LE(0));
      gaps.push(Math.round(1000*Math.min(100,gap)));
      offset+=stride;
    }
    return {position,tokens,gaps,sha256:sha(Buffer.concat([...choices,...states]))};
  });
  assert.equal(offset,raw.length);
  const index=readFileSync(join(dir,'index.tsv'),'utf8').trim().split(/\r?\n/)
    .slice(1).map(line=>line.split('\t'));
  const fd=openSync(join(dir,'data.bin'),'r');
  try{
    const steps=layout(regular).map((shape,step)=>recordOf(schema(family,shape).map(([tag,node])=>{
      const r=index.find(x=>Number(x[0])===step&&Number(x[1])===node);
      assert(r,`Missing oracle step ${step} node ${node}`);
      const size=Number(r[14]),offset=Number(r[13]);
      assert(Number.isSafeInteger(size)&&size>0&&size<=(64<<20));
      assert(Number.isSafeInteger(offset)&&offset>=0);
      const data=Buffer.alloc(size);
      assert.equal(readSync(fd,data,0,size,offset),size);
      return [`${tag}-${node}`,digest(data,tag,family,shape,true)];
    }),regular));
    return {input:sha(wideInput(family,regular)),rounds,steps};
  }finally{closeSync(fd);}
}

export function compareWide(family,result,dir,regular=false) {
  const expected=references(regular)[family];
  assert.equal(sha(wideInput(family,regular)),expected.input);
  assert.deepEqual(result.rounds.map(({timing_ns,...r})=>r),expected.rounds);
  const files=readdirSync(dir).filter(x=>/^\d+-[a-z]+\.bin$/.test(x)).sort();
  let n=0;
  const shapes=layout(regular);
  assert.equal(expected.steps.length,shapes.length);
  for(const [step,shape] of shapes.entries()){
    const entries=schema(family,shape).map(([tag,node])=>{
      const name=files[n++],label=`${family} step ${step} ${tag} node ${node}`;
      assert(name?.endsWith(`-${tag}.bin`),`${label}: unexpected capture ${name}`);
      const data=readFileSync(join(dir,name));
      return [`${tag}-${node}`,digest(data,tag,family,shape,false)];
    });
    assert.deepEqual(recordOf(entries,regular),expected.steps[step],`${family} step ${step}`);
  }
  assert.equal(n,files.length,'Unexpected extra dispatches');
  return {family,rounds:expected.rounds.length,captures:n,exact:true};
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const regular=process.argv[2]==='--regular';
  const [mode,family,src,dst]=process.argv.slice(regular?3:2);
  widthOf(family);
  if(mode==='prepare'){
    const template=json(src);
    assert.equal(template.family,family);
    const {device,checkpoint}=template;
    assert.equal(device.backend,'cuda');
    const hash=createHash('sha256');
    for await(const chunk of createReadStream(checkpoint)) hash.update(chunk);
    assert.equal(hash.digest('hex'),checkpointSha[family],'Wrong MTP checkpoint');
    const plan={family,device:{...device,path:'direct'},checkpoint,capacity:4096,ggml:true,
      rounds:wideFixture(family,regular)};
    writeFileSync(dst,JSON.stringify(plan),{flag:'wx'});
  }else if(mode==='input'){
    writeFileSync(src,wideInput(family,regular),{flag:'wx'});
  }else if(mode==='oracle'){
    assert.deepEqual(oracleDigests(family,readFileSync(src),dst,regular),references(regular)[family]);
    console.log(family,'GGML reference matches');
  }else if(mode==='check'){
    console.log(compareWide(family,json(src),dst,regular));
  }else{
    throw Error('Expected prepare, input, oracle, or check. See DRAFT-WIDE.md.');
  }
}
