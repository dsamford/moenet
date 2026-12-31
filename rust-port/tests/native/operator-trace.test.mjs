import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {compare,decode,differences} from './operator-trace.mjs';

const {vectors}=JSON.parse(readFileSync(new URL('vectors.json',import.meta.url)));
const check=b=>Buffer.concat([b,createHash('sha256').update(b).digest()]);

// Synthetic boundaries only. No GPU, real weights or expected output bytes.
function trace(c,backend='cuda',change=()=>{}){
  const header={format:'moenet-operator-v1',fixture:c.fixture,backend,architecture:null,path:'direct'};
  const r=c.rows,j=r*c.used,[l,h]=c.family==='nano'?[768,4096]:[1536,7168];
  const s={};
  if(c.dtype!=='f16'){
    s.latentScale=Buffer.alloc(r*l/8);
    s.latentCode=Buffer.alloc(r*l);
  }
  s.up=Buffer.alloc(j*h*4);
  s.activation=Buffer.alloc(j*h*4);
  if(c.dtype!=='f16'){
    s.hiddenScale=Buffer.alloc(j*h/8);
    s.hiddenCode=Buffer.alloc(j*h);
  }
  s.down=Buffer.alloc(j*l*4);
  change(s);
  return check(Buffer.concat([Buffer.from(JSON.stringify(header)+'\n'),...Object.values(s)]));
}

test('compact trace layout covers every pinned shape',()=>{
  for(const c of vectors){
    const d=decode(trace(c));
    assert.equal(d.c.fixture,c.fixture);
    assert.equal(Object.keys(d.stages).length,c.dtype==='f16'?3:7);
    assert.deepEqual(differences(d,d),[]);
  }
});

test('activation branches are attributed only for identical up inputs',()=>{
  const c=vectors.find(v=>v.family==='nano'&&v.dtype==='mxfp4'&&v.used===8);
  const i=(c.used+2)*4096+7;
  const seed=s=>[12,1,200,-1,3].forEach((value,n)=>s.up.writeFloatLE(value,4*(i+n)));
  const a=decode(trace(c,'cuda',seed));
  const b=decode(trace(c,'hip',s=>{
    seed(s);
    for(let n=0;n<5;n++)s.activation.writeFloatLE(1,4*(i+n));
    s.up.writeFloatLE(10,4*(i+4));
    s.hiddenCode[i]=255;
  }));
  const changes=differences(a,b);
  assert.deepEqual(changes.map(d=>d.name),['up','activation','hiddenCode']);
  assert.deepEqual(changes[1].branches,{
    exp2Reciprocal:1,polynomial:1,saturated:1,clamped:1,differentUp:1
  });
  assert.deepEqual(changes[2].first,{
    row:1,slot:2,expert:3,column:7,reference:0,candidate:-1,activation:undefined
  });
});

test('a mismatching pack precedes a down-product difference',()=>{
  const c=vectors[0];
  const a=decode(trace(c));
  const b=decode(trace(c,'hip',s=>{
    s.latentScale.writeFloatLE(1,4);
    s.down.writeFloatLE(-0,0);
  }));
  const changes=differences(a,b);
  assert.equal(changes[0].name,'latentScale');
  assert.equal(changes[0].first.block,1);
  assert.equal(changes[1].first.candidate.bits,'80000000');
});

test('the offline checker rejects corruption, trace mixing and unpinned CUDA results',()=>{
  const a=trace(vectors[0]);
  assert.throws(()=>compare(a,a),/pinned products/);
  assert.throws(()=>decode(a.subarray(0,-1)),/Damaged trace/);
  assert.throws(()=>decode(check(a.subarray(0,-33))),/Truncated/);
  assert.throws(()=>decode(check(a)),/Trailing bytes/);
  assert.throws(()=>differences(decode(a),decode(trace(vectors[1]))),/Different pinned/);
  assert.throws(()=>decode(trace(vectors[0],'hip',s=>s.up.writeFloatLE(NaN))),/Nonfinite/);
});
