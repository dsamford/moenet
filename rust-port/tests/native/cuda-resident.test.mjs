import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {prefixDigests,profiles,verify,evidence,quietRound,summary,hasStartupRoom} from './cuda-resident.mjs';

test('CUDA start waits for the same 2 GiB reserve as Card::check',()=>{
  for(const free of [0,21024,22047,NaN,Infinity])assert.equal(hasStartupRoom(free,20000),false);
  assert.equal(hasStartupRoom(22048,20000),true);
  for(const budget of [0,-1,0.5,'20000'])assert.equal(hasStartupRoom(22048,budget),false);
});

test('pin the entire external reference before comparing even a short prefix',()=>{
  const hash=b=>createHash('sha256').update(b).digest('hex');
  const bytes=Buffer.alloc(4096*4);
  bytes.writeUInt32LE(123,252*4);
  const expected=hash(bytes);
  const ref=prefixDigests(bytes,4,expected);
  assert.equal(ref(4096),expected);
  assert.equal(ref(252),hash(bytes.subarray(0,252*4)));
  for(const n of [0,4097,1.5])assert.throws(()=>ref(n));
  assert.throws(()=>prefixDigests(bytes,4,undefined));
  assert.throws(()=>prefixDigests(bytes.subarray(4),4,expected));
  bytes[4095*4]=1;
  assert.throws(()=>prefixDigests(bytes,4,expected));
});

test('short products and forks are independent, wide products require SM120',()=>{
  for(const sm of [86,89,120])for(const w of [1,2,3,4,16,64,128,256,512]) {
    const list=profiles(sm,w);
    const byName=Object.fromEntries(list.map(p=>[p.name,p.trial]));
    assert.deepEqual(byName.mix,{kernels:'all'});
    for(const overlap of [1,2])assert.deepEqual(byName['overlap'+overlap],{kernels:'all',overlap});
    assert.equal(!!byName.short,w<=4);
    assert.equal(!!byName.large,sm===120&&w>=128);
    assert.equal(!!byName.reuse,!!byName.large);
    for(const t of Object.values(byName))if(t.reuse)assert(t.large);
    for(const p of list)if(p.base)assert(p.base in byName);
  }
  assert.throws(()=>profiles(90,256));
  assert.throws(()=>profiles(120,0));
});

test('per-request evidence rejects a stale result, absent work or wrong fork topology',()=>{
  const expected=n=>String(n);
  const req={width:3,rows:6,trial:{overlap:2}};
  const reply={rows:6,digest:'6',graph:[2,42,0,12,12],dispatches:42,ns:[1e6,2e6]};
  assert.equal(verify(reply,req,expected),1.5);
  for(const bad of [{rows:5},{digest:'4096'},{dispatches:0},{graph:[0,42,0,12,12]},
    {graph:[2,42,0,12,0]},{graph:[2,42,0,0,0]},{graph:[]},{ns:[1e6]}]) {
    assert.throws(()=>verify({...reply,...bad},req,expected));
  }
  for(const overlap of [0,1])assert.throws(()=>verify(reply,{...req,trial:{overlap}},expected));
});

test('teardown covers resets in addition to the measured graph steps',()=>{
  const lines=['cuda_steps,Graph,steps,8,calls,50,updates,1,built,3,update_ns,1',
    'cuda_overlap,blocks,5','cuda_route_overlap,blocks,3',
    'cuda_experiment,matrix_short_q8,groups,5','cuda_experiment,matrix_bundle_large,groups,10',
    'cuda_experiment,matrix_project_reuse,groups,10'];
  const inspect=xs=>evidence(xs.join('\r\n'),{graph:'graph'},[7,49,2,5,3],
    [1,256].map(width=>({list:profiles(120,width)})));
  assert.equal(inspect(lines).kernels.length,3);
  for(const omitted of lines)assert.throws(()=>inspect(lines.filter(x=>x!==omitted)));
  assert.throws(()=>inspect(lines.map(x=>x.replace('calls,50','calls,48'))));
});

test('only complete quiet pairs earn a speedup',()=>{
  const sets=[{width:4,list:[{name:'short',base:'mix'}]}];
  const gpu={gpu:2,free:12345};
  const gate={pre:12,during:15,post:14,before:gpu,after:gpu};
  const pair={width:4,gate,ms:{mix:6,short:3}};
  const rows=[pair,pair];
  for(const bad of [{pre:1},{during:21},{during:null},{after:{gpu:16,free:12345}}]) {
    assert(!quietRound({...gate,...bad}));
    rows.push({...pair,gate:{...gate,...bad},ms:{mix:9,short:1}});
  }
  assert.equal(summary(rows,sets,3)[0].speedup,null);
  rows.push(pair);
  assert.equal(summary(rows,sets,3)[0].speedup,2);
});
