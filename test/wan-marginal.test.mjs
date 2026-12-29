import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {wanMarginal,summarizeWanCosts} from '../runtime/wan/wan-marginal.mjs';

function choose(policy,gap=6000) {
  const gaps=[];
  while(policy.extend(gaps)) gaps.push(gap);
  return gaps.length;
}

function sample(draft,targetUs,accepted=draft,draftUs=2000*draft) {
  return {draft,accepted,committed:accepted+1,elapsedUs:draftUs+targetUs+1000,draftUs,targetUs};
}

test('paired target deltas include transport once, are depth specific and robust to a stalled round',()=>{
  const p=wanMarginal();
  for(let i=0;i<16;i++) {
    const d=i%2+3;
    p.observe(sample(d,100000+12000*(d-3)+(i===7?900000:0)));
  }
  for(let i=0;i<15;i++) p.observe(sample(5+i%2,100000+i%2*50000));
  const q=p.quote(3);
  assert.equal(q.headUs,2000);
  assert.equal(q.pairs,15);
  assert.equal(q.targetUs,Math.floor((2*7200+15*12000)/17));
  assert.ok(p.quote(5).targetUs>40000);
  assert.equal(p.quote(4).pairs,1);
  assert.equal(p.summary().extraBytes,73728);
});

test('fast and slow marginal target times lead to different depths, then adapt when prices switch',()=>{
  const cheap=wanMarginal(),costly=wanMarginal();
  for(let i=0;i<320;i++) {
    const first=i<160;
    for(const policy of [cheap,costly]) {
      const draft=choose(policy);
      assert.ok(draft>=3&&draft<=7);
      if(i%160>=128&&![1,9].includes(i%16)) assert.equal(draft,(policy===cheap)===first?7:3);
      const increment=(policy===cheap)===first?0:50000;
      policy.observe(sample(draft,100000+(draft-3)*increment));
    }
  }
  assert.equal(cheap.summary().window,64);
  assert.equal(cheap.summary().rounds,320);
});

test('first misses suppress even exploratory drafts, and rejected tails supply no evidence',()=>{
  const p=wanMarginal(),q=wanMarginal();
  for(let i=0;i<65;i++) {
    p.observe(sample(3,130000,0));
    q.observe(sample(7,130000,0));
  }
  assert.equal(choose(p),3);
  assert.equal(choose(q),3);
  for(let i=0;i<80;i++) {
    p.observe(sample(3,130000));
    q.observe(sample(3,130000));
  }
  assert.equal(choose(q),choose(p));
  assert.ok(choose(q)>3);
  assert.equal(choose(q,0),3);
  assert.throws(()=>q.observe({...sample(4,100),targetMs:7}),/evidence/);
  assert.throws(()=>q.observe({...sample(4,100),elapsedUs:5}),/evidence/);
});

test('per-width medians expose signed costs, wire bytes and optional matched Linux measurements',()=>{
  const steps=[3,4,3,4,6].map((n,i)=>({position:100+i,proposals:Array(n).fill(1),
    accepted:0,committed:1,ms:140+i,draftMs:2*n,targetMs:100+i}));
  const logs=steps.map((s,i)=>{
    const rows=1+s.proposals.length,bytes=16+36864*rows;
    return {seq:i+40,pos:s.position,rows,bytes,replyBytes:bytes,writeMs:1,replyMs:77+i};
  });
  const rows=summarizeWanCosts(steps,logs);
  assert.equal(rows[0].count,2);
  assert.equal(rows[0].medianTargetUs,101000);
  assert.deepEqual(rows[1].increment,{extraBytes:73728,draftUs:2000,
    targetUs:1000,roundUs:1000,wanRemoteUs:1000});
  assert.equal(rows[2].increment,undefined);
  assert.equal(summarizeWanCosts(steps)[1].increment.wanRemoteUs,undefined);
  const joined=logs.map((x,i)=>({...x,workers:[],wanAndRemoteMs:78+i,remoteMs:20+2*i,transportResidualMs:58-i}));
  assert.deepEqual(summarizeWanCosts(steps,joined)[1].increment,
    {...rows[1].increment,remoteUs:2000,transportResidualUs:-1000});
  joined[2].remoteMs=99;
  assert.throws(()=>summarizeWanCosts(steps,joined),/remote timing/);
  logs[1].bytes++;
  assert.throws(()=>summarizeWanCosts(steps,logs),/Misaligned/);
  assert.throws(()=>summarizeWanCosts(steps,logs.slice(1)),/count/);
});

test('native and JS prices and decisions replay identically through changing speeds, widths and hits',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const dir=mkdtempSync(join(tmpdir(),'moenet-marginal-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
  writeFileSync(join(dir,'test.cpp'),`
#include <algorithm>
#include <iostream>
#include <vector>
#include <cstdint>
#include "wan-marginal.hpp"
int main() {
    WanMarginal policy;
    int g,d,h,c,t,u,v;
    while(std::cin>>g>>d>>h>>c>>t>>u>>v) {
        std::vector<int> gaps;
        while(policy.extend(gaps)) gaps.push_back(g);
        std::cout<<gaps.size()<<' ';
        for(int i=3;i<7;i++) {
            auto q=policy.quote(i);
            std::cout<<q.token_us<<' '<<q.head_us<<' '<<q.target_us<<' '<<q.pairs<<' '<<q.pooled<<' ';
        }
        policy.observe(d,h,c,t,u,v);
    }
}`);
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  const opt={cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000};
  const build=spawnSync(compiler,flags,opt);
  assert.equal(build.status,0,build.stdout+build.stderr);
  const expected=[],input=[],p=wanMarginal(),seen=new Set();
  for(let i=0;i<400;i++) {
    const gap=i<60?7000:(i*479)%7800,chosen=choose(p,gap);
    seen.add(chosen);
    expected.push(chosen);
    for(const q of p.summary().prices) expected.push(q.tokenUs,q.headUs,q.targetUs,q.pairs,q.pooled);
    const d=i<60?chosen:3+(i%5);
    const s=sample(d,(i%100<50?130000:19000)+((i*847)%11000),i<60?d:i%(d+1),d*1200+i%701);
    input.push([gap,s.draft,s.accepted,s.committed,s.elapsedUs,s.draftUs,s.targetUs].join(' '));
    p.observe(s);
  }
  const native=spawnSync(exe,[],{...opt,input:input.join('\n')+'\n'});
  assert.equal(native.status,0,native.stderr);
  assert.deepEqual(native.stdout.trim().split(/\s+/).map(Number),expected);
  assert.deepEqual(seen,new Set([3,4,5,6,7]));
});

test('head reply reduces the prior and measured byte increment',()=>{
  const c=wanMarginal(true);
  assert.equal(c.quote(3).targetUs,4800);
  assert.equal(c.summary().extraBytes,49152);
  const rows=summarizeWanCosts([sample(3,92000),sample(4,100000)],[],true);
  assert.equal(rows[1].increment.extraBytes,49152);
  assert.equal(rows[0].replyBytes,16+4*12288);
});
