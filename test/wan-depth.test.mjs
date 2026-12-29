import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {wanDepth} from '../runtime/wan/wan-depth.mjs';
import {validate} from '../runtime/wan/decoder.mjs';

function choose(policy,gap) {
  const gaps=[];
  do gaps.push(gap); while(policy.extend(gaps));
  return gaps.length;
}

test('WAN depth expands when verification latency dominates and backs off on misses',()=>{
  const fast=wanDepth(),slow=wanDepth(),miss=wanDepth();
  for(let i=0;i<30;i++) {
    for(const [policy,elapsedUs,accepted] of [[fast,16000,3],[slow,175000,3],[miss,16000,0]]) {
      policy.observe({draft:3,accepted,committed:accepted+1,elapsedUs,draftUs:6000});
    }
  }
  assert.equal(choose(slow,4000),7);
  assert.equal(choose(fast,4000),3);
  assert.equal(choose(miss,0),3);
  assert.ok(choose(slow,0)<choose(slow,4000));
});

test('repeated first-token misses override confident proposals until acceptance recovers',()=>{
  const policy=wanDepth();
  const sweep={draft:3,elapsedUs:175000,draftUs:6000};
  for(let i=0;i<20;i++) policy.observe({...sweep,accepted:0,committed:1});
  assert.equal(choose(policy,4000),3);
  for(let i=0;i<20;i++) policy.observe({...sweep,accepted:3,committed:4});
  assert.equal(choose(policy,4000),7);
});

test('native and JS depth choices agree for changing clocks, margins and censored tails',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const dir=mkdtempSync(join(tmpdir(),'moenet-wan-depth-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
  writeFileSync(join(dir,'test.cpp'),`
#include <cstdint>
#include <algorithm>
#include <vector>
#include <iostream>
#include "wan-depth.hpp"
int main(){
    WanDepth policy;
    int gap,accepted,elapsed,us;
    while(std::cin>>gap>>accepted>>elapsed>>us) {
        std::vector<int> gaps;
        do gaps.push_back(gap); while(policy.extend(gaps));
        std::cout<<gaps.size()<<' ';
        policy.observe(int(gaps.size()),accepted,accepted+1,elapsed,us);
    }
}`);
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  const opt={cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000};
  const build=spawnSync(compiler,flags,opt);
  assert.equal(build.status,0,build.stdout+build.stderr);
  const expected=[],inputs=[],policy=wanDepth();
  for(let i=0;i<240;i++) {
    const gap=(311*i)%5801,draft=choose(policy,gap),accepted=i%(draft+1);
    const elapsedUs=i%40<20?140000:19000,draftUs=draft*(1400+i);
    expected.push(draft);
    policy.observe({draft,accepted,committed:accepted+1,elapsedUs,draftUs});
    inputs.push([gap,accepted,elapsedUs,draftUs].join(' '));
  }
  const native=spawnSync(exe,[],{...opt,input:inputs.join('\n')+'\n'});
  assert.equal(native.status,0,native.stderr);
  assert.deepEqual(native.stdout.trim().split(/\s+/).map(Number),expected);
  assert.deepEqual(new Set(expected),new Set([3,4,5,6,7]));
});

test('audited deep verifier handles all rejection positions, bonus, final single row and EOG',()=>{
  for(let hit=0;hit<=7;hit++) {
    const step={draft:7,proposals:[1,2,3,4,5,6,7],gaps:Array(7).fill(4000),accepted:hit,
      committed:hit+1,trimmed:7-hit,ms:150,replay:0,draftMs:14,draftUs:14000,elapsedUs:150000};
    const tail={...step,proposals:[11],gaps:[0],draft:1,accepted:1,committed:1,trimmed:0};
    const tokens=[0,...step.proposals.slice(0,hit),10,11];
    const row={method:'wan',steps:[step,tail],tokens,generatedTokens:tokens.length,
      firstTokenMs:10,wallMs:311,promptTokens:16,checkpointBytes:0,draftMs:28,syncMs:1,
      syncRows:16+hit+1,eog:[11],stop:'eog',logitHashes:tokens.map(()=>'0'.repeat(64))};
    assert.equal(validate(row,'wan',16).trimmed,7-hit);
    step.gaps.fill(0);
    assert.throws(()=>validate(row,'wan',16),/inconsistent/);
    step.gaps.fill(4000);
    step.draftUs++;
    assert.throws(()=>validate(row,'wan',16),/timing/);
  }
  const row={method:'wan',promptTokens:16,tokens:[2,3],generatedTokens:2,firstTokenMs:10,wallMs:15,
    checkpointBytes:0,draftMs:0,syncMs:1,syncRows:16,eog:[11],stop:'cap',logitHashes:['0'.repeat(64),'0'.repeat(64)],
    steps:[{draft:0,proposals:[],gaps:[],accepted:0,committed:1,trimmed:0,ms:5,replay:0,draftMs:0,draftUs:0,elapsedUs:5000}]};
  assert.equal(validate(row,'wan',2).passes,1);
});
