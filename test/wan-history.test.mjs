import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {aheadSuffix,lookupProposal} from '../runtime/wan/wan-history.mjs';
import {wanMarginal} from '../runtime/wan/wan-marginal.mjs';
import {maxDepth,methodFor,validate} from '../runtime/wan/decoder.mjs';
import {draftOpportunities} from '../tools/gpu-draft-opportunities.mjs';

const key=[1,2,3,4],tail=[5,6,7,8,9,10,11],block=[...key,...tail];
const prefix=[...block,...block,...key];

const q=[1,2],mtp=[3,4,5,6],suffix=[7,8,9],other=[10,11,12];
const match=(left,continuation=suffix)=>[...left,...q,...mtp,...continuation];
const extend=(out,width=7,guess=mtp)=>aheadSuffix(out,guess,width,2);
const oldContext=[21,22,23],newContext=[24,22,23],sameTail=[22,23];
const ambiguous=[...match(oldContext),...match(newContext,other)];
const boundedContext=[31,32,33,34,35,36,37,38,39];
const fixturesV2=[
  [...match([]),...q],
  [...match([21]),21,...q],
  [...match([21]),22,...q],
  [...ambiguous,...oldContext,...q],
  [...ambiguous,...newContext,...q],
  [...ambiguous,...sameTail,...q],
  [...match(boundedContext),...match(boundedContext.with(0,41),other),...boundedContext,...q],
  ...[0,1,2,3].map(k=>[...match([]),...match([],[...suffix.slice(0,k),...other.slice(k)]),...q])
];

test('v2 requires evidence beyond one six-token match, preserving v1 audit behavior',()=>{
  const [bare,supported,different]=fixturesV2;
  assert.deepEqual(aheadSuffix(bare,mtp,7),suffix);
  assert.deepEqual(aheadSuffix(bare,mtp,7,1),suffix);
  assert.throws(()=>aheadSuffix(bare,mtp,7,3),/version/);
  assert.deepEqual(extend(bare),[]);
  assert.deepEqual(extend(supported),suffix);
  assert.deepEqual(extend(different),[]);
  assert.deepEqual(extend(supported,6),[]);
  assert.deepEqual(extend(supported,7,mtp.slice(1)),[]);
  assert.deepEqual(extend(supported,7,mtp.with(3,100)),[]);
  // A continuation adjacent to the query cannot lend its own last token
  // as corroborating context. Overlapping keys also cannot count twice.
  assert.deepEqual(extend([...match([9]),...q]),[]);
  assert.deepEqual(extend(Array(12).fill(7),7,Array(4).fill(7)),[]);
  assert.deepEqual(extend(Array(20).fill(7),7,Array(4).fill(7)),[7,7,7]);
});

test('v2 compares bounded left context, then keeps only a shared continuation prefix on ties',()=>{
  const [,,,oldWins,newWins,tie,bounded,...prefixes]=fixturesV2;
  assert.deepEqual(aheadSuffix(oldWins,mtp,7,1),other);
  assert.deepEqual(extend(oldWins),suffix);
  assert.deepEqual(extend(newWins),other);
  assert.deepEqual(extend(tie),[]);
  assert.deepEqual(extend(bounded),[]);
  for(const [k,out] of prefixes.entries()) assert.deepEqual(extend(out),suffix.slice(0,k));
  // A third, older occurrence must not break a conflict between the two latest copies.
  assert.deepEqual(extend([...match(sameTail),...tie]),[]);
});

// Reject every early MTP row to construct exactly the required history.
// The target then agrees with hits proposals, emits a correction and stops.
function extendTrace(prefix,guess,hits) {
  const tokens=[...prefix,...guess.slice(0,hits),500,501],steps=[];
  let draftMs=0;
  function step(proposals,accepted,committed=accepted+1) {
    const draft=proposals.length,n=Math.min(draft,4);
    draftMs+=n;
    steps.push({proposals,draft,accepted,committed,replay:0,trimmed:draft-accepted,
      extendProposed:draft-n,extendAccepted:Math.max(0,accepted-n),
      gaps:Array(n).fill(1000),ms:100,elapsedUs:100000,draftMs:n,draftUs:n*1000});
  }
  for(let i=1;i<prefix.length;i++) step([600,600,600,600],0);
  step(guess,hits);
  step([501],1,1);
  return {method:'extend',extendPolicyVersion:2,steps,tokens,generatedTokens:tokens.length,
    promptTokens:16,firstTokenMs:10,wallMs:100*steps.length+20,
    syncRows:16+tokens.length-2,syncMs:1,draftMs,
    eog:[501],stop:'eog',logitHashes:tokens.map(()=>'a'.repeat(64)),checkpointBytes:0};
}

test('v2 audits variable suffixes and corrects every rejection boundary',()=>{
  for(const [k,out] of fixturesV2.slice(-4).entries()) {
    const guess=[...mtp,...suffix.slice(0,k)];
    for(let hits=0;hits<=guess.length;hits++) {
      const row=extendTrace(out,guess,hits);
      const result=validate(row,'extend',64,7);
      assert.equal(result.accepted,hits+1);
      assert.equal(result.trimmed,(out.length-1)*4+guess.length-hits);
    }
  }
  // This conflict has no common continuation. A source-v1 report can
  // contain the latest suffix, while a v2 report must omit the suffix.
  const out=fixturesV2.at(-4),row=extendTrace(out,[...mtp,...other],2);
  assert.throws(()=>validate(row,'extend',64,7),/suffix/);
  assert.doesNotThrow(()=>validate({...row,extendPolicyVersion:1},'extend',64,7));
  assert.throws(()=>validate({...row,extendPolicyVersion:9},'extend',64,7));
});

test('native history lookup matches replay across overlap, ambiguity and cap boundaries',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const dir=mkdtempSync(join(tmpdir(),'moenet-history-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
  writeFileSync(join(dir,'test.cpp'),`
#include <algorithm>
#include <iostream>
#include <vector>
using tokens=std::vector<int>;
#include "wan-history.hpp"
int main() {
    int n,width;
    while(std::cin>>n>>width) {
        tokens out(n);
        for(auto &t:out) std::cin>>t;
        auto result=history_proposal(out,width);
        std::cout<<result.size()<<' ';
        for(auto t:result) std::cout<<t<<' ';
        for(const auto &draft: {tokens{3,4,5,6},tokens{7,7,7,7},tokens{3,4,5}}) {
            const auto extra=ahead_suffix(out,draft,width);
            std::cout<<extra.size()<<' ';
            for(auto t:extra) std::cout<<t<<' ';
        }
    }
}`);
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  const opt={cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000};
  const build=spawnSync(compiler,flags,opt);
  assert.equal(build.status,0,build.stdout+build.stderr);
  const expected=[],input=[],seen=new Set();
  const fixtures=[...fixturesV2,...Array.from({length:30},(_,n)=>Array(n).fill(7)),prefix,
    ...Array.from({length:11},(_,i)=>[...block,...block,...block.with(i,999),...key])];
  for(const out of fixtures) for(let width=0;width<=7;width++) {
    const proposal=lookupProposal(out,out.length+width+1);
    seen.add(proposal.length);
    expected.push(proposal.length,...proposal);
    for(const draft of [[3,4,5,6],[7,7,7,7],[3,4,5]]) {
      const suffix=aheadSuffix(out,draft,width,2);
      expected.push(suffix.length,...suffix);
    }
    input.push([out.length,width,...out].join(' '));
  }
  const native=spawnSync(exe,[],{...opt,input:input.join('\n')+'\n'});
  assert.equal(native.status,0,native.stderr);
  assert.deepEqual(native.stdout.trim().split(/\s+/).map(Number),expected);
  assert.deepEqual(seen,new Set([0,4,5,6,7]));
});

// Force misses on the MTP proposals to reach a known lookup boundary.
// The first mismatch emits a correction. MTP then emits the stop token.
const cap=64;
function trace(hits) {
  const tokens=[...prefix,...tail.slice(0,hits),500,501],steps=[];
  const policy=wanMarginal();
  let draftMs=0;
  for(let i=1;i<prefix.length;i++) {
    const gaps=[];
    while(policy.extend(gaps)) gaps.push(500);
    const draft=gaps.length;
    const step={source:'mtp',lookupUs:1,position:15+i,gaps,draft,proposals:Array(draft).fill(600),
      accepted:0,trimmed:draft,committed:1,ms:120,elapsedUs:120000,targetMs:100,
      draftMs:draft,draftUs:draft*1000,replay:0};
    policy.observe(step);
    draftMs+=draft;
    steps.push(step);
  }
  steps.push({source:'history',lookupUs:3,position:15+prefix.length,gaps:[],draft:7,proposals:[...tail],
    accepted:hits,trimmed:7-hits,committed:hits+1,ms:120,elapsedUs:120000,targetMs:110,
    draftMs:0,draftUs:0,replay:0});
  steps.push({source:'mtp',lookupUs:1,position:15+tokens.length-1,gaps:[123],draft:1,proposals:[501],
    accepted:1,trimmed:0,committed:1,ms:120,elapsedUs:120000,targetMs:100,
    draftMs:1,draftUs:1000,replay:0});
  return {method:'history',steps,tokens,generatedTokens:tokens.length,promptTokens:16,
    firstTokenMs:20,wallMs:3300,syncRows:16+tokens.length-2,syncMs:1,draftMs:draftMs+1,
    eog:[501],stop:'eog',logitHashes:tokens.map(()=>'a'.repeat(64)),checkpointBytes:0};
}

test('every rejection position, full acceptance, correction and MTP fallback are audited',()=>{
  assert.equal(maxDepth('history'),7);
  assert.equal(methodFor('history'),'history');
  for(let hit=0;hit<=7;hit++) {
    const row=trace(hit);
    const result=validate(row,'history',cap,7);
    assert.equal(result.accepted,hit+1);
    assert.equal(result.trimmed,result.drafted-result.accepted);
    const diag=draftOpportunities({...row,kind:'moenet-strict-gpu-v2',strictGpu:true,
      draftPolicy:'history',maxDraft:7,outputTokens:cap});
    assert.equal(diag.weakMargin.omittedRows,0);
  }
});

test('history cannot invent a rejected tail, future continuation, gap or draft clock',()=>{
  for(const update of [{proposals:tail.with(6,77)},{source:'mtp'},{draftUs:1},
      {gaps:[1,2,3,4,5,6,7]},{lookupUs:-1},{lookupUs:11000},{trimmed:0}]) {
    const row=trace(3);
    Object.assign(row.steps.at(-2),update);
    assert.throws(()=>validate(row,'history',cap,7),/history|gaps|retained/);
  }
  const row=trace(3);
  row.tokens[0]=6000; // Makes the first key disappear while preserving all accepted tokens.
  assert.throws(()=>validate(row,'history',cap,7),/history/);
});
