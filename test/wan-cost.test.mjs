import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {wanCost,wanCostFormat} from '../runtime/wan/wan-cost.mjs';
import {fitWanFormat,inspectWidths} from '../tools/wan-fit.mjs';
import {decoderChoice,experiment} from '../runtime/wan/gpu-experiment.mjs';
import {maxDepth,validate} from '../runtime/wan/decoder.mjs';

function timed(draft,accepted,base=125000,row=2200,extra=1800,rest=7000) {
  const target=base+(draft-3)*extra;
  return {draft,accepted,draftUs:draft*row,targetMs:target/1000,elapsedUs:target+row*draft+rest};
}

test('cost policy uses an explicit seven-slot experiment and leaves defaults intact',()=>{
  assert.deepEqual(experiment('cost'),{draftMode:'adaptive',policy:'cost'});
  assert.equal(decoderChoice('adaptive','cost'),'cost');
  assert.equal(maxDepth('cost'),7);
  assert.equal(decoderChoice('adaptive'),'wan');
  assert.throws(()=>decoderChoice('fixed','cost'),/seven-slot/);
  assert.throws(()=>experiment('cost','file'),/either/);
  assert.equal(wanCost(true).quote().extra,2400);
  assert.equal(wanCost(false).quote().extra,3600);
});

test('v2 seeds generation cost by wire format and uses the measured depth-four anchor once',()=>{
  for(const [i,[format,target,hit]] of [
    ['float32',84627,[932,833,721,512]],
    ['bf16',80892,[941,827,696,542]],
    ['int8',80380,[922,810,696,513]]
  ].entries()) {
    const p=wanCost(true,format),q=p.quote();
    assert.equal(wanCostFormat(format),i+1);
    assert.equal(p.depth(),4);
    assert.equal(q.target3+q.edge[0],target);
    assert.equal(q.edge[0],[2400,1800,1538][i]);
    assert.deepEqual(q.hit.slice(0,4),hit);
    assert.deepEqual(q.samples,[0,0,0,0]);
    assert.deepEqual(q.reached,Array(7).fill(0));
    let prefix=1000,n=1000;
    for(const h of hit) {prefix=Math.floor(prefix*h/1000);n+=prefix;}
    assert.equal(q.usPerToken[1],Math.floor((target+q.row*4+q.other)*1000/n));
    const full=wanCost(false,format).quote();
    assert.ok(full.edge[0]>q.edge[0]);
    assert.ok(full.target3+full.edge[0]>target);
  }
  for(const f of [undefined,null,0,'int8:bf16','8bit',['int8']]) assert.throws(()=>wanCostFormat(f),/format/);
});

test('format fitter counts independent prefixes once and uses steady timings from both runs',()=>{
  const steps=[
    {proposals:[1,2,3,4],accepted:4,committed:5,draftMs:12,targetMs:77,ms:92},
    {proposals:[6,7,8,9],accepted:1,committed:2,draftMs:12,targetMs:77,ms:92},
    {proposals:[8],accepted:0,committed:1,draftMs:1,targetMs:9,ms:10}
  ];
  const a={promptSha256:'a',tokens:[0,1,2,3,4,5,6,0,0],steps};
  const b={...a,steps:steps.map(s=>({...s,targetMs:s.targetMs+4,ms:s.ms+4}))};
  const fitted=fitWanFormat('int8',[a,b]);
  assert.equal(fitted.uniqueTraces,1);
  assert.equal(fitted.steadyWidthRounds,4);
  assert.deepEqual(fitted.reach,[3,2,1,1]);
  assert.deepEqual(fitted.hits,[2,1,1,1]);
  assert.deepEqual(fitted.seed,{row:3000,other:3000,target4:79000,hit:[667,500,1000,1000]});
  assert.equal(fitted.matches,false);
  assert.equal(fitted.additionalWireBytes,13824);
  assert.throws(()=>fitWanFormat('float32',[{...a,tokens:a.tokens.slice(0,-1)}]),/Incomplete/);
  const bad=structuredClone(a);
  bad.steps[1].targetMs=91;
  assert.throws(()=>fitWanFormat('bf16',[bad]),/timing/);
});

test('v2 distinguishes sustained RTT shifts from one stalled round',()=>{
  const p=wanCost(true,'float32');
  const observe=us=>p.observe(timed(4,3,us,2800,2400));
  for(let i=0;i<6;i++) observe(82227);
  observe(2000000);observe(82227);observe(82227);
  assert.equal(p.quote().target3,82227);
  observe(230000);observe(230000);observe(230000);
  assert.equal(p.quote().target3,230000);
  observe(82227);observe(82227);observe(82227);
  assert.equal(p.quote().target3,82227);
  assert.deepEqual(p.quote().samples,[0,0,0,0]);
});

test('fixed-four audit stops at the first proposed change, before seeing that result',()=>{
  const win={proposals:[1,2,3,4],accepted:4,draftMs:4,targetMs:220,ms:227};
  assert.deepEqual(inspectWidths('int8',[win]),{roundsChecked:1,proposedDepth:null});
  const trace=Array(100).fill(win);
  const first=inspectWidths('int8',trace);
  assert.equal(first.proposedDepth,5);
  assert.ok(first.roundsChecked>=8&&first.roundsChecked<100);
  trace[first.roundsChecked]=null;
  assert.deepEqual(inspectWidths('int8',trace),first);
});

test('v2 only uses reached proposals, learns each width boundary separately and skips the switch stall',()=>{
  const p=wanCost(true,'int8'),before=p.quote();
  for(let i=0;i<7;i++) p.observe(timed(4,0,160000,1200,1600));
  assert.equal(p.depth(),4);
  assert.deepEqual(p.quote().hit.slice(1),before.hit.slice(1));
  assert.deepEqual(p.quote().reached,[7,0,0,0,0,0,0]);
  for(let i=0;i<100&&p.depth()===4;i++) p.observe(timed(4,4,160000,1200,1600));
  assert.equal(p.depth(),5);
  assert.ok(p.quote().reached[3]>=8);
  assert.equal(p.quote().reached[4],0);
  p.observe(timed(5,5,1000000));
  for(let i=0;i<3;i++) p.observe(timed(5,5,160000,1200,3400));
  assert.deepEqual(p.quote().samples,[0,1,0,0]);
  assert.deepEqual(p.quote().edge,[1538,2454,1538,1538]);
  assert.ok(p.quote().change>before.change);
  // A clipped draft still carries evidence on its reached prefix. Its
  // timing and the immediately following round do not price the switch.
  const prior=p.quote();
  p.observe(timed(2,1,999999));
  p.observe(timed(5,5,999999));
  for(const k of ['target3','row','other','edge','samples']) assert.deepEqual(p.quote()[k],prior[k]);
  assert.equal(p.quote().reached[1],prior.reached[1]+2);
});

test('cost policy holds through noise, prices the link once and responds to sustained load and misses',()=>{
  const p=wanCost(true);
  let last=3,changes=[],peak=0;
  for(let i=0;i<100;i++) {
    const d=p.depth();
    if(i<6) assert.equal(d,3);
    if(d!==last) {
      assert.equal(Math.abs(last-d),1);
      assert.ok(i-(changes.at(-1)??0)>=6);
      const {usPerToken}=p.quote();
      assert.ok(usPerToken[d-3]*100<usPerToken[last-3]*97);
      changes.push(i);
    }
    peak=Math.max(peak,d);
    p.observe(i<52?timed(d,d):timed(d,0,9000,12000));
    last=d;
  }
  assert.ok(peak>=5);
  assert.equal(p.depth(),3);
  const q=wanCost(true);
  for(let j=0;j<40;j++) q.observe(timed(3,3,j===30?2000000:11000,9000));
  assert.equal(q.depth(),3);
});

test('a truncated batch or first miss never trains unobserved suffix hits or row costs',()=>{
  const p=wanCost(),before=p.quote();
  p.observe(timed(2,0));
  const after=p.quote();
  assert.ok(after.hit[0]<before.hit[0]);
  assert.deepEqual(after.hit.slice(1),before.hit.slice(1));
  for(const key of ['held','row','other','target3','extra','change'])
    assert.equal(before[key],after[key]);
  p.observe(timed(3,2,499999));
  assert.equal(p.quote().target3,before.target3);
  assert.equal(p.quote().held,1);
  for(const bad of [{targetMs:NaN},{elapsedUs:1},{draft:8},{accepted:4},{draftUs:-1},{targetMs:-1}])
    assert.throws(()=>p.observe({...timed(3,3),...bad}),/timing/);
});

test('stale fourth-position misses do not lock the controller at three when the route slows',()=>{
  const p=wanCost(true),widths=[];
  for(let i=0;i<300;i++) {
    const d=p.depth();
    widths.push(d);
    p.observe(timed(d,i<150?Math.min(d,3):d,i<150?80000:220000,3000,2400,9000));
  }
  assert.ok(widths.slice(0,60).includes(4));
  assert.ok(widths.slice(60,150).includes(3));
  assert.ok(widths.slice(200).some(k=>k>=5));
});

test('cost evidence validates rejected drafts, terminal caps and exact online depth replay',()=>{
  const controller=wanCost(true),steps=[],tokens=[20];
  for(let i=0;i<24;i++) {
    const d=controller.depth(),hit=i===10?1:d;
    const stamp=timed(d,hit);
    steps.push({...stamp,ms:stamp.elapsedUs/1000,draftMs:stamp.draftUs/1000,committed:hit+1,
      proposals:Array(d).fill(21),trimmed:d-hit,gaps:Array(d).fill(4000),replay:0});
    tokens.push(...Array(hit).fill(21),22);
    controller.observe(stamp);
  }
  const cap=tokens.length;
  const row={method:'cost',promptTokens:16,checkpointBytes:0,tokens,generatedTokens:cap,
    firstTokenMs:5,wallMs:5000,draftMs:steps.reduce((sum,s)=>sum+s.draftUs,0)/1000,syncMs:1,
    syncRows:16+cap-1-steps.at(-1).committed,stop:'cap',eog:[1],logitHashes:tokens.map(()=>'0'.repeat(64)),steps};
  assert.ok(validate(row,'cost',cap,7,true).trimmed>0);
  assert.throws(()=>validate(row,'cost',cap,3,true),/seven rollback slots/);
  assert.ok(steps.some(s=>s.draft>3));
  steps[0].targetMs=1e8;
  assert.throws(()=>validate(row,'cost',cap,7,true),/timing/);
  steps[0].targetMs=125;
  steps[0].proposals.push(21);
  steps[0].gaps.push(4000);
  steps[0].draft++;
  steps[0].trimmed++;
  assert.throws(()=>validate(row,'cost',cap,7,true),/inconsistent/);
});

test('v2 native evidence uses the selected generation format even with short final batches',()=>{
  const row={method:'cost',tokens:[10,11,12,13,14,15,16,17],promptTokens:16,generatedTokens:8,
    firstTokenMs:8,wallMs:230,draftMs:15,syncMs:2,syncRows:21,stop:'cap',eog:[1],checkpointBytes:0,
    logitHashes:Array(8).fill('0'.repeat(64)),
    steps:[[11,12,13,14],[16]].map(proposals=>({
      draft:proposals.length,accepted:proposals.length,committed:proposals.length+1,proposals,trimmed:0,
      replay:0,ms:99,targetMs:84,draftMs:proposals.length*3,elapsedUs:99000,draftUs:proposals.length*3000,
      gaps:proposals.map(()=>1000)
    }))};
  assert.equal(validate(row,'cost',8,7,true,'bf16').accepted,5);
  assert.throws(()=>validate(row,'cost',8,7,true),/inconsistent/);
  assert.throws(()=>validate(row,'cost',8,7,true,'int8:bf16'),/format/);
});

test('native cost choices and prices match JS after stalls, EOG, load shifts and censored tails',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler');
  const dir=mkdtempSync(join(tmpdir(),'moenet-wan-cost-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
  writeFileSync(join(dir,'test.cpp'),[
    '#include "wan-cost.hpp"','#include <iostream>',
    'int main() { bool head; int f; std::cin>>head>>f; WanCost p(head,f);',
    'int d,h,e,r,v; while(std::cin>>d>>h>>e>>r>>v) {',
    "std::cout<<p.depth()<<' '; for(int j=3;j<=7;++j) std::cout<<p.price(j)<<' ';",
    "if(f){for(auto x:p.edge) std::cout<<x<<' '; for(auto x:p.reached) std::cout<<x<<' ';}",
    'p.observe(d,h,e,r,v); }}'
  ].join('\n'));
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  const opt={cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000};
  const build=spawnSync(compiler,flags,opt);
  assert.equal(build.status,0,build.stdout+build.stderr);
  for(const head of [true,false]) for(const format of [undefined,'float32','bf16','int8']) {
    const p=wanCost(head,format),expected=[],lines=[Number(head)+' '+(format?wanCostFormat(format):0)];
    for(let i=0;i<480;i++) {
      const d=i%71===12?2:p.depth(),slow=i%120<70;
      const s=timed(d,slow?d:i%(d+1),slow?210000:12000,1800+i%31,1815+i%41,1800+i%83);
      if(i%29===17) s.elapsedUs+=90000;
      expected.push(p.depth(),...p.quote().usPerToken);
      if(format) expected.push(...p.quote().edge,...p.quote().reached);
      lines.push([d,s.accepted,s.elapsedUs,s.draftUs,Math.round(s.targetMs*1000)].join(' '));
      p.observe(s);
    }
    const native=spawnSync(exe,[],{...opt,input:lines.join('\n')+'\n'});
    assert.equal(native.status,0,native.stderr);
    assert.deepEqual(native.stdout.trim().split(/\s+/).map(Number),expected);
  }
});
