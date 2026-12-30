import test from 'node:test';
import assert from 'node:assert/strict';
import {RunRecorder} from '../runtime/wan/run-report.mjs';
import {combineParts,render,timingLines} from '../tools/gpu-report.mjs';

const id='0123456789abcdef',started=Date.parse('2026-12-30T12:00:00Z');
// Two prompt batches and three rounds of a coordinator with W0 and a site with W1
// and W2. `change` delays one of them. Each batch starts when the last one is back.
function report(change={},{status='ok',lone=false,late=0}={}) {
  let time=new Date(started);
  const now=()=>time;
  const main=new RunRecorder({id,now}),other=new RunRecorder({id,role:'worker',site:1,now});
  for(const r of [main,other]) {
    r.begin();
    r.origin=0;
    r.timing=true;
  }
  main.gpu(0,{device:'Vulkan0'});
  for(const i of [1,2]) other.gpu(i,{device:'Vulkan'+(i-1)});
  const batches=[[1,0,8],[2,8,8],[3,16,4],[4,17,4],[5,18,4]],rounds=[];
  let at=5;
  for(const [seq,pos,rows] of batches) {
    const x={gap:2,w0:4,w1:5,w2:6,links:40,...change[seq]},held=x.w1+x.w2+2;
    at+=x.gap;
    main.batch({seq,pos,rows,at,localMs:x.w0+1,writeMs:3,replyMs:x.links+held-3,checkMs:1,workers:[{index:0,queueMs:0,serviceMs:x.w0+1}]});
    other.batch({seq,pos,rows,at:at+9000,heldMs:held,replyQueueMs:0,workers:[{index:1,queueMs:0,serviceMs:x.w1+1},{index:2,queueMs:0,serviceMs:x.w2+1}]});
    main.line(0,'MOENET_GPU_SEGMENT '+[seq,pos,rows,x.w0].join(' '));
    other.line(1,'MOENET_GPU_SEGMENT '+[seq,pos,rows,x.w1].join(' '));
    other.line(2,'MOENET_GPU_SEGMENT '+[seq,pos,rows,x.w2].join(' '));
    at+=x.w0+1+x.links+held+1;
    if(seq>2) rounds.push({draft:3,accepted:0,committed:1,trimmed:3,ms:100,draftMs:3,targetMs:60,commitMs:2,headMs:1,submitMs:1,waitMs:50,tailMs:1,syncMs:1,hashMs:0,...x.round});
  }
  time=new Date(started+at+late);
  main.set({profile:'flash-mxfp4',promptTokens:16,rows:8,maxDraft:7});
  const parts=[main.finish(status,{rounds,result:{promptTokens:16,outputTokens:4,firstTokenMs:120,wallMs:400}}),other.finish(status)];
  return combineParts(lone?[parts[1]]:parts,lone?[{site:0,reason:'connection-lost'}]:[]);
}
const waits=r=>r.summary.pauses.map(p=>[p.seq,p.waitedFor]);

test('a pause names the card, the link or the step of the decoder that everyone waited for',()=>{
  assert.deepEqual(waits(report()),[]);
  assert.match(render(report()),/Pauses of 1 s or more: none/);
  assert.deepEqual(waits(report({3:{w2:2500}})),[[3,'W2']]);
  assert.deepEqual(waits(report({4:{w0:1200}})),[[4,'W0']]);
  assert.deepEqual(waits(report({2:{links:3000}})),[[2,'links']]);
  // What the decoder did between two batches is split over the round before and this one.
  const sync=report({4:{gap:1500},3:{round:{commitMs:1450,syncMs:1400}}});
  assert.deepEqual(waits(sync),[[4,'decoder, MTP sync']]);
  assert.deepEqual(waits(report({5:{gap:1500,round:{draftMs:1400}}})),[[5,'decoder, drafting']]);
  assert.deepEqual(waits(report({3:{gap:4000}})),[[3,'decoder, first token and MTP sync after the prompt']]);
  const both=report({3:{w2:2000,w1:1500},5:{w0:1100}}),[first,last]=both.summary.pauses;
  assert.deepEqual([first.waitedFor,first.waitedMs,first.also,first.firstWithRows],['W2',2000,[{name:'W1',ms:1500}],true]);
  assert.deepEqual([last.waitedFor,last.firstWithRows],['W0',false]);
  assert.ok(first.atMs>0&&first.ms>=3500&&last.atMs>first.atMs+3500);
  assert.match(render(both),/Pauses of 1 s or more: 2, 4\.\d s in all\n  At 0\.\d\d s for 3\.\d\d s, batch 3 \(output, 4 rows, the first of this size\)\. Waited for W2 2\.00 s, W1 1\.50 s/);
  assert.throws(()=>timingLines(both),/is for Nano/);
});

test('a lone or failed part still says where the time went',()=>{
  const r=report({3:{w1:1700},5:{gap:3000}},{status:'failed',lone:true,late:15000});
  assert.deepEqual(waits(r),[[3,'W1'],[5,'the coordinator or the link'],[null,'a batch that never came back, until the request failed']]);
  assert.match(render(r),/Waited for W1 1\.70 s/);
  assert.deepEqual(waits(report({},{status:'failed',late:5000})),[[null,'a batch that never came back, until the request failed']]);
});

test('a missing site or timing table cannot make its GPU time look like network transit',()=>{
  const [main,middle]=report({3:{links:2540}}).sites.map(p=>({...p,links:[]}));
  const tail=new RunRecorder({id,role:'worker',site:2});
  tail.begin();
  tail.gpu(3,{device:'Vulkan0'});
  for(const seq of [1,2,3,4,5]) {
    const serviceMs=seq===3?2500:0;
    tail.batch({seq,pos:[0,8,16,17,18][seq-1],rows:seq<3?8:4,at:tail.origin+seq*3000,
      heldMs:serviceMs,workers:[{index:3,queueMs:0,serviceMs}]});
  }
  const last=tail.finish('ok');
  for(const path of ['direct','relay']) {
    middle.links=[{from:1,to:2,path}];
    const all=combineParts([main,middle,last]);
    assert.equal(all.summary.rounds.partsMs.links,40);
    assert.equal(all.summary.transitMs.output.max,40);
    assert.deepEqual(waits(all),[[3,'W3']]);
    for(const incomplete of [
      combineParts([main,middle],[{site:2,reason:'not-offered'}]),
      combineParts([main,middle,{...last,batches:null}])
    ]) {
      assert.equal(incomplete.summary.rounds.partsMs.links,undefined);
      assert.ok(incomplete.summary.rounds.partsMs['links and other sites']>0);
      assert.deepEqual(incomplete.summary.transitMs,{prompt:null,output:null});
      assert.deepEqual(waits(incomplete),[[3,'links and other sites']]);
    }
  }
});

test('an evicted middle span never becomes a pause on the coordinator or a lone worker',()=>{
  const [main,worker]=report({1:{links:1200},5:{w1:1500}}).sites.map(p=>({...p,links:[]}));
  for(const part of [main,worker]) {
    part.batches.omitted=1024;
    const c=part.batches.columns;
    for(let i=2;i<c.seq.length;i++) {
      c.seq[i]+=1024;
      c.startMs[i]+=120000;
    }
  }
  assert.deepEqual(waits(combineParts([main,worker])),[[1,'links'],[1029,'W1']]);
  const lone=combineParts([worker],[{site:0,reason:'connection-lost'}]);
  assert.deepEqual(waits(lone),[[2,'the coordinator or the link'],[1029,'W1']]);
});

test('an older Nano peer never gets more than the eight slots that it reads',()=>{
  const columns=slots=>{
    const r=new RunRecorder({id,role:'worker',site:1,...(slots&&{slots})});
    r.begin();
    for(let i=1;i<=10;i++) r.gpu(i,{device:'Vulkan'+i});
    r.batch({seq:1,pos:0,rows:8,at:1,heldMs:1,workers:Array.from({length:10},(_,i)=>({index:i+1,queueMs:0,serviceMs:1}))});
    return Object.keys(r.finish('ok').batches.columns).filter(n=>/^service/.test(n)).length;
  };
  assert.equal(columns(),8);
  assert.equal(columns(16),10);
});
