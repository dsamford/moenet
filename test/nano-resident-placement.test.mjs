import test from 'node:test';
import assert from 'node:assert/strict';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {chooseElastic} from '../runtime/wan/elastic-placement.mjs';
import {chooseGpuLayout,chooseLayers} from '../tools/gpu-plan.mjs';
import {reviewResident} from '../tools/gpu-benchmark.mjs';
import {chooseChain,describeChain,reviewChain} from '../tools/gpu-chain-plan.mjs';

const GiB=2**30,all=Array.from({length:28},(_,i)=>i);
const run={profile:'mxfp4',tokens:16384,outputCap:4096,rows:16,depth:12};
const gpu=(i=0)=>({id:'Vulkan'+i,freeBytes:64*GiB,totalBytes:64*GiB});
const machine=(id,extra={})=>({id,held:all,cards:[gpu()],link:'internet',tail:true,
  rttMs:5,upMbps:1000,downMbps:1000,...extra});
const price=(site,us,i=0)=>({site,id:'Vulkan'+i,us:all.map(j=>typeof us==='function'?us(j):us)});
const plan=(...cards)=>({model:'nano',modelSha256:gpuModel(run.profile).sha256,cards,splits:[]});
const layout={...run,layers:{localCards:1},devices:[gpu(),gpu()]};

test('profiled interval cuts match exhaustive ranking including ties, unavailable files and VRAM',()=>{
  let seed=31;
  function pick(n) {seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%n;}
  const better=(a,b)=>{const i=a.findIndex((v,i)=>v!==b[i]);return i>=0&&a[i]<b[i];};
  for(let trial=0;trial<240;trial++) {
    const layers=6+pick(6),cards=Array.from({length:2+pick(3)},()=>({
      budgetBytes:4+pick(20),costs:Array.from({length:layers},()=>1+pick(4)),
      bytes:Array.from({length:layers},()=>1+pick(3)),missing:pick(layers+3)
    }));
    const cut=(i,s)=>i!==1||s<=layers-2;
    const sum=values=>values.reduce((a,b)=>a+b,0);
    const need=(i,s,n)=>cards[i].missing>=s&&cards[i].missing<s+n?Infinity:sum(cards[i].bytes.slice(s,s+n));
    const us=(i,s,n)=>sum(cards[i].costs.slice(s,s+n))+i;
    let winner;
    function enumerate(counts,start,times,spare) {
      const i=counts.length;
      if(i===cards.length) {
        if(start!==layers) return;
        const score=[Math.max(...times),sum(times),-Math.min(...times),-spare,...counts];
        if(!winner||better(score,winner.score)) winner={score,counts};
        return;
      }
      if(!cut(i,start)) return;
      for(let n=1;n<=layers-start;n++) {
        const room=cards[i].budgetBytes-need(i,start,n);
        if(room>=0) enumerate([...counts,n],start+n,[...times,us(i,start,n)],Math.min(room,spare));
      }
    }
    enumerate([],0,[],Infinity);
    const result=chooseLayers(cards,cut,()=>assert.fail('scalar pricing'),need,layers,(i,s,n)=>us(i,s,n)/1000);
    assert.deepEqual(result.counts,winner?.counts,'trial '+trial);
  }
});

test('Nano uses profiled routed groups without widening verified caches or inventing measured timings',()=>{
  const hot=i=>i<7?3000:1000;
  const expertPlan=plan(price('coordinator',hot),price('remote',hot));
  const base=chooseGpuLayout(layout),selected=chooseGpuLayout({...layout,expertPlan});
  assert.deepEqual(base.layerCounts,[14,14]);
  assert.deepEqual(selected.layerCounts,[7,21]);
  assert.deepEqual(selected.expertCostMs,[21,21]);
  assert.equal(selected.bottleneckMs,null);
  assert.equal(selected.policy,'resident-experts');
  assert.ok(!JSON.stringify(selected).includes('"us"'));
  const held=chooseGpuLayout({...layout,expertPlan,layers:{localCards:1,remoteFrom:12}});
  assert.deepEqual(held.layerCounts,[12,16]);
  const capped=chooseGpuLayout({...layout,expertPlan,devices:[gpu(),{...gpu(),vramLimitBytes:30*GiB}]});
  assert.ok(capped.layerCounts[0]>7&&capped.devices[1].estimatedVramBytes<=30*GiB);
  for(const other of [{...expertPlan,modelSha256:'0'.repeat(64)},plan(price('remote',100))])
    assert.deepEqual(chooseGpuLayout({...layout,expertPlan:other}),base);
  assert.throws(()=>chooseGpuLayout({...layout,expertPlan:plan(price('coordinator',0),price('remote',10))}),/Invalid resident/);
  for(const profile of ['iq2','mxfp4-q8'])
    assert.deepEqual(chooseGpuLayout({...layout,profile,expertPlan}),chooseGpuLayout({...layout,profile}));
});

test('a directed local hand-off is charged once on the receiving device',()=>{
  const expertPlan=plan(price('coordinator',1000),price('remote',1000),price('remote',1000,1));
  expertPlan.links=[{site:'remote',from:'Vulkan0',to:'Vulkan1',us:8000}];
  const cut=chooseGpuLayout({...layout,devices:[gpu(),gpu(),gpu(1)],expertPlan});
  assert.deepEqual(cut.layerCounts,[12,12,4]);
  assert.deepEqual(cut.expertCostMs,[12,12,12]);
});

test('elastic Nano ranks whole rosters on one cost scale even with repeated ordinals',()=>{
  const opts={...layout,devices:[gpu(),gpu(),gpu(1)].map(c=>({...c,layerMs:1}))};
  const expertPlan=plan(price('coordinator',1000),price('remote',50000),price('remote',1000,1));
  const baseline=chooseElastic(opts),priced=chooseElastic({...opts,expertPlan});
  assert.equal(baseline.devices.length,3);
  assert.deepEqual(priced.devices.map(d=>d.id),['Vulkan0','Vulkan1']);
  assert.deepEqual(priced.expertCostMs,[14,14]);
  const partial=plan(expertPlan.cards[0],expertPlan.cards[2]);
  assert.deepEqual(chooseElastic({...opts,expertPlan:partial}),baseline);
});

test('Nano chain pricing combines link and expert costs without scalar pruning or partial coverage',()=>{
  const coordinator=machine('coordinator',{held:all.slice(0,14)});
  const machineWith=(id,layerMs)=>machine(id,{held:all.slice(14),cards:[{...gpu(),layerMs}]});
  const machines=[machineWith('slow',.1),machineWith('fast',100)];
  const options={...run,coordinator,machines,most:1};
  const expertPlan=plan(price('coordinator',1000),price('slow',20000),price('fast',1000));
  const ordinary=chooseChain(options);
  assert.deepEqual(ordinary.ids,['slow']);
  const result=chooseChain({...options,expertPlan});
  assert.deepEqual(result.ids,['fast']);
  assert.deepEqual(result.expertCostMs,[14,14]);
  assert.equal(result.roundMs,10+5+28+result.linkMs);
  assert.match(describeChain(result)[0],/estimated with resident expert costs/);
  assert.deepEqual(chooseChain({...options,expertPlan:plan(...expertPlan.cards.slice(0,2))}),ordinary);
  machines[1].rttMs=500;
  assert.deepEqual(chooseChain({...options,expertPlan}).ids,['slow']);
});

test('Nano large-roster shortlist prices the specific block ranges before selecting an order',()=>{
  const ids=Array.from({length:6},(_,i)=>'site'+i);
  const expertPlan=plan(...['coordinator',...ids].map((site,i)=>price(site,k=>Math.floor(k/4)===i?1000:50000)));
  const opts={...run,coordinator:machine('coordinator'),machines:ids.map(id=>machine(id)).reverse(),
    expertPlan,include:ids,returnMode:'head'};
  const result=chooseChain(opts);
  assert.deepEqual(result.ids,ids);
  assert.deepEqual(result.layerCounts,Array(7).fill(4));
  assert.deepEqual(result.expertCostMs,Array(7).fill(4));
  // Every remote card has the same local ordinal. Reusing the old allocations
  // against the offer order would put the wrong costs and memory on each site.
  assert.throws(()=>reviewChain(opts,result),/Machine order/);
});

test('resident reviews keep a close cut and reprice larger changes with the same interval model',()=>{
  const base=chooseGpuLayout(layout),coordinator=machine('coordinator'),machines=[machine('remote')];
  const chain=chooseChain({...run,coordinator,machines});
  const used=base.devices.map(d=>({...gpu(),freeBytes:64*GiB-d.estimatedVramBytes}));
  coordinator.cards=[used[0]];
  machines[0].cards=[used[1]];
  for(const [us,reload] of [[1080,false],[2000,true]]) {
    const expertPlan=plan(price('coordinator',1000),price('remote',us));
    const opts={...layout,devices:used,expertPlan};
    assert.notDeepEqual(chooseGpuLayout(opts).layerCounts,base.layerCounts);
    assert.equal(reviewResident(opts,base).reload,reload);
    assert.equal(reviewChain({...run,coordinator,machines,expertPlan},chain).reload,reload);
  }
});
