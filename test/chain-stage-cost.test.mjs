import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseChain,estimateChain} from '../tools/gpu-chain-plan.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {wireSize} from '../runtime/wan/link-format.mjs';

const layers=Array.from({length:28},(_,i)=>i);
const run={profile:'mxfp4',tokens:16384,outputCap:4096,rows:16,depth:12,returnMode:'head'};
const machine=(id,n=1,held=layers)=>({id,held,tail:true,rttMs:2,upMbps:8000,downMbps:8000,format:'int8',
  cards:Array.from({length:n},(_,i)=>({id:'Vulkan'+i,freeBytes:64*2**30}))});
const plan=cards=>({model:'nano',modelSha256:gpuModel(run.profile).sha256,cards,splits:[]});
// The final two blocks are included only in the price of routed layer 28.
const rate=(site,fixedUs,prefillFixedUs)=>({site,id:'Vulkan0',
  us:layers.map(i=>500+(i===27?2000:0)),prefillUs:layers.map(i=>1000+(i===27?4000:0)),
  ...(fixedUs!==undefined&&{fixedUs,prefillFixedUs})});
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,a+' != '+b);

test('Nano measures fixed work once per active card and terminal work once per chain',()=>{
  const options={...run,coordinator:machine('coordinator'),machines:[machine('lab')]};
  const measured=chooseChain({...options,expertPlan:plan([rate('coordinator',0,0),rate('lab',1000,2000)])});
  assert.deepEqual(measured.layerCounts,[17,11]);
  assert.deepEqual(measured.expertCostMs,[8.5,8.5]);
  assert.deepEqual(measured.expertPrefillMs,[17,17]);
  assert.deepEqual(measured.expertServiceMs,[17,17]);
  close(measured.roundMs,10+17+measured.linkMs);
  close(measured.promptTokensPerSecond,16000/17);

  // Zero is a measurement. Omitted intercepts are legacy manual prices.
  const zero=chooseChain({...options,expertPlan:plan([rate('coordinator',0,0),rate('lab',0,0)])});
  const legacy=chooseChain({...options,expertPlan:plan([rate('coordinator'),rate('lab')])});
  assert.deepEqual(zero.layerCounts,[16,12]);
  assert.deepEqual(legacy.layerCounts,zero.layerCounts);
  assert.equal(legacy.linkMs,zero.linkMs);
  close(zero.roundMs,10+16+zero.linkMs);
  close(legacy.roundMs,zero.roundMs+5);
  close(zero.promptTokensPerSecond,16000/16);
  close(legacy.promptTokensPerSecond,16000/18.5);
});

test('a serial prefill loop and a verification round each retain their own WAN cost',()=>{
  const remote=machine('lab'),cards=[...machine('coordinator').cards,...remote.cards];
  const options={rows:16,tile:5,k:4,depth:1,head:false,expertCostMs:[5,7],expertPrefillMs:[11,19]};
  const time=n=>2+2*wireSize(n,false,'int8')*8/1000/8000;
  for(const measuredService of [false,true]) {
    const p=estimateChain([remote],cards,[14,14],{...options,measuredService});
    const extra=measuredService?0:5;
    close(p.linkMs,time(5));
    close(p.roundMs,10+12+extra+time(5));
    close(p.promptTokensPerSecond,16000/(30+extra+time(16)));
  }
});

test('a missing remote sample falls back to scalar estimates for the entire chain',()=>{
  const options={...run,coordinator:machine('coordinator'),machines:[machine('lab')]};
  const partial=chooseChain({...options,expertPlan:plan([rate('coordinator',0,0)])});
  assert.deepEqual(partial,chooseChain(options));
  close(partial.roundMs,10+28+5+partial.linkMs);
  close(partial.promptTokensPerSecond,16000/16.5);
});

test('the chain lower bound cannot prune a faster measured four-card host',()=>{
  const coordinator=machine('coordinator',1,[0]),one=machine('one'),four=machine('four',4);
  const expertPlan=plan([coordinator,one,four].flatMap(m=>m.cards.map(({id})=>({
    site:m.id,id,fixedUs:100,prefillFixedUs:100,us:layers.map(()=>m===four?10:100),prefillUs:layers.map(()=>100)
  }))));
  const result=chooseChain({...run,coordinator,machines:[one,four],expertPlan,most:1});
  assert.deepEqual(result.ids,['four']);
  close(result.roundMs,10+.1+27*.01+5*.1+result.linkMs);
});

test('bounded search keeps fixed costs on every selected GPU over six direct-linked workers',()=>{
  const sites=['coordinator','a','b','c','d','e','f'].map((id,i)=>machine(id,1,layers.slice(4*i,4*i+4)));
  const [coordinator,...workers]=sites,ids=workers.map(m=>m.id);
  const links=ids.slice(1).map((id,i)=>({ids:[ids[i],id],rttMs:1,mbps:8000,format:'int8'}));
  const expertPlan=plan(sites.map(m=>rate(m.id,250,500)));
  const result=chooseChain({...run,coordinator,machines:workers.reverse(),include:ids,links,expertPlan});
  assert.deepEqual(result.ids,ids);
  assert.deepEqual(result.hops,Array(5).fill('direct'));
  assert.deepEqual(result.layerCounts,Array(7).fill(4));
  assert.deepEqual(result.expertCostMs,[...Array(6).fill(2.25),4.25]);
  close(result.roundMs,10+7*2.25+2+result.linkMs);
  close(result.promptTokensPerSecond,16000/8.5);
});
