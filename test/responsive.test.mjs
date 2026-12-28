import test from 'node:test';
import assert from 'node:assert/strict';
import {config} from '../runtime/wan/suite.mjs';
import {calibration,responsivePolicy,quote,responsiveQuote,responsiveExtend,replayPrice} from '../runtime/wan/online-cost.mjs';
import {profiles,assign} from '../runtime/wan/network.mjs';
import {networkCost} from '../runtime/wan/net-cost.mjs';
import {auditTrace} from '../tools/response.mjs';

const cost={baseUs:400000,extraUs:110000,fixedUs:336001,rowUs:174};
const base=736175;
const sample=(extra=0,draft=2,committed=2)=>({
  draft,committed,draftUs:44000*draft,targetUs:base+66174*draft+extra,
  elapsedUs:base+110174*draft+extra,ms:(base+110174*draft+extra)/1000
});

test('responsive is opt-in, priced like net and blind to surge timing',()=>{
  const args=['--dir','layout','--control','control.json','--out','wan.json','--links','gig8,surge','--widths','responsive'];
  assert.throws(()=>config(args));
  const c=config([...args,'--mtp','head.gguf']);
  assert.equal(c.policy.responsive,responsivePolicy);
  assert.equal(c.policy.calibration,undefined);
  const both=config([...args.slice(0,-1),'online,responsive','--mtp','head.gguf']);
  assert.equal(both.policy.calibration,calibration);
  assert.equal(both.policy.responsive,responsivePolicy);
  const workers=assign(['CPU','CPU','CPU','CPU']);
  for(const p of Object.values(c.links)) {
    assert.deepEqual(networkCost(p,workers),{fixedUs:cost.fixedUs,rowUs:cost.rowUs});
  }
});

test('two sustained changes in either direction reset only the timing history',()=>{
  const history=[],prices=[];
  for(let i=1;i<=20;i++) {
    const q=responsiveQuote(cost,history);
    if(q.change) history.splice(0,history.length-2);
    prices.push(q);
    history.push(sample(i>=7&&i<=14?560000:0,1+i%3));
  }
  assert.deepEqual(prices.map(x=>x.change),[...Array(8).fill(0),1,...Array(7).fill(0),-1,0,0,0]);
  for(const [i,q] of prices.entries()) {
    assert.equal(q.baseUs,base+(i>=8&&i<16?560000:0));
    assert.equal(q.extraUs,110174);
    if(q.change) assert.equal(q.samples,2);
  }
  const single=[...Array(6).fill(sample()),sample(800000),sample()];
  assert.equal(responsiveQuote(cost,single).change,0);
  assert.equal(responsiveQuote(cost,single).baseUs,base);
  assert.equal(responsiveQuote(cost,[...single,...single]).samples,12);
  assert.equal(responsiveQuote(cost,[...Array(10).fill(sample(5500000))]).baseUs,4*base);
});

test('the price of a committed token depends on work and yield, not the current target answer',()=>{
  const first=responsiveQuote(cost,[]);
  assert.deepEqual(first,{...quote(cost,[]),tokenUs:478261,change:0});
  const low=responsiveQuote(cost,Array(6).fill(sample(0,2,1)));
  const high=responsiveQuote(cost,Array(6).fill(sample(0,2,3)));
  assert.equal(low.baseUs,high.baseUs);
  assert.ok(low.tokenUs>high.tokenUs);
  assert.equal(responsiveExtend(low,[1500],[2,2,2],40),true);
  assert.equal(responsiveExtend(high,[1500],[2,2,2],40),false);
  assert.equal(responsiveExtend({...low,extraUs:300000},[1500],[2,2,2],40),false);
  assert.equal(responsiveExtend(high,[1500],[2,2,2],3),true);
  assert.throws(()=>responsiveExtend(high,[1500],[2,2,2],2));
  assert.throws(()=>responsiveExtend(high,[1,2,3],[2,2,2],8));
  const step={...sample(),quote:first};
  assert.equal(replayPrice(cost,[],step,true).tokenUs,first.tokenUs);
  assert.throws(()=>replayPrice(cost,[],{...step,quote:{...first,tokenUs:first.tokenUs+1}},true),/quote/);
});

test('with the same proposal evidence a sustained delay can buy another row, then release it',()=>{
  const history=[],choices=[];
  for(let pass=1;pass<=19;pass++) {
    const q=responsiveQuote(cost,history);
    if(q.change) history.splice(0,history.length-2);
    // A 0.202 joint score is insufficient at baseline and clears the
    // marginal price when the 28-layer path costs 560 ms more per pass.
    choices.push(responsiveExtend(q,[1200],[2,2,2],40));
    history.push(sample(pass>=7&&pass<=14?560000:0));
  }
  assert.deepEqual(choices,[...Array(8).fill(false),...Array(8).fill(true),...Array(3).fill(false)]);
});

test('the continuation test is strict on ties and bounded by evidence for the observed prefix',()=>{
  const q={extraUs:390,tokenUs:1000,baseUs:1200};
  assert.equal(responsiveExtend(q,[2000],[2,2,2],8),false);
  assert.equal(responsiveExtend({...q,extraUs:389},[2000],[2,2,2],8),true);
  assert.equal(responsiveExtend({...q,extraUs:389},[1999],[2,2,2],8),false);
  assert.equal(responsiveExtend(q,[2000],[2,3,2],8),true);
  assert.equal(responsiveExtend(q,[3000,3000],[2,2,2],8),true);
  assert.equal(responsiveExtend(q,[800,3000],[2,2,2],8),false);
});

test('fixed-history comparison removes only the known RTT increment and preserves width',()=>{
  const steps=[],history=[];
  for(let i=1;i<=20;i++) {
    const s={...sample(i>=7&&i<=14?560000:0),quote:quote(cost,history),
      accepted:1,proposals:[5,6],gaps:[2100,1600]};
    steps.push(s);
    history.push(s);
  }
  const row={cost,k:'online',steps,promptTokens:72,cap:64,eog:[9],
    network:{profile:profiles.surge,workers:assign(['CPU','CPU','CPU','CPU'])}};
  const old=auditTrace(row),fast=auditTrace(row,'responsive');
  assert.equal(old[6].addedUs,560000);
  assert.equal(old[6].delta,0);
  assert.equal(fast[7].delta,0);
  assert.equal(fast[8].delta,560000);
  assert.equal(fast[16].delta,0);
  assert.ok(old[8].error>fast[8].error&&old[16].error>fast[16].error);
  assert.deepEqual(steps.map(x=>x.draft),Array(20).fill(2));
});
