import test from 'node:test';
import assert from 'node:assert/strict';
import {BalanceCooldown,chooseAfterUnload,reviewInventory,reviewResident} from '../tools/gpu-benchmark.mjs';
import {chooseChain,reviewChain} from '../tools/gpu-chain-plan.mjs';
import {runChain} from '../tools/gpu-chain-session.mjs';
import {ResidentMemory} from '../runtime/wan/resident-memory.mjs';
import {planInventory} from '../runtime/wan/elastic-pool.mjs';

// Synthetic rates around a symmetric three-card route. All cuts fit with
// room to spare. Alternate which of the two remote GPUs is faster.
const GiB=2**30,held=Array.from({length:28},(_,i)=>i);
const worker={backend:'hip',arch:'gfx1201',experts:'int8',path:'matrix'};
const fast=[1,.82,1.18],slow=[1,1.18,.82];
function snapshot(rates,loaded) {
  const devices=rates.map((layerMs,i)=>({id:'Vulkan'+Math.max(0,i-1),worker,layerMs,pci:'0000:0'+(i+1)+':00.0',
    totalBytes:48*GiB,freeBytes:46*GiB-(loaded?.devices[i].estimatedVramBytes??0)}));
  return {profile:'mxfp4',tokens:4096,rows:16,draftMode:'fixed',outputCap:256,depth:12,layers:{localCards:1},
    fullCache:true,returnHead:true,flexible:true,devices};
}
function chain(options) {
  const [local,...remote]=options.devices;
  return {...options,spare:true,order:['a','b'],include:['a','b'],coordinator:{id:'coordinator',held,cards:[local]},
    machines:remote.map((gpu,i)=>({id:i?'b':'a',cards:[gpu],held,download:true,rttMs:1,upMbps:1000,downMbps:1000,link:'local',tail:true}))};
}
const planners={
  'two sites':{load:options=>chooseAfterUnload(options),review:reviewResident},
  'automatic pool':{load:options=>planInventory(options),review:(options,pool,memory)=>
    reviewInventory(options,pool,planInventory(options,pool,true,memory))},
  'three sites':{load:options=>chooseChain(chain(options)),review:(options,old,memory)=>reviewChain(chain(options),old,memory)}
};
function simulate(planner,rates,protect=true) {
  const memory=new ResidentMemory(),gate=new BalanceCooldown();
  let loaded=planner.load(snapshot(slow));
  const plan=()=>loaded.plan??loaded;
  const changes=[],held=[];
  for(const [i,rate] of rates.entries()) {
    const raw=planner.review(snapshot(rate,plan()),loaded,memory);
    const decision=protect?gate.review(raw):raw;
    if(decision.reload) {
      assert.equal(decision.reason,'balance');
      changes.push(i);
      loaded=planner.load(snapshot(rate));
    } else if(decision.reason==='balance-cooldown') {
      assert.deepEqual(decision.to,plan().layerCounts);
      held.push(decision.cooldownRequests);
    }
  }
  return {changes,held,counts:plan().layerCounts};
}

for(const [name,planner] of Object.entries(planners)) {
  test(name+': repeated timing changes cannot reload the model on every request',()=>{
    const rates=Array.from({length:40},(_,i)=>i%2?slow:fast);
    assert.equal(simulate(planner,rates,false).changes.length,40);
    const {changes,held}=simulate(planner,rates);
    assert.deepEqual(changes,[0,3,8,17,34]);
    assert.equal(Math.max(...held),16);
    assert.ok(held.length>10);
  });
  test(name+': a sustained improvement is adopted and stays resident',()=>{
    const {changes,counts}=simulate(planner,Array(40).fill(fast));
    assert.deepEqual(changes,[0]);
    assert.ok(counts[1]>counts[2]);
    const returnToOld=simulate(planner,[fast,...Array(39).fill(slow)]);
    assert.deepEqual(returnToOld.changes,[0,3]);
    assert.ok(returnToOld.counts[1]<returnToOld.counts[2]);
  });
}

const balance={from:[8,10,10],to:[10,9,9],reload:true,reason:'balance'};
test('only a balance reload is delayed, and the wait belongs to one session',()=>{
  const gate=new BalanceCooldown();
  assert.equal(gate.review(balance).cooldownRequests,2);
  assert.equal(gate.review(balance).reload,false);
  assert.equal(new BalanceCooldown().review(balance).reload,true);
  for(const reason of ['memory-pressure','limits','return-mode','membership','invalid-placement','future-control']) {
    const change={...balance,reason};
    assert.equal(gate.review(change),change);
    assert.equal(gate.review(balance).cooldownRequests,2);
  }
  for(let i=0;i<16;i++) gate.review({reload:false,reason:'keep'});
  assert.equal(gate.review(balance).cooldownRequests,2);
});

test('the same elastic inventory cannot bypass cooldown by alternately selecting or omitting a slow card',()=>{
  const expensive=[1,1,1,20],useful=[1,1,1,1],gate=new BalanceCooldown();
  let pool=planInventory(snapshot(expensive));
  const reloads=[];
  for(let i=0;i<40;i++) {
    const rates=i%2?expensive:useful;
    const probe=snapshot(rates);
    for(const d of probe.devices)
      d.freeBytes-=pool.active.find(c=>c.pci===d.pci)?.estimatedVramBytes??0;
    const trial=planInventory(probe,pool,true);
    assert.equal(trial.active.length,i%2?3:4);
    const decision=gate.review(reviewInventory(probe,pool,trial));
    if(!decision.reload) continue;
    assert.equal(decision.reason,'balance');
    pool=planInventory(snapshot(rates),pool);
    reloads.push(i);
  }
  assert.deepEqual(reloads,[0,3,8,17,34]);
});

test('a physical addition and a change to the limit on an omitted card bypass the wait',()=>{
  const pool=planInventory(snapshot([1,1,1,20]));
  assert.equal(pool.active.length,3);
  for(const [reason,rates] of [['membership',[1,1,1,1,1]],['limits',[1,1,1,1]]]) {
    const probe=snapshot(rates);
    if(reason==='limits') probe.devices.at(-1).vramLimitBytes=40*GiB;
    const gate=new BalanceCooldown();
    gate.review(balance);
    const decision=gate.review(reviewInventory(probe,pool,planInventory(probe,pool,true)));
    assert.equal(decision.reload,true);
    assert.equal(decision.reason,reason);
  }
});

test('live pool probes distinguish pressure, a revised limit and a physical replacement from timing changes',()=>{
  for(const [reason,patch] of [
    ['memory-pressure',{freeBytes:1}],
    ['limits',{vramLimitBytes:42*GiB}],
    ['membership',{pci:'0000:0e:00.0'}]
  ]) {
    const pool=planInventory(snapshot(slow)),probe=snapshot(fast,pool.plan);
    Object.assign(probe.devices[2],patch);
    const review=reviewInventory(probe,pool,planInventory(probe,pool,true));
    assert.equal(review.reason,reason);
    assert.equal(review.reload,true);
  }
});

test('a 40-request chain keeps one cooldown across route restarts and sends the same decision to both workers',async()=>{
  let requests=0,loaded;
  const probe=()=>chain(snapshot(requests%2?fast:slow,loaded));
  const members=probe().machines.map(({id,cards},i)=>({id,format:'float32',current:{i,devices:cards,cache:{},
    held,tail:true,resident:true,workers:[worker],socket:{decisions:[]},link:{class:'local',rttMs:1},
    speed:{upMbps:1000,downMbps:1000}}}));
  const task={tokens:4096,linkFormat:['float32','float32']},loads=[];
  await runChain({members,first:task,options:probe(),settings:{capacity:256,rows:16,pipeline:12,draftMode:'fixed'},
    coordinator:()=>probe().coordinator,measure:c=>probe().machines[c.i].cards,
    io:{put(socket,message) {if('reload' in message) socket.decisions.push(message.reload);}},
    deliver(){},finished(){},log(){},idleMs:1000,
    async run(_,channel) {
      loads.push(channel.completed);
      loaded=channel.placement;
      for(;;) {
        const waiting=channel.nextRequest();
        members[0].current.start(++requests<40?task:null);
        const next=await waiting;
        if(!next) return;
        if(await channel.rebalance()) {
          loaded=undefined;
          return {reload:true,next};
        }
      }
    }});
  assert.equal(requests,40);
  assert.deepEqual(loads,[0,1,4,9,18,35]);
  for(const {current} of members)
    assert.deepEqual(current.socket.decisions,Array.from({length:39},(_,i)=>loads.includes(i+1)));
});
