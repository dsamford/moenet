import test from 'node:test';
import assert from 'node:assert/strict';
import {chooseChain,confirmNanoRoute} from '../tools/gpu-chain-plan.mjs';
import {gpuModel} from '../runtime/wan/gpu-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {maxOffers} from '../runtime/wan/layer-files.mjs';

const all=routed.map((_,i)=>i),profile='mxfp4';
const gpu=(i=0)=>({id:'Vulkan'+i,freeBytes:64*2**30,layerMs:1});
const machine=(id,extra={})=>({id,cards:[gpu()],held:all,download:true,rttMs:42,upMbps:265,downMbps:265,
  link:'internet',tail:true,...extra});
const roster=n=>Array.from({length:n},(_,i)=>machine('m'+i));
const choose=o=>chooseChain({tokens:16384,outputCap:4096,rows:16,profile,depth:12,coordinator:machine('coordinator'),...o});
const path=ids=>ids.slice(1).map((next,i)=>({ids:[ids[i],next],rttMs:1,mbps:2000,format:'int8'}));

test('lost or degraded Nano introductions can drop machines from an earlier direct route',async()=>{
  const relay={ids:['m0'],hops:[],roundMs:97,promptTokensPerSecond:500};
  const ids=['m1','m2','m3','m4'],hops=['direct','direct','direct'];
  for(const [links,roundMs,warm,chosen] of [[[],310,true,false],[path(ids),310,true,false],
    [path(ids),63,false,false],[path(ids),63,true,true]]) {
    const kept=[];
    const peers={links,keep:async p=>{kept.push(p.ids);return warm;},relayed:p=>p.hops.map(()=>undefined)};
    const result=await confirmNanoRoute(relay,peers,current=>{
      assert.ok(current.length);
      return {ids,hops,roundMs,promptTokensPerSecond:700};
    });
    assert.deepEqual(result.ids,chosen?ids:relay.ids);
    assert.deepEqual(kept,[links.length&&roundMs<97?ids:relay.ids]);
  }
});

test('Nano distinguishes offers beyond 32 peers and respects exclusions, required sites and the incumbent',()=>{
  const machines=roster(maxOffers);
  const first=machines.at(-1),second=machines.at(-2),third=machines.at(-3);
  first.rttMs=1;
  second.rttMs=2;
  third.rttMs=3;
  // One fast participant is sufficient. Equal local ordinals on all
  // the other sites must not alias the selected GPU or force them in.
  const plan=choose({machines,most:1});
  assert.deepEqual(plan.ids,[first.id]);
  assert.equal(plan.unused.length,machines.length-1);
  assert.deepEqual(choose({machines,exclude:[first.id],most:1}).ids,[second.id]);
  assert.deepEqual(choose({machines,current:[third.id],most:1}).ids,[third.id]);
  const required=['m0','m32','m64',first.id];
  const forced=choose({machines,include:required,most:required.length});
  assert.deepEqual(forced.ids.toSorted(),required.toSorted());
  assert.equal(new Set(forced.ids).size,4);
  assert.equal(forced.layerCounts.reduce((a,b)=>a+b),all.length);
  assert.throws(()=>choose({machines,include:required,most:3}),/Too many required/);
});

test('Nano six-site route uses measured direct peers, with relay after a measured link degrades',()=>{
  const machines=roster(5),include=['m3','m2','m0','m1','m4'];
  const links=path(include);
  for(const m of machines) m.tail=m.id==='m4';
  const options={machines,include,returnMode:'head',links};
  const first=choose(options);
  assert.deepEqual(first.ids,include);
  assert.deepEqual(first.hops,Array(4).fill('direct'));
  const before=choose({...options,order:include,links:[]});
  assert.ok(first.roundMs<before.roundMs);
  links[2].rttMs=2000;
  const fixed=choose({...options,order:first.ids});
  assert.deepEqual(fixed.ids,include);
  assert.deepEqual(fixed.hops,['direct','direct','relay','direct']);
});

test('Nano measured peer costs survive a bounded search with twelve active sites and a forced tail',()=>{
  const machines=roster(12),include=[10,5,4,2,9,7,8,1,0,6,3,11].map(i=>'m'+i);
  for(const m of machines) m.tail=m.id===include.at(-1);
  const links=path(include);
  const options={machines,include,links,returnMode:'head'};
  const plan=choose(options);
  assert.deepEqual(plan.ids,include);
  assert.deepEqual(plan.hops,Array(11).fill('direct'));
  assert.deepEqual(plan.layerCounts,choose({...options,order:plan.ids}).layerCounts);
});

test('Nano protects a slower required chain and the only eligible tail in a large pool',()=>{
  const machines=roster(40);
  for(const [i,m] of machines.entries()) {
    m.tail=i===39;
    if(i===10||i===11||i===38) m.rttMs=100;
  }
  const include=['m38','m10','m11'];
  const plan=choose({machines,include,returnMode:'head'});
  assert.deepEqual(plan.ids.slice(0,-1).toSorted(),include.toSorted());
  assert.equal(plan.ids.at(-1),'m39');
});

test('Nano preserves cache-only ownership and each site’s ordered GPU list across thirteen machines',()=>{
  const coordinator=machine('coordinator',{held:[0,1],download:false});
  const machines=roster(13);
  for(const [i,m] of machines.entries()) Object.assign(m,{
    held:[2+2*i,3+2*i],download:false,tail:i===12,cards:i%2?[gpu(),gpu(1)]:[gpu()]});
  const expected=machines.map(m=>m.id);
  const options={coordinator,machines:machines.reverse(),returnMode:'head',spare:true};
  const plan=choose(options);
  assert.deepEqual(plan.ids,expected);
  assert.equal(plan.fetch,0);
  assert.deepEqual(plan.boxes,expected.map((_,i)=>i%2?['Vulkan0','Vulkan1']:['Vulkan0']));
  assert.ok(plan.devices.every(d=>d.spareBytes>=0));
  machines[0].cards[0].vramLimitBytes=plan.devices.at(-1).estimatedVramBytes-1;
  assert.throws(()=>choose(options),/machine m12 Vulkan0 short by 1 bytes/);
  machines[1].held.pop();
  assert.throws(()=>choose(options),/layer files/);
});

test('Nano large-roster search applies block prices before choosing the machine order',()=>{
  const coordinator=machine('coordinator'),machines=roster(13);
  const expertPlan={model:'nano',modelSha256:gpuModel(profile).sha256,splits:[],
    cards:[coordinator,...machines].map(({id},i)=>({site:id,id:'Vulkan0',
      us:all.map(layer=>Math.floor(layer/2)===i?1000:50000)}))};
  const include=machines.map(m=>m.id);
  const plan=choose({coordinator,machines:machines.reverse(),include,expertPlan});
  assert.deepEqual(plan.ids,include);
  assert.deepEqual(plan.layerCounts,Array(14).fill(2));
  assert.deepEqual(plan.expertCostMs,Array(14).fill(2));
});

test('Nano active chain can reach the model layer count and refuses a required excess',()=>{
  const machines=roster(all.length-1),include=machines.map(m=>m.id);
  const plan=choose({machines,include});
  assert.deepEqual(plan.layerCounts,Array(all.length).fill(1));
  const extra=machine('extra');
  assert.throws(()=>choose({machines:[...machines,extra],include:[...include,extra.id]}),/Too many required/);
  assert.throws(()=>choose({machines:[...machines,extra],order:[...include,extra.id]}),/Too many required/);
});
