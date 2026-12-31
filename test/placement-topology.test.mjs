import test from 'node:test';
import assert from 'node:assert/strict';
import {placementHistory,orderFlashSites} from '../runtime/wan/placement-topology.mjs';
import {assembleFlash,validateFlashAssignment} from '../tools/flash-auto.mjs';
import {flashRoute} from '../runtime/wan/flash-runtime.mjs';
import {gpuRosters} from '../runtime/wan/hierarchical-placement.mjs';

const sample=(a,b,mbps=8000)=>({ids:[a,b],rttMs:2,link:'internet',directed:true,mbps});
const sites=['win','a','b','c','d','tail'].map((id,i)=>({id,devices:[{
  id:'Vulkan0',pci:'0000:01:00.0',freeBytes:44*2**30,
  worker:i?{backend:'hip',arch:'gfx1201'}:{backend:'cuda',arch:'sm_120'}}]}));
const ids=xs=>xs.map(s=>s.id);
const peerCosts=[sample('a','d'),sample('d','b'),sample('b','c'),sample('c','tail')];
const policy={relay:true,rows:8,pipeline:12,context:16384,manifestSha256:'ab'.repeat(32),epoch:1,peerCosts};
test('six-site Flash order follows directional peer costs and retains the coordinator and tail',()=>{
  const route=assembleFlash(policy,sites);
  assert.deepEqual(ids(route.snapshot.sites),['win','a','d','b','c','tail']);
  assert.doesNotMatch(JSON.stringify(route),/peerCosts|directed|8000/);
  const {session}=flashRoute(route.snapshot,route.options);
  assert.equal(session.sites.length,6);
  for(const s of sites.slice(1)) {
    const local={...s,manifestSha256:policy.manifestSha256};
    const cfg={site:s.id,coordinator:false};
    assert.equal(validateFlashAssignment(cfg,local,route).session.fingerprint,session.fingerprint);
  }
});

test('an order of Flash sites without a chosen format is priced as float32',()=>{
  const four=['win','a','b','tail'].map(id=>({id})),links=Object.fromEntries(['a','b','tail'].map(id=>[id,{class:'internet',rttMs:40,upMbps:1000,downMbps:1000}]));
  // Straight from b to the tail is quicker, but narrow. From a it is wide and slower.
  const peers=[sample('b','tail',200),{...sample('a','tail'),rttMs:45}];
  const order=extra=>ids(orderFlashSites(four,{relay:true,rows:8,pipeline:12,links,peerCosts:peers,...extra}));
  assert.deepEqual(order({}),order({formats:{wan:'float32',lan:'float32'}}));
  assert.deepEqual(order({}),order({format:'float32'}));
  assert.notDeepEqual(order({}),order({formats:{wan:'int8'}}));
});

test('Flash never trades a feasible cache-only placement for a faster unavailable order',()=>{
  const fixed=structuredClone(sites);
  fixed[4].devices[0].fetchBudget={groups:0,cached:[24,25,26,27,28,29,30]};
  const {snapshot,options}=assembleFlash(policy,fixed);
  assert.deepEqual(ids(snapshot.sites),ids(fixed));
  assert.equal(flashRoute(snapshot,options).session.sites.length,6);
});

test('an infeasible Flash order with no legal cache interval falls back to the original order',()=>{
  const fixed=structuredClone(sites);
  fixed[0].devices[0].freeBytes=22*2**30;
  fixed[1].devices[0].fetchBudget={groups:0,cached:[2,3,4]};
  for(const s of fixed.slice(2)) s.devices[0].freeBytes=50*2**30;
  const trial={...policy,peerCosts:[sample('b','c'),sample('c','d'),sample('d','a'),sample('a','tail')]};
  assert.deepEqual(ids(orderFlashSites(fixed,trial)),['win','b','c','d','a','tail']);
  const route=assembleFlash(trial,fixed);
  assert.deepEqual(route,assembleFlash({...trial,peerCosts:undefined},fixed));
  const {session}=flashRoute(route.snapshot,route.options);
  assert.deepEqual(ids(session.sites),ids(fixed));
  const {first,last}=session.sites[1].cards[0];
  assert.deepEqual([first,last],[2,4]);
});

test('Flash enumerates every legacy roster in the original order through 12 remote GPUs',()=>{
  const inventory=Array.from({length:14},(_,i)=>({id:'gpu'+i,site:'s'+Math.ceil(i/4),
    layerMs:i%3+1,freeBytes:32*2**30}));
  for(const n of [9,10,11,12]) {
    let mask=(1<<n)-1;
    for(const indices of gpuRosters(inventory.slice(0,n+1),36)) {
      assert.equal(indices[0],0);
      assert.equal(indices.slice(1).reduce((m,i)=>m|(1<<(i-1)),0),mask--);
    }
    assert.equal(mask,0);
  }
  assert.ok([...gpuRosters(inventory,36)].length<128);
});

test('site order preserves operator and private routes, disallows invalid evidence, ignores slower direct links',()=>{
  assert.throws(()=>orderFlashSites(sites,{...policy,peerCosts:{}}),/peer cost/);
  for(const extra of [{relay:false},{include:['b']},{privateExperts:{}},{expertPlan:{exact:{fixed:[{}]}}},
      {peerCosts:undefined},{peerCosts:peerCosts.map(e=>({...e,mbps:.01}))}])
    assert.equal(orderFlashSites(sites,{...policy,...extra}),sites);
  for(const extra of [sample('b','b'),sample('missing','b'),sample('a','c',0),{...sample('a','d'),rttMs:-2}])
    assert.throws(()=>orderFlashSites(sites,{...policy,peerCosts:[extra]}),/peer cost/);
  assert.throws(()=>orderFlashSites(sites,{...policy,peerCosts:[...peerCosts,peerCosts[0]]}),/Duplicate/);
});

test('connection history follows enrolled identities and expires, without keeping raw network observations',()=>{
  let time=1000;
  const cache=placementHistory({now:()=>time,ttlMs:500});
  const input={...sample('first','second'),network:{unrelated:'data'},host:'private'};
  cache.record([input]);
  input.ids.reverse();
  const members=[{id:'first',site:'a'},{id:'second',site:'b'}];
  const match=cache.samples(members);
  assert.deepEqual(match,[{ids:['a','b'],rttMs:2,mbps:8000,link:'internet'}]);
  assert.deepEqual(cache.samples([{id:'new',site:'a'},members[1]]),[]);
  time+=500;
  assert.deepEqual(cache.samples(members),[]);
});

test('large rosters keep fixed endpoints, required sites and a prior cut without enumerating subsets',()=>{
  const inventory=Array.from({length:129},(_,i)=>({id:'gpu'+i,site:'s'+Math.ceil(i/8),
    layerMs:i===128?300:1,freeBytes:32*2**30}));
  const show=()=>[...gpuRosters(inventory,36,{requiredSites:new Set(['s2','s15']),
    requiredIds:new Set(['gpu128']),previous:['gpu14','gpu113','gpu128']})];
  const lists=show();
  assert.deepEqual(show(),lists);
  assert.ok(lists.length<=4*35+1);
  assert.deepEqual(lists[0],[0,14,113,128]);
  for(const xs of lists) {
    assert.ok(xs.length<=36&&xs.includes(128));
    assert.ok(xs.some(i=>inventory[i].site==='s2')&&xs.some(i=>inventory[i].site==='s15'));
    assert.ok(xs.every((v,i)=>i===0?v===0:v>xs[i-1]));
  }
});
